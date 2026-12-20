"""Idempotent sync of WM-811K metrics, history, and confusion matrices into local MLflow."""

from __future__ import annotations

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import argparse
import csv
import io
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import mlflow
from mlflow.entities import Metric, Param, RunTag, SpanType, ViewType
from mlflow.tracking import MlflowClient
from PIL import Image

DEFAULT_REPO = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path(r"F:\umm_export\umm_models\mlflow\mlflow.db")
DEFAULT_ARTIFACTS = Path(r"F:\umm_export\umm_models\mlflow\artifacts")
DEFAULT_TRACING_URI = "http://127.0.0.1:5000"
DEFAULT_TRACING_EXPERIMENT_ID = "1"

SYNC_VERSION = "v2-cm"
CLASSES = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
    "none",
]
SCRATCH_IDX = 6
NONE_IDX = 8
HIST_NUMERIC_FIELDS = (
    "val_macro_f1",
    "test_macro_f1",
    "val_scratch_precision",
    "val_scratch_recall",
    "Ls",
    "Lc",
)


def sanitize_key(key: str) -> str:
    """Normalize a metric or param key for MLflow compatibility."""
    cleaned = key.replace("-", "_").replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_./-]", "_", cleaned)[:250]


def to_param_str(val: Any) -> str | None:
    """Convert scalar value to a bounded MLflow param string, or None to skip."""
    if val is None or isinstance(val, (dict, list, tuple, set)):
        return None
    s = str(val).strip()
    if not s:
        return None
    return s[:450]


def is_finite_number(val: Any) -> bool:
    """Return True if val is a non-boolean finite int/float."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def to_uri(path: Path) -> str:
    """Convert a Windows or POSIX filesystem path to a file:// URI."""
    return f"file:///{path.resolve().as_posix().lstrip('/')}"


def to_sqlite_uri(path: Path) -> str:
    """Convert a database path to a sqlite:/// URI with forward slashes."""
    return f"sqlite:///{path.resolve().as_posix().lstrip('/')}"


def render_confusion_image(cm: list[list[Any]], title: str) -> Image.Image:
    """Render a 9x9 row-normalized confusion matrix heatmap with integer counts."""
    arr = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    norm = arr / row_sums

    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=110)
    try:
        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        n_rows, n_cols = arr.shape
        for i in range(n_rows):
            for j in range(n_cols):
                val = int(round(arr[i, j]))
                color = "white" if norm[i, j] >= 0.55 else "#111827"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7.5)

        if n_rows > NONE_IDX and n_cols > NONE_IDX:
            for r_idx, c_idx in ((SCRATCH_IDX, NONE_IDX), (NONE_IDX, SCRATCH_IDX)):
                rect = patches.Rectangle(
                    (c_idx - 0.5, r_idx - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="#dc2626",
                    linewidth=1.8,
                )
                ax.add_patch(rect)

        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=35, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Pred", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.set_title(title, fontsize=9, pad=8)
        fig.tight_layout()

        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="png", bbox_inches="tight")
            buf.seek(0)
            with Image.open(buf) as raw_img:
                rgb_img = raw_img.convert("RGB")
                rgb_img.load()
                return rgb_img
        finally:
            buf.close()
    finally:
        plt.close(fig)


def ensure_experiment(client: MlflowClient, name: str, artifact_root: Path) -> str:
    """Get or create an MLflow experiment backed by artifact_root."""
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    return client.create_experiment(name, artifact_location=to_uri(artifact_root / name))


def index_existing_runs(
    client: MlflowClient, experiment_id: str
) -> dict[str, tuple[str, str | None, str | None]]:
    """Fetch all active runs paginated and map source_path -> (run_id, source_mtime, sync_version)."""
    existing: dict[str, tuple[str, str | None, str | None]] = {}
    page_token: str | None = None
    while True:
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            run_view_type=ViewType.ACTIVE_ONLY,
            max_results=1000,
            page_token=page_token,
        )
        for r in runs:
            src = r.data.tags.get("source_path")
            if src:
                existing[src] = (
                    r.info.run_id,
                    r.data.tags.get("source_mtime"),
                    r.data.tags.get("sync_version"),
                )
        page_token = getattr(runs, "token", None)
        if not page_token:
            break
    return existing


def log_batch_chunked(
    client: MlflowClient,
    run_id: str,
    metrics: list[Metric],
    params: list[Param],
    tags: list[RunTag],
) -> None:
    """Log params (<=100), tags (<=100), and metrics (<=1000) within MLflow limits."""
    p_idx = t_idx = m_idx = 0
    while p_idx < len(params) or t_idx < len(tags) or m_idx < len(metrics):
        p_chunk = params[p_idx : p_idx + 100]
        t_chunk = tags[t_idx : t_idx + 100]
        m_chunk = metrics[m_idx : m_idx + 1000]
        client.log_batch(run_id, metrics=m_chunk, params=p_chunk, tags=t_chunk)
        p_idx += len(p_chunk)
        t_idx += len(t_chunk)
        m_idx += len(m_chunk)


def is_up_to_date(
    existing: dict[str, tuple[str, str | None, str | None]],
    source_path: str,
    source_mtime: str,
) -> bool:
    """Return True if existing MLflow run already matches source_mtime and SYNC_VERSION."""
    prev = existing.get(source_path)
    return prev is not None and prev[1] == source_mtime and prev[2] == SYNC_VERSION


def sync_single_run(
    client: MlflowClient,
    experiment_id: str,
    existing: dict[str, tuple[str, str | None, str | None]],
    source_path: str,
    source_mtime: str,
    run_name: str,
    params_map: dict[str, Any],
    tags_map: dict[str, Any],
    metrics_list: list[Metric],
    images_map: dict[str, Image.Image] | None = None,
) -> str:
    """Create or replace a single MLflow run idempotently; returns 'skipped'|'imported'|'updated'."""
    if is_up_to_date(existing, source_path, source_mtime):
        return "skipped"

    prev = existing.get(source_path)
    status_label = "imported"
    if prev is not None:
        client.delete_run(prev[0])
        status_label = "updated"

    merged_tags = {
        "source_path": source_path,
        "source_mtime": source_mtime,
        "sync_version": SYNC_VERSION,
        **tags_map,
    }
    tag_objs = [RunTag(sanitize_key(k), str(v)[:4999]) for k, v in merged_tags.items() if v is not None]
    param_objs = []
    seen_params: set[str] = set()
    for k, v in params_map.items():
        sv = to_param_str(v)
        sk = sanitize_key(k)
        if sv is not None and sk not in seen_params:
            seen_params.add(sk)
            param_objs.append(Param(sk, sv))

    run = client.create_run(experiment_id=experiment_id, run_name=run_name)
    run_id = run.info.run_id
    try:
        log_batch_chunked(client, run_id, metrics_list, param_objs, tag_objs)
        for img_key, img in (images_map or {}).items():
            client.log_image(run_id, img, key=img_key, step=0, synchronous=True)
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.delete_run(run_id)
        raise
    existing[source_path] = (run_id, source_mtime, SYNC_VERSION)
    return status_label


def build_run_payload(
    path: Path, repo_root: Path
) -> tuple[str, dict[str, Any], dict[str, Any], list[Metric], dict[str, Image.Image]]:
    """Parse one runs/**/metrics.json into run_name, params, tags, metrics, and confusion images."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rel_dir = path.parent.relative_to(repo_root / "runs").as_posix()
    args = data.get("args") if isinstance(data.get("args"), dict) else {}

    tags_map = {
        "stage": data.get("stage"),
        "arch": args.get("arch"),
        "method": args.get("method"),
        "frac": args.get("frac"),
        "seed": args.get("seed"),
    }

    params_map: dict[str, Any] = dict(args)
    for k in ("n_labeled", "n_sub", "n_unlabeled", "best_epoch"):
        if k in data:
            params_map[k] = data[k]

    ts = int(time.time() * 1000)
    metrics_list: list[Metric] = []
    images_map: dict[str, Image.Image] = {}

    for split in ("val", "test"):
        block = data.get(split)
        if not isinstance(block, dict):
            continue
        for top_key in ("macro_f1", "acc"):
            if is_finite_number(block.get(top_key)):
                metrics_list.append(Metric(f"{split}_{top_key}", float(block[top_key]), ts, 0))
        for field, prefix in (
            ("per_class_f1", "f1"),
            ("per_class_precision", "prec"),
            ("per_class_recall", "rec"),
        ):
            per_cls = block.get(field)
            if isinstance(per_cls, dict):
                for cls_name, val in per_cls.items():
                    if is_finite_number(val):
                        metrics_list.append(
                            Metric(sanitize_key(f"{split}_{prefix}_{cls_name}"), float(val), ts, 0)
                        )
        cm = block.get("confusion")
        if (
            isinstance(cm, list)
            and len(cm) == len(CLASSES)
            and all(isinstance(r, list) and len(r) == len(CLASSES) for r in cm)
        ):
            s_tp = int(cm[SCRATCH_IDX][SCRATCH_IDX])
            s_to_n = int(cm[SCRATCH_IDX][NONE_IDX])
            n_to_s = int(cm[NONE_IDX][SCRATCH_IDX])
            metrics_list.append(Metric(f"{split}_scratch_tp", float(s_tp), ts, 0))
            metrics_list.append(Metric(f"{split}_scratch_to_none", float(s_to_n), ts, 0))
            metrics_list.append(Metric(f"{split}_none_to_scratch", float(n_to_s), ts, 0))

            macro_f1 = float(block.get("macro_f1", 0.0)) if is_finite_number(block.get("macro_f1")) else 0.0
            per_f1 = block.get("per_class_f1") if isinstance(block.get("per_class_f1"), dict) else {}
            s_f1 = float(per_f1.get("Scratch", 0.0)) if is_finite_number(per_f1.get("Scratch")) else 0.0
            title = f"{split.upper()} | Macro {macro_f1:.4f} | S_F1 {s_f1:.4f} | S->n {s_to_n} | n->S {n_to_s}"
            images_map[f"confusion_{split}"] = render_confusion_image(cm, title)

    history = data.get("history")
    if isinstance(history, list) and history:
        epochs = [e.get("epoch") for e in history if isinstance(e, dict) and is_finite_number(e.get("epoch"))]
        use_seq_step = len(epochs) != len(history) or len(epochs) != len(set(int(x) for x in epochs))
        for idx, entry in enumerate(history):
            if not isinstance(entry, dict):
                continue
            step = (idx + 1) if use_seq_step else int(entry["epoch"])
            for field in HIST_NUMERIC_FIELDS:
                val = entry.get(field)
                if is_finite_number(val):
                    metrics_list.append(Metric(sanitize_key(f"hist_{field}"), float(val), ts, step))

    return rel_dir, params_map, tags_map, metrics_list, images_map


def configure_tracing(
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
) -> tuple[str, str]:
    """Configure MLflow tracing to target an existing tracking server and experiment ID.

    Explicit arguments take precedence over MLFLOW_TRACKING_URI / MLFLOW_EXPERIMENT_ID,
    falling back to http://127.0.0.1:5000 and experiment ID '1'. Never creates a new experiment.
    """
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACING_URI
    exp_id = str(experiment_id or os.environ.get("MLFLOW_EXPERIMENT_ID") or DEFAULT_TRACING_EXPERIMENT_ID)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_id=exp_id)
    return uri, exp_id


def sync_all(
    repo_root: Path,
    db_path: Path,
    artifact_root: Path,
    tracing_uri: str | None = None,
    tracing_experiment_id: str | None = None,
    enable_tracing: bool = True,
) -> int:
    """Sync all WM-811K runs and SP-WNet benchmark rows; returns exit code (0 on success)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_root.mkdir(parents=True, exist_ok=True)

    if enable_tracing:
        resolved_uri, resolved_exp_id = configure_tracing(tracing_uri, tracing_experiment_id)
    else:
        resolved_uri, resolved_exp_id = "", ""

    client = MlflowClient(tracking_uri=to_sqlite_uri(db_path))
    counts = {"imported": 0, "updated": 0, "skipped": 0, "errors": 0}

    def _run_sync() -> dict[str, int]:
        # 1. WM811K-Runs
        runs_exp_id = ensure_experiment(client, "WM811K-Runs", artifact_root)
        existing_runs = index_existing_runs(client, runs_exp_id)
        metric_files = sorted((repo_root / "runs").rglob("metrics.json"))
        runs_counts = {"imported": 0, "updated": 0, "skipped": 0, "errors": 0}
        with mlflow.start_span(name="sync_wm811k_runs", span_type=SpanType.RETRIEVER) as runs_span:
            runs_span.set_inputs(
                {
                    "runs_dir": str(repo_root / "runs"),
                    "n_metric_files": len(metric_files),
                    "target_experiment_id": runs_exp_id,
                }
            )
            synced_paths: list[str] = []
            for path in metric_files:
                source_path = path.relative_to(repo_root).as_posix()
                source_mtime = str(path.stat().st_mtime_ns)
                if is_up_to_date(existing_runs, source_path, source_mtime):
                    counts["skipped"] += 1
                    runs_counts["skipped"] += 1
                    continue
                try:
                    with mlflow.start_span(name="sync_single_run", span_type=SpanType.TOOL) as item_span:
                        item_span.set_inputs({"source_path": source_path})
                        run_name, params_map, tags_map, metrics_list, images_map = build_run_payload(path, repo_root)
                        res = sync_single_run(
                            client,
                            runs_exp_id,
                            existing_runs,
                            source_path,
                            source_mtime,
                            run_name,
                            params_map,
                            tags_map,
                            metrics_list,
                            images_map=images_map,
                        )
                        item_span.set_outputs({"run_name": run_name, "action": res, "n_metrics": len(metrics_list)})
                    counts[res] += 1
                    runs_counts[res] += 1
                    synced_paths.append(source_path)
                except Exception as exc:
                    counts["errors"] += 1
                    runs_counts["errors"] += 1
                    print(f"[ERROR] {source_path}: {exc}", file=sys.stderr)
            runs_span.set_outputs({**runs_counts, "synced_paths_sample": synced_paths[:10]})

        # 2. WM811K-SP-WNet-Bench
        bench_csv = repo_root / "results" / "sp_wnet_bench" / "benchmark_summary.csv"
        sens_png = repo_root / "results" / "sp_wnet_bench" / "class_factor_sensitivity.png"
        if bench_csv.is_file():
            bench_exp_id = ensure_experiment(client, "WM811K-SP-WNet-Bench", artifact_root)
            existing_bench = index_existing_runs(client, bench_exp_id)
            csv_mtime = str(bench_csv.stat().st_mtime_ns)
            ts = int(time.time() * 1000)
            sens_img: Image.Image | None = None
            bench_counts = {"imported": 0, "updated": 0, "skipped": 0, "errors": 0}

            with mlflow.start_span(name="sync_sp_wnet_bench", span_type=SpanType.RETRIEVER) as bench_span:
                bench_span.set_inputs({"csv_path": str(bench_csv), "target_experiment_id": bench_exp_id})
                with bench_csv.open("r", encoding="utf-8", newline="") as fh:
                    for row in csv.DictReader(fh):
                        model = (row.get("model") or "").strip()
                        if not model:
                            continue
                        source_path = f"sp_wnet_bench::{model}"
                        if is_up_to_date(existing_bench, source_path, csv_mtime):
                            counts["skipped"] += 1
                            bench_counts["skipped"] += 1
                            continue
                        try:
                            params_map = {"model": model, "params": row.get("params")}
                            tags_map = {"model": model}
                            metrics_list: list[Metric] = []
                            for col, raw in row.items():
                                if col in ("model", "params") or raw is None or raw == "":
                                    continue
                                try:
                                    num = float(raw)
                                except ValueError:
                                    continue
                                if math.isfinite(num):
                                    metrics_list.append(Metric(sanitize_key(col), num, ts, 0))
                            images_map = None
                            if model in ("spwnet_gate", "spwnet_full") and sens_png.is_file():
                                if sens_img is None:
                                    with Image.open(sens_png) as raw_sens:
                                        sens_img = raw_sens.convert("RGB")
                                        sens_img.load()
                                images_map = {"class_factor_sensitivity": sens_img}
                            res = sync_single_run(
                                client,
                                bench_exp_id,
                                existing_bench,
                                source_path,
                                csv_mtime,
                                model,
                                params_map,
                                tags_map,
                                metrics_list,
                                images_map=images_map,
                            )
                            counts[res] += 1
                            bench_counts[res] += 1
                        except Exception as exc:
                            counts["errors"] += 1
                            bench_counts["errors"] += 1
                            print(f"[ERROR] {source_path}: {exc}", file=sys.stderr)
                bench_span.set_outputs(bench_counts)
        return dict(counts)

    if enable_tracing:
        with mlflow.start_span(name="wm811k_mlflow_sync", span_type=SpanType.CHAIN) as root_span:
            root_span.set_inputs(
                {
                    "repo_root": str(repo_root),
                    "tracking_uri": resolved_uri,
                    "experiment_id": resolved_exp_id,
                }
            )
            mlflow.update_current_trace(tags={"app": "capstone-WM-811K", "operation": "sync_mlflow"})
            out_counts = _run_sync()
            root_span.set_outputs(out_counts)
        trace_id = mlflow.get_last_active_trace_id()
        print(f"MLflow trace_id={trace_id}", flush=True)
        mlflow.flush_trace_async_logging()
    else:
        _run_sync()

    print(
        f"MLflow sync complete: imported={counts['imported']}, "
        f"updated={counts['updated']}, skipped={counts['skipped']}, errors={counts['errors']}"
    )
    return 1 if counts["errors"] > 0 else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync WM-811K metrics into local MLflow.")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Path to capstone-WM-811K repo")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to MLflow SQLite DB")
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS, help="Path to MLflow artifact root")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help=f"MLflow tracking server URI for tracing (default: MLFLOW_TRACKING_URI or {DEFAULT_TRACING_URI})",
    )
    parser.add_argument(
        "--experiment-id",
        default=None,
        help=f"Existing MLflow experiment ID for tracing (default: MLFLOW_EXPERIMENT_ID or {DEFAULT_TRACING_EXPERIMENT_ID})",
    )
    parser.add_argument("--no-trace", action="store_true", help="Disable MLflow tracing")
    args = parser.parse_args()
    return sync_all(
        args.repo,
        args.db,
        args.artifacts,
        tracing_uri=args.tracking_uri,
        tracing_experiment_id=args.experiment_id,
        enable_tracing=not args.no_trace,
    )


if __name__ == "__main__":
    raise SystemExit(main())
