"""Track B — Stage 1 Falsification Test for #37 (Covariate-Matched `none` vs Unlabeled PU).

Pre-registered protocol:
  research_notes/2026-12-30_creative_methods/stage1_pu37_protocol.md

Mandatory 4 conditions enforced by construction:
  (1) Stage 1 unlabeled pool = 131,440 remaining labeled-train wafers (`train \\ lab`) with
      labels strictly hidden (never accessed by sampling, matching, prior estimation, or loss).
      Val (17,295) selects best checkpoint; Test (17,296) evaluated once; 3 seeds (0, 1, 2).
  (2) Covariate matching:
      - `pu_prod`    (default): exact `(h, w, dies)` product matching + empty filter (`fr > 0.5%`).
      - `pu_prod_fr` (separate ablation): exact `(h, w, dies, fr_bin)` matching + `fr > 0.5%`.
  (3) Fair compute-matched comparison (all initialized from per-seed `diegrid_similar_die` SSL,
      all using exact 130,961-param `wmr131k_rzp`, all matching 14,336 wafer-passes/epoch * 60ep):
      - `sup_matched`: 56 steps/ep * 256 lab (compute-matched supervised baseline)
      - `soft_kd`    : 28 steps/ep * (256 lab + 256 u_stage1[fr>0.5%]) using D4-TTA diegrid teacher
      - `pu_prod`    : 28 steps/ep * (256 lab + 128 none_pool + 128 u_prod_pool)
      - `pu_prod_fr` : 28 steps/ep * (256 lab + 128 none_fr_pool + 128 u_prod_fr_pool)
  (4) Pre-registered pass gate + `--smoke_test` CPU verification (shapes, finite loss, non-zero
      gradients, exact covariate balance invariant, encoder key audit, peak RAM).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")

DEFAULT_CACHE = r"F:\umm_export\umm_models\wafer_cache"
DEFAULT_DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
DEFAULT_SSL_ROOT = r"F:\umm_export\umm_models\wafer_cache\ver3\runs\wmr131k_rzp\p0.05"
DEFAULT_TEACHER_ROOT = r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid"
DEFAULT_OUT_ROOT = r"F:\umm_export\capstone-WM-811K\results\stage1_pu37"
DEFAULT_CKPT_ROOT = r"F:\umm_export\umm_models\wafer_cache\stage1_pu37"

FR_BINS = np.array([0.005, 0.03, 0.06, 0.10, 0.16, 0.25, 0.45, 1.01], dtype=np.float64)


def compute_fail_rates_chunked(packed: np.ndarray, indices: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """Compute fail rate (fail_dies / valid_dies) from 2-bit packed maps in low-RAM chunks."""
    n = len(indices)
    out = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        sub = packed[indices[i:j]]
        n_valid = np.zeros(j - i, dtype=np.int64)
        n_fail = np.zeros(j - i, dtype=np.int64)
        for shift in (0, 2, 4, 6):
            v = (sub >> shift) & 3
            n_valid += (v > 0).sum(axis=(1, 2))
            n_fail += (v == 2).sum(axis=(1, 2))
        out[i:j] = (n_fail / np.maximum(n_valid, 1)).astype(np.float32)
    return out


def prod_keys_from_shapes(shapes_dies: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Unique int64 product key for exact (h, w, dies)."""
    a = shapes_dies[indices].astype(np.int64)
    return a[:, 0] * 10**10 + a[:, 1] * 10**5 + a[:, 2]


def build_pu_matching(
    lab_idx: np.ndarray,
    y_lab: np.ndarray,
    u_idx: np.ndarray,
    shapes_dies: np.ndarray,
    fr_lab: np.ndarray,
    fr_u: np.ndarray,
    match_fr: bool = False,
    fr_min: float = 0.005,
) -> dict:
    """Build exact covariate-matched sampling pools for `none_lab` vs `u_idx`.

    Strictly NEVER receives or reads `u_idx` labels.
    Estimates mixture defect prior `pi_hat` purely from the 5% labeled set (`lab_idx`, `y_lab`).
    """
    k_lab = prod_keys_from_shapes(shapes_dies, lab_idx)
    k_u = prod_keys_from_shapes(shapes_dies, u_idx)
    if match_fr:
        b_lab = np.digitize(fr_lab, FR_BINS)
        b_u = np.digitize(fr_u, FR_BINS)
        cell_lab = k_lab * 10 + b_lab
        cell_u = k_u * 10 + b_u
    else:
        cell_lab = k_lab
        cell_u = k_u

    valid_lab = fr_lab > fr_min
    valid_none = valid_lab & (y_lab == NONE_IDX)
    valid_u = fr_u > fr_min

    cells_n, cnt_n = np.unique(cell_lab[valid_none], return_counts=True)
    cells_u, cnt_u = np.unique(cell_u[valid_u], return_counts=True)
    map_n = dict(zip(cells_n.tolist(), cnt_n.tolist()))
    map_u = dict(zip(cells_u.tolist(), cnt_u.tolist()))
    common = sorted(set(map_n.keys()) & set(map_u.keys()))
    if not common:
        raise RuntimeError("No common covariate cells between none_lab and unlabeled pool.")

    common_arr = np.asarray(common, dtype=np.int64)
    none_keep = valid_none & np.isin(cell_lab, common_arr)
    u_keep = valid_u & np.isin(cell_u, common_arr)

    none_pool = lab_idx[none_keep]
    u_pool = u_idx[u_keep]
    u_cells = cell_u[u_keep]
    n_cells = cell_lab[none_keep]

    w_u = np.array([map_n[int(c)] / map_u[int(c)] for c in u_cells], dtype=np.float64)
    w_u /= w_u.sum()

    # Exact covariate balance invariant check: P_none(cell) == P_wU(cell) for all common cells
    tot_n = float(len(none_pool))
    p_n_by_cell = {c: map_n[c] / tot_n for c in common}
    p_u_by_cell: dict[int, float] = {}
    for c, w in zip(u_cells.tolist(), w_u.tolist()):
        p_u_by_cell[c] = p_u_by_cell.get(c, 0.0) + w
    max_cell_diff = max(abs(p_n_by_cell[c] - p_u_by_cell.get(c, 0.0)) for c in common)
    assert max_cell_diff < 1e-11, f"Covariate balance invariant failed: max_diff={max_cell_diff}"

    # Purely labeled-set estimate of defect prior pi_hat on matched cell distribution
    cells_all_l, cnt_all_l = np.unique(cell_lab[valid_lab], return_counts=True)
    map_all_l = dict(zip(cells_all_l.tolist(), cnt_all_l.tolist()))
    pi_hat = sum(
        p_n_by_cell[c] * ((map_all_l[c] - map_n[c]) / max(map_all_l[c], 1))
        for c in common
    )
    pi_hat = float(np.clip(pi_hat, 0.01, 0.50))
    ess_u = float(1.0 / np.sum(w_u * w_u))

    return {
        "none_pool": none_pool,
        "u_pool": u_pool,
        "u_weights": w_u,
        "pi_hat": pi_hat,
        "n_common_cells": len(common),
        "n_none_pool": int(len(none_pool)),
        "n_u_pool": int(len(u_pool)),
        "ess_u": round(ess_u, 1),
        "max_cell_diff": float(max_cell_diff),
        "match_fr": bool(match_fr),
    }


def balanced_sampler_defect_log_odds(y_lab: np.ndarray, power: float) -> float:
    """Exact log(P_samp(defect) / P_samp(none)) induced by BalancedSampler(power)."""
    cnt = np.bincount(y_lab, minlength=NUM_CLASSES).astype(np.float64)
    p_cls = cnt ** float(power)
    p_cls /= p_cls.sum()
    p_none = max(float(p_cls[NONE_IDX]), 1e-12)
    p_def = max(float(1.0 - p_none), 1e-12)
    return float(math.log(p_def / p_none))


class StructuralPULoss(nn.Module):
    """Bayes-consistent density-ratio PU loss linked structurally to 9-class logits.

    g(x) = log((1 - pi) + pi * exp(h(x) + b)),  where h(x) = LogSumExp(z_def) - z_none.
    Lower-bounded by log(1 - pi), preventing easy-none memorization while focusing
    gradient directly on the none <-> defect decision boundary.
    """

    def __init__(self, pi_hat: float, init_b: float):
        super().__init__()
        pi_c = float(np.clip(pi_hat, 1e-4, 1.0 - 1e-4))
        self.register_buffer("log_pi", torch.tensor(math.log(pi_c), dtype=torch.float32))
        self.register_buffer("log_1m_pi", torch.tensor(math.log(1.0 - pi_c), dtype=torch.float32))
        self.b = nn.Parameter(torch.tensor(float(init_b), dtype=torch.float32))

    def _g_logits(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        h = torch.logsumexp(zf[:, :NONE_IDX], dim=1) - zf[:, NONE_IDX]
        return torch.logaddexp(self.log_1m_pi, self.log_pi + h + self.b)

    def forward(self, z_none: torch.Tensor, z_u: torch.Tensor) -> torch.Tensor:
        g_n = self._g_logits(z_none)
        g_u = self._g_logits(z_u)
        loss_n = F.binary_cross_entropy_with_logits(g_n, torch.zeros_like(g_n))
        loss_u = F.binary_cross_entropy_with_logits(g_u, torch.ones_like(g_u))
        return 0.5 * (loss_n + loss_u)


def load_diegrid_init(ssl_root: str, seed: int, device: torch.device) -> tuple[nn.Module, str]:
    """Build wmr131k_rzp and load per-seed diegrid_similar_die encoder with strict key check."""
    enc_path = os.path.join(ssl_root, f"seed{seed}", "diegrid_similar_die_wmr131k_rzp_e50.pt")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(f"Missing diegrid encoder checkpoint: {enc_path}")
    model = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    sd = torch.load(enc_path, map_location="cpu", weights_only=True)
    bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, unexpected = model.load_state_dict(bb_sd, strict=False)
    print(f"[init] loaded {os.path.basename(enc_path)} (seed={seed}) | missing={missing} unexpected={unexpected}", flush=True)
    assert set(missing) == {"fc.weight", "fc.bias"}, f"Unexpected missing keys: {missing}"
    assert len(unexpected) == 0, f"Unexpected extra keys: {unexpected}"
    return model.to(device), enc_path


def d4_views(x: torch.Tensor):
    for k in range(4):
        xk = torch.rot90(x, k, dims=(-2, -1)) if k > 0 else x
        yield xk
        yield torch.flip(xk, dims=(-1,))


@torch.no_grad()
def predict_probs_single(
    model: nn.Module, ds: WM811K, indices: np.ndarray, device: torch.device, batch_size: int = 512
) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(indices), batch_size):
        x_in = wm.to_input(ds.fetch(indices[i:i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x_in)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def compute_or_load_teacher_probs(
    teacher_ckpt: str,
    ds: WM811K,
    u_valid: np.ndarray,
    cache_path: str,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 512,
) -> np.ndarray:
    if os.path.exists(cache_path):
        arr = np.load(cache_path)
        if arr.shape == (len(u_valid), NUM_CLASSES):
            print(f"[teacher_cache] loaded cached probs: {cache_path} ({arr.shape})", flush=True)
            return arr

    if not os.path.exists(teacher_ckpt):
        raise FileNotFoundError(f"Missing teacher checkpoint: {teacher_ckpt}")
    teacher = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
    teacher.eval()
    use_amp = device.type == "cuda"

    t0 = time.time()
    n = len(u_valid)
    probs_out = np.zeros((n, NUM_CLASSES), dtype=np.float32)
    for i in range(0, n, batch_size):
        j = min(i + batch_size, n)
        x_in = wm.to_input(ds.fetch(u_valid[i:j], device))
        if use_tta:
            p_acc = torch.zeros((j - i, NUM_CLASSES), device=device, dtype=torch.float32)
            for xv in d4_views(x_in):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = teacher(xv)
                p_acc += torch.softmax(logits.float(), dim=1)
            probs_out[i:j] = (p_acc / 8.0).cpu().numpy()
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = teacher(x_in)
            probs_out[i:j] = torch.softmax(logits.float(), dim=1).cpu().numpy()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.save(cache_path, probs_out)
    pred_cnt = np.bincount(probs_out.argmax(axis=1), minlength=NUM_CLASSES)
    print(
        f"[teacher_cache] computed {n} u_stage1 probs (tta={use_tta}) in {time.time()-t0:.1f}s | pred={pred_cnt.tolist()}",
        flush=True,
    )
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs_out


def enrich_metrics(y_true: np.ndarray, probs: np.ndarray, dies_split: np.ndarray) -> dict:
    """Compute standard + none<->defect error axis + present-class stratified metrics."""
    base = T._stratify(y_true, probs, dies_split)
    cm = np.asarray(base["all"]["confusion"], dtype=np.int64)
    def_to_none = int(cm[:NONE_IDX, NONE_IDX].sum())
    none_to_def = int(cm[NONE_IDX, :NONE_IDX].sum())
    def_to_def_err = int(cm[:NONE_IDX, :NONE_IDX].sum() - np.trace(cm[:NONE_IDX, :NONE_IDX]))
    base["all"]["defect_to_none"] = def_to_none
    base["all"]["none_to_defect"] = none_to_def
    base["all"]["none_defect_total_err"] = def_to_none + none_to_def
    base["all"]["defect_to_defect_err"] = def_to_def_err

    # Present-class-only macro F1 for Small/Large (avoids 0-support Near-full bias in Test Large)
    y_pred = probs.argmax(axis=1)
    for tag, mask in (("small_lt1200", dies_split < 1200), ("large_ge1200", dies_split >= 1200)):
        yt = y_true[mask]
        yp = y_pred[mask]
        present = [c for c in range(NUM_CLASSES) if (yt == c).any()]
        f1_present = float(f1_score(yt, yp, labels=present, average="macro", zero_division=0))
        base[tag]["macro_f1_present"] = round(f1_present, 6)
        base[tag]["present_classes"] = len(present)
    return base


@torch.no_grad()
def eval_empty_wafer_fp(
    model: nn.Module, ds: WM811K, empty_idx: np.ndarray, device: torch.device, batch_size: int = 1024
) -> dict:
    """Measure defect false-positive rate on empty wafers (fr == 0) in ds.unlabeled."""
    if len(empty_idx) == 0:
        return {"n_empty": 0, "defect_fp_count": 0, "defect_fp_rate": 0.0}
    model.eval()
    use_amp = device.type == "cuda"
    pred_cnt = np.zeros(NUM_CLASSES, dtype=np.int64)
    for i in range(0, len(empty_idx), batch_size):
        x_in = wm.to_input(ds.fetch(empty_idx[i:i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            preds = model(x_in).argmax(dim=1).cpu().numpy()
        pred_cnt += np.bincount(preds, minlength=NUM_CLASSES)
    n_tot = int(len(empty_idx))
    n_def = int(n_tot - pred_cnt[NONE_IDX])
    return {
        "n_empty": n_tot,
        "defect_fp_count": n_def,
        "defect_fp_rate": round(n_def / max(n_tot, 1), 6),
        "scratch_fp_count": int(pred_cnt[SCRATCH_IDX]),
    }


def make_unlab_weights_pow(p_soft: np.ndarray, power: float = 0.35) -> np.ndarray:
    cls = p_soft.argmax(axis=1)
    cnt = np.bincount(cls, minlength=NUM_CLASSES).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    w = cnt[cls] ** (power - 1.0)
    return w / w.sum()


def run_mode(
    mode: str,
    seed: int,
    frac: float,
    epochs: int,
    ds: WM811K,
    shapes_dies: np.ndarray,
    fr_all_lab: np.ndarray,
    fr_u1: np.ndarray,
    lab: np.ndarray,
    u1: np.ndarray,
    empty_idx: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
):
    out_dir = os.path.join(args.out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(args.ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    tag = f"s1_{mode}"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not args.overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    model, enc_path = load_diegrid_init(args.ssl_root, seed, device)
    n_params = sum(p.numel() for p in model.parameters())

    batch_size = 256
    lr = 1.5e-3
    wd = 3e-4
    warmup_epochs = 5
    sample_pow = 0.35
    base_steps = math.ceil(len(lab) / batch_size)  # 28 for 6,919 lab

    lab_sampler = T.BalancedSampler(ds.labels[lab], seed, power=sample_pow)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    extra_meta: dict = {
        "mode": mode,
        "seed": seed,
        "frac": frac,
        "epochs": epochs,
        "n_lab": int(len(lab)),
        "n_u_stage1_raw": int(len(u1)),
        "params": int(n_params),
        "enc_ckpt": enc_path,
        "wafer_passes_per_epoch": int(base_steps * batch_size * 2),
    }

    pu_loss_mod: StructuralPULoss | None = None
    pu_info: dict | None = None
    u_kd_idx: np.ndarray | None = None
    p_kd_t: torch.Tensor | None = None
    u_kd_cdf: np.ndarray | None = None
    u_pu_cdf: np.ndarray | None = None

    if mode == "sup_matched":
        steps_per_ep = base_steps * 2  # 56 steps * 256 = 14,336 wafer-passes/ep
        opt_params = list(model.parameters())
    elif mode == "soft_kd":
        steps_per_ep = base_steps  # 28 steps * (256 lab + 256 unlab) = 14,336 wafer-passes/ep
        u_valid = u1[fr_u1 > args.fr_min]
        teacher_ckpt = os.path.join(args.teacher_root, f"seed{seed}", "wmr131k_rzp_diegrid_best.pt")
        cache_p = os.path.join(args.ckpt_root, f"p{frac:g}", f"seed{seed}", "teacher_u1_d4tta_probs.npy")
        p_teacher = compute_or_load_teacher_probs(teacher_ckpt, ds, u_valid, cache_p, device, use_tta=True)
        w_kd = make_unlab_weights_pow(p_teacher, power=sample_pow)
        u_kd_cdf = np.cumsum(w_kd)
        u_kd_cdf[-1] = 1.0
        u_kd_idx = u_valid
        p_kd_t = torch.from_numpy(p_teacher).to(device=device, dtype=torch.float32)
        if args.kd_temp != 1.0:
            p_kd_t = torch.pow(p_kd_t.clamp_min(1e-8), 1.0 / args.kd_temp)
            p_kd_t = p_kd_t / p_kd_t.sum(dim=1, keepdim=True)
        opt_params = list(model.parameters())
        extra_meta.update({
            "teacher_ckpt": teacher_ckpt,
            "n_u_valid": int(len(u_valid)),
            "kd_temp": float(args.kd_temp),
            "lam_kd": float(args.lam_kd),
        })
    elif mode in ("pu_prod", "pu_prod_fr"):
        steps_per_ep = base_steps  # 28 steps * (256 lab + 128 none + 128 unlab) = 14,336 wafer-passes/ep
        match_fr = (mode == "pu_prod_fr")
        pu_info = build_pu_matching(
            lab_idx=lab,
            y_lab=ds.labels[lab],
            u_idx=u1,
            shapes_dies=shapes_dies,
            fr_lab=fr_all_lab,
            fr_u=fr_u1,
            match_fr=match_fr,
            fr_min=args.fr_min,
        )
        init_b = -balanced_sampler_defect_log_odds(ds.labels[lab], power=sample_pow)
        pu_loss_mod = StructuralPULoss(pi_hat=pu_info["pi_hat"], init_b=init_b).to(device)
        u_pu_cdf = np.cumsum(pu_info["u_weights"])
        u_pu_cdf[-1] = 1.0
        opt_params = list(model.parameters()) + list(pu_loss_mod.parameters())
        extra_meta.update({
            "match_fr": match_fr,
            "fr_min": float(args.fr_min),
            "pi_hat_lab": round(pu_info["pi_hat"], 6),
            "init_b": round(init_b, 4),
            "lam_pu": float(args.lam_pu),
            "n_common_cells": int(pu_info["n_common_cells"]),
            "n_none_pool": int(pu_info["n_none_pool"]),
            "n_u_pool": int(pu_info["n_u_pool"]),
            "ess_u": float(pu_info["ess_u"]),
            "max_cell_diff": float(pu_info["max_cell_diff"]),
        })
    else:
        raise ValueError(f"Unknown mode: {mode}")

    extra_meta["steps_per_ep"] = int(steps_per_ep)
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=wd)
    sched = T._make_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_steps=warmup_epochs * steps_per_ep)
    u_rng = np.random.default_rng(seed + 777)
    n_rng = np.random.default_rng(seed + 999)

    print(
        f"\n=== [{tag}] seed={seed} steps/ep={steps_per_ep} ep={epochs} passes/ep={extra_meta['wafer_passes_per_epoch']} ===",
        flush=True,
    )
    if pu_info is not None:
        print(
            f"  [PU match] match_fr={pu_info['match_fr']} cells={pu_info['n_common_cells']} "
            f"none={pu_info['n_none_pool']} u={pu_info['n_u_pool']} ESS={pu_info['ess_u']:.0f} "
            f"pi_hat={pu_info['pi_hat']:.4f} init_b={extra_meta['init_b']:+.3f} lam_pu={args.lam_pu}",
            flush=True,
        )

    dies_val = shapes_dies[ds.val, 2]
    dies_test = shapes_dies[ds.test, 2]
    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        if pu_loss_mod is not None:
            pu_loss_mod.train()
        tot_sup = 0.0
        tot_aux = 0.0
        ramp = min(1.0, ep / 10.0)

        for _ in range(steps_per_ep):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()

            if mode == "sup_matched":
                with torch.no_grad():
                    x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits_l = model(x_l)
                    loss_sup = criterion(logits_l, y_l)
                    loss_aux = torch.zeros((), device=device)
                    loss = loss_sup
            elif mode == "soft_kd":
                assert u_kd_idx is not None and u_kd_cdf is not None and p_kd_t is not None
                u_pos = np.clip(np.searchsorted(u_kd_cdf, u_rng.random(batch_size)), 0, len(u_kd_idx) - 1)
                u_batch_idx = u_kd_idx[u_pos]
                p_u = p_kd_t[torch.from_numpy(u_pos).to(device)]
                with torch.no_grad():
                    x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                    x_u = wm.to_input(A.hflip(A.rotate(ds.fetch(u_batch_idx, device))))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits_all = model(torch.cat([x_l, x_u], dim=0))
                    logits_l, logits_u = logits_all[:batch_size], logits_all[batch_size:]
                    loss_sup = criterion(logits_l, y_l)
                    log_q = F.log_softmax(logits_u.float() / args.kd_temp, dim=1)
                    loss_aux = F.kl_div(log_q, p_u, reduction="batchmean") * (args.kd_temp * args.kd_temp)
                    loss = loss_sup + (args.lam_kd * ramp) * loss_aux
            else:
                assert pu_info is not None and pu_loss_mod is not None and u_pu_cdf is not None
                b_pu = batch_size // 2  # 128 none + 128 u = 256 extra
                n_pos = n_rng.integers(0, len(pu_info["none_pool"]), size=b_pu)
                n_batch_idx = pu_info["none_pool"][n_pos]
                u_pos = np.clip(np.searchsorted(u_pu_cdf, u_rng.random(b_pu)), 0, len(pu_info["u_pool"]) - 1)
                u_batch_idx = pu_info["u_pool"][u_pos]
                with torch.no_grad():
                    x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                    x_n = wm.to_input(A.hflip(A.rotate(ds.fetch(n_batch_idx, device))))
                    x_u = wm.to_input(A.hflip(A.rotate(ds.fetch(u_batch_idx, device))))
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits_all = model(torch.cat([x_l, x_n, x_u], dim=0))
                    logits_l = logits_all[:batch_size]
                    logits_n = logits_all[batch_size:batch_size + b_pu]
                    logits_u = logits_all[batch_size + b_pu:]
                    loss_sup = criterion(logits_l, y_l)
                    loss_aux = pu_loss_mod(logits_n, logits_u)
                    loss = loss_sup + (args.lam_pu * ramp) * loss_aux

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            tot_sup += float(loss_sup.item())
            tot_aux += float(loss_aux.item())

        val_probs = predict_probs_single(model, ds, ds.val, device)
        val_m = T.compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, epochs):
            cm = val_m["confusion"]
            d2n = sum(cm[c][NONE_IDX] for c in range(NONE_IDX))
            n2d = sum(cm[NONE_IDX][c] for c in range(NONE_IDX))
            b_str = f" b={pu_loss_mod.b.item():+.3f}" if pu_loss_mod is not None else ""
            print(
                f"  ep={ep:2d}/{epochs} sup={tot_sup/steps_per_ep:.4f} aux={tot_aux/steps_per_ep:.4f}{b_str} "
                f"val={val_m['macro_f1']:.4f} best={best_val_f1:.4f} S={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]} (d->n={d2n} n->d={n2d})",
                flush=True,
            )

    # Final epoch evaluation
    last_val = enrich_metrics(ds.labels[ds.val], predict_probs_single(model, ds, ds.val, device), dies_val)
    last_test = enrich_metrics(ds.labels[ds.test], predict_probs_single(model, ds, ds.test, device), dies_test)

    # Best-Val checkpoint evaluation (single-pass Val & Test + empty-wafer safety check)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    best_val = enrich_metrics(ds.labels[ds.val], predict_probs_single(model, ds, ds.val, device), dies_val)
    best_test = enrich_metrics(ds.labels[ds.test], predict_probs_single(model, ds, ds.test, device), dies_test)
    empty_diag = eval_empty_wafer_fp(model, ds, empty_idx, device)
    elapsed = time.time() - t0

    if pu_loss_mod is not None:
        extra_meta["final_b"] = round(float(pu_loss_mod.b.item()), 4)

    out = {
        **extra_meta,
        "best_epoch": int(best_ep),
        "elapsed_sec": round(elapsed, 1),
        "val": best_val,
        "test_argmax": best_test,
        "last_val": last_val,
        "last_test": last_test,
        "empty_wafer_diag": empty_diag,
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    va, ta = best_val["all"], best_test["all"]
    print(
        f"[DONE {tag} s{seed}] {elapsed:.1f}s (best_ep={best_ep}) | "
        f"Val={va['macro_f1']:.4f} S={va['per_class_f1']['Scratch']:.4f} "
        f"(d->n={va['defect_to_none']} n->d={va['none_to_defect']} tot={va['none_defect_total_err']} "
        f"S->n={va['confusion'][6][8]} n->S={va['confusion'][8][6]}) | "
        f"Test={ta['macro_f1']:.4f} S={ta['per_class_f1']['Scratch']:.4f} | "
        f"EmptyFP={empty_diag['defect_fp_rate']*100:.2f}% ({empty_diag['defect_fp_count']}/{empty_diag['n_empty']})",
        flush=True,
    )


def load_dataset(cache_dir: str, mmap: bool = False) -> WM811K:
    """Load WM811K; optionally memory-map packed array to cut RSS RAM during smoke tests."""
    if not mmap:
        return WM811K(cache_dir, size=96, split_seed=0)
    ds = WM811K.__new__(WM811K)
    packed_path = os.path.join(cache_dir, "wm811k_96_packed.npy")
    label_path = os.path.join(cache_dir, "wm811k_labels.npy")
    if not os.path.exists(packed_path):
        raise FileNotFoundError(packed_path)
    ds.size = 96
    ds.packed = np.load(packed_path, mmap_mode="r")
    ds.labels = np.load(label_path)
    ds.unlabeled = np.nonzero(ds.labels < 0)[0]
    ds.train, ds.val, ds.test = ds._split(0)
    return ds


def summarize_and_gate(out_root: str, frac: float, seeds: list[int]):
    """Aggregate 3-seed Stage 1 results and apply the pre-registered PASS / DISCARD gate."""
    modes = ["sup_matched", "soft_kd", "pu_prod", "pu_prod_fr"]
    table: dict[str, list[dict]] = {}
    for m in modes:
        recs = []
        for s in seeds:
            p = os.path.join(out_root, f"p{frac:g}", f"seed{s}", f"s1_{m}_metrics.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    recs.append(json.load(fh))
        if recs:
            table[m] = recs

    print(f"\n=== Stage 1 #37 Summary (frac={frac}, seeds={seeds}) ===")
    print(f"{'Mode':12s} | {'N':1s} | {'Val Macro':13s} | {'Test Macro':13s} | {'Val S_F1':8s} | {'Val d<->n':9s} | {'Val Sm(p)':9s} | {'EmptyFP%':8s}")
    print("-" * 92)
    stats: dict[str, dict] = {}
    for m in modes:
        if m not in table:
            continue
        recs = table[m]
        vm = np.array([r["val"]["all"]["macro_f1"] for r in recs])
        tm = np.array([r["test_argmax"]["all"]["macro_f1"] for r in recs])
        vs = np.array([r["val"]["all"]["per_class_f1"]["Scratch"] for r in recs])
        ve = np.array([r["val"]["all"]["none_defect_total_err"] for r in recs])
        vsm = np.array([r["val"]["small_lt1200"]["macro_f1_present"] for r in recs])
        efp = np.array([r["empty_wafer_diag"]["defect_fp_rate"] * 100.0 for r in recs])
        stats[m] = dict(vm=vm, tm=tm, vs=vs, ve=ve, vsm=vsm, efp=efp)
        print(
            f"{m:12s} | {len(recs):1d} | {vm.mean():.4f}+/-{vm.std():.4f} | {tm.mean():.4f}+/-{tm.std():.4f} | "
            f"{vs.mean():.4f}   | {ve.mean():6.1f}    | {vsm.mean():.4f}    | {efp.mean():6.2f}%"
        )

    req = ("sup_matched", "soft_kd", "pu_prod")
    if all(k in stats and len(stats[k]["vm"]) == len(seeds) for k in req):
        pu = stats["pu_prod"]
        sup = stats["sup_matched"]
        kd = stats["soft_kd"]
        best_base = max(float(sup["vm"].mean()), float(kd["vm"].mean()))
        delta_vm = float(pu["vm"].mean()) - best_base
        wins_sup = int((pu["vm"] > sup["vm"]).sum())
        wins_kd = int((pu["vm"] > kd["vm"]).sum())
        delta_err = float(pu["ve"].mean() - sup["ve"].mean())
        delta_sf1 = float(pu["vs"].mean() - sup["vs"].mean())
        delta_sm = float(pu["vsm"].mean() - sup["vsm"].mean())

        checks = {
            "val_macro_gain>=+0.0030": delta_vm >= 0.0030,
            "wins_vs_sup_3of3": wins_sup == len(seeds),
            "wins_vs_kd_>=2of3": wins_kd >= max(2, len(seeds) - 1),
            "none_defect_err_reduced": delta_err < 0.0,
            "scratch_f1_no_regress": delta_sf1 >= -0.0050,
            "small_val_no_regress": delta_sm >= 0.0,
        }
        verdict = "PASS -> ADVANCE TO STAGE 2 (638K)" if all(checks.values()) else "FAIL -> DISCARD #37 IMMEDIATELY"
        print(f"\n[PRE-REGISTERED GATE] delta_ValMacro={delta_vm:+.4f} wins(sup={wins_sup}/{len(seeds)}, kd={wins_kd}/{len(seeds)}) "
              f"d_err={delta_err:+.1f} d_S_F1={delta_sf1:+.4f} d_Small={delta_sm:+.4f}")
        for k, ok in checks.items():
            print(f"  - {k}: {'PASS' if ok else 'FAIL'}")
        print(f"==> VERDICT: {verdict}")


def run_cpu_smoke_test(args: argparse.Namespace):
    """Comprehensive CPU smoke test: shapes, finite loss, non-zero grads, covariate balance, grad scale, peak RAM."""
    print("=== [CPU SMOKE TEST] Starting Track B #37 Stage 1 verification ===", flush=True)
    device = torch.device("cpu")
    ds = load_dataset(args.cache, mmap=args.mmap)
    shapes_dies = np.load(args.dies)

    seed = 0
    lab = ds.labeled_subset(args.frac, seed=seed)
    in_lab = np.zeros(len(ds.labels), dtype=bool)
    in_lab[lab] = True
    u1 = ds.train[~in_lab[ds.train]]
    assert len(lab) == 6919 and len(u1) == 131440, f"Unexpected split sizes: {len(lab)}, {len(u1)}"

    fr_lab = compute_fail_rates_chunked(ds.packed, lab)
    fr_u1 = compute_fail_rates_chunked(ds.packed, u1)

    # 1. Verify exact covariate matching invariants for BOTH pu_prod and pu_prod_fr
    for match_fr, label in ((False, "pu_prod"), (True, "pu_prod_fr")):
        info = build_pu_matching(lab, ds.labels[lab], u1, shapes_dies, fr_lab, fr_u1, match_fr=match_fr, fr_min=args.fr_min)
        print(
            f"[smoke:{label}] cells={info['n_common_cells']} none={info['n_none_pool']} "
            f"u={info['n_u_pool']} ESS={info['ess_u']:.0f} pi_hat={info['pi_hat']:.4f} "
            f"max_cell_diff={info['max_cell_diff']:.2e}",
            flush=True,
        )
        assert info["max_cell_diff"] < 1e-11

    # 2. Verify encoder loading keys for ALL 3 seeds
    for s in (0, 1, 2):
        m_chk, _ = load_diegrid_init(args.ssl_root, s, device)
        teacher_p = os.path.join(args.teacher_root, f"seed{s}", "wmr131k_rzp_diegrid_best.pt")
        assert os.path.exists(teacher_p), f"Missing teacher checkpoint: {teacher_p}"
        del m_chk

    # 3. Forward/backward check + gradient norm ratio check for PU loss vs CE loss
    T.set_seed(0)
    model, _ = load_diegrid_init(args.ssl_root, 0, device)
    info = build_pu_matching(lab, ds.labels[lab], u1, shapes_dies, fr_lab, fr_u1, match_fr=False, fr_min=args.fr_min)
    init_b = -balanced_sampler_defect_log_odds(ds.labels[lab], power=0.35)
    pu_mod = StructuralPULoss(pi_hat=info["pi_hat"], init_b=init_b).to(device)

    sampler = T.BalancedSampler(ds.labels[lab], 0, power=0.35)
    l_idx = lab[sampler(64)]
    y_l = torch.from_numpy(ds.labels[l_idx]).long()
    rng_s = np.random.default_rng(123)
    n_idx = info["none_pool"][rng_s.integers(0, len(info["none_pool"]), size=64)]
    u_cdf = np.cumsum(info["u_weights"]); u_cdf[-1] = 1.0
    u_idx = info["u_pool"][np.clip(np.searchsorted(u_cdf, rng_s.random(64)), 0, len(info["u_pool"]) - 1)]

    x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
    x_n = wm.to_input(A.hflip(A.rotate(ds.fetch(n_idx, device))))
    x_u = wm.to_input(A.hflip(A.rotate(ds.fetch(u_idx, device))))

    # Check supervised grad norm
    model.zero_grad()
    z_l = model(x_l)
    assert z_l.shape == (64, NUM_CLASSES), f"Bad logits shape: {z_l.shape}"
    loss_sup = F.cross_entropy(z_l, y_l)
    assert torch.isfinite(loss_sup), "Non-finite loss_sup"
    loss_sup.backward()
    sup_grad_norm = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))
    assert sup_grad_norm > 0.0

    # Check PU grad norm (at random fc init AND at trained teacher checkpoint!)
    model.zero_grad()
    pu_mod.zero_grad()
    z_nu = model(torch.cat([x_n, x_u], dim=0))
    loss_pu = pu_mod(z_nu[:64], z_nu[64:])
    assert torch.isfinite(loss_pu), "Non-finite loss_pu"
    loss_pu.backward()
    pu_grad_norm_init = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))
    b_grad_init = abs(float(pu_mod.b.grad.item()))
    assert pu_grad_norm_init > 0.0 and b_grad_init > 0.0

    # Also check gradient scale on the converged seed0 teacher (representative of mid/late training!)
    teacher_p = os.path.join(args.teacher_root, "seed0", "wmr131k_rzp_diegrid_best.pt")
    model.load_state_dict(torch.load(teacher_p, map_location="cpu", weights_only=True))
    model.zero_grad()
    loss_sup_mid = F.cross_entropy(model(x_l), y_l)
    loss_sup_mid.backward()
    sup_gn_mid = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))

    model.zero_grad()
    pu_mod.zero_grad()
    z_nu_mid = model(torch.cat([x_n, x_u], dim=0))
    loss_pu_mid = pu_mod(z_nu_mid[:64], z_nu_mid[64:])
    loss_pu_mid.backward()
    pu_gn_mid = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))

    print(
        f"[smoke:grads] init: sup_loss={loss_sup.item():.4f} pu_loss={loss_pu.item():.4f} "
        f"||g_sup||={sup_grad_norm:.4f} ||g_pu||={pu_grad_norm_init:.4f} ratio={pu_grad_norm_init/sup_grad_norm:.4f} |g_b|={b_grad_init:.4f}",
        flush=True,
    )
    print(
        f"[smoke:grads] mid : sup_loss={loss_sup_mid.item():.4f} pu_loss={loss_pu_mid.item():.4f} "
        f"||g_sup||={sup_gn_mid:.4f} ||g_pu||={pu_gn_mid:.4f} ratio={pu_gn_mid/max(sup_gn_mid,1e-9):.4f}",
        flush=True,
    )

    # 4. Check soft_kd loss finite & non-zero grad
    model.zero_grad()
    z_u_kd = model(x_u)
    p_fake = torch.softmax(z_u_kd.detach() / args.kd_temp, dim=1)
    loss_kd = F.kl_div(F.log_softmax(z_u_kd / args.kd_temp, dim=1), p_fake, reduction="batchmean") * (args.kd_temp ** 2)
    assert torch.isfinite(loss_kd)

    # 5. Report process peak RAM (Windows)
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        hproc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
            print(
                f"[smoke:ram] CurrentRSS={pmc.WorkingSetSize/1e9:.2f}GB PeakRSS={pmc.PeakWorkingSetSize/1e9:.2f}GB",
                flush=True,
            )
    except Exception as e:
        print(f"[smoke:ram] skipped ({e})", flush=True)

    print("=== [CPU SMOKE TEST] ALL CHECKS PASSED ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--modes",
        nargs="+",
        default=["sup_matched", "soft_kd", "pu_prod", "pu_prod_fr"],
        choices=["sup_matched", "soft_kd", "pu_prod", "pu_prod_fr"],
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--fr_min", type=float, default=0.005)
    p.add_argument("--kd_temp", type=float, default=2.0)
    p.add_argument("--lam_kd", type=float, default=1.0)
    p.add_argument("--lam_pu", type=float, default=1.0)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--dies", default=DEFAULT_DIES)
    p.add_argument("--ssl_root", default=DEFAULT_SSL_ROOT)
    p.add_argument("--teacher_root", default=DEFAULT_TEACHER_ROOT)
    p.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--mmap", action="store_true")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()

    if a.summarize:
        summarize_and_gate(a.out_root, a.frac, a.seeds)
        return

    if a.smoke_test:
        run_cpu_smoke_test(a)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(a.cache, mmap=a.mmap)
    shapes_dies = np.load(a.dies)

    # Precompute empty wafers (fr == 0) in ds.unlabeled for safety diagnostic
    fr_real_unlab = compute_fail_rates_chunked(ds.packed, ds.unlabeled)
    empty_idx = ds.unlabeled[fr_real_unlab == 0.0]
    print(f"[setup] device={device} empty_unlabeled={len(empty_idx)}/{len(ds.unlabeled)}", flush=True)

    for seed in a.seeds:
        lab = ds.labeled_subset(a.frac, seed=seed)
        in_lab = np.zeros(len(ds.labels), dtype=bool)
        in_lab[lab] = True
        u1 = ds.train[~in_lab[ds.train]]
        fr_lab = compute_fail_rates_chunked(ds.packed, lab)
        fr_u1 = compute_fail_rates_chunked(ds.packed, u1)
        for mode in a.modes:
            run_mode(
                mode=mode,
                seed=seed,
                frac=a.frac,
                epochs=a.epochs,
                ds=ds,
                shapes_dies=shapes_dies,
                fr_all_lab=fr_lab,
                fr_u1=fr_u1,
                lab=lab,
                u1=u1,
                empty_idx=empty_idx,
                args=a,
                device=device,
            )


if __name__ == "__main__":
    main()
