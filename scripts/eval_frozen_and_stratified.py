"""Evaluate frozen SSL encoders (k-NN + cw_inv/unweighted Linear Probe) and die-count stratified FT models."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from wafer import models as wmodels
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.models import build_model, to_input
from wafer.selfsup import _encoder, embed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


def _compute_detail(y_np: np.ndarray, p_np: np.ndarray) -> dict:
    labels = list(range(NUM_CLASSES))
    pc = f1_score(y_np, p_np, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_np, p_np, labels=labels)
    return {
        "macro_f1": float(pc.mean()),
        "scratch_f1": float(pc[SCRATCH_IDX]),
        "loc_f1": float(pc[CLASSES.index("Loc")]),
        "donut_f1": float(pc[CLASSES.index("Donut")]),
        "edge_loc_f1": float(pc[CLASSES.index("Edge-Loc")]),
        "s_to_none": int(cm[SCRATCH_IDX][NONE_IDX]),
        "none_to_s": int(cm[NONE_IDX][SCRATCH_IDX]),
        "scratch_tp": int(cm[SCRATCH_IDX][SCRATCH_IDX]),
        "n_samples": int(len(y_np)),
        "per_class_f1": {CLASSES[i]: round(float(pc[i]), 4) for i in labels},
    }


@torch.no_grad()
def _knn_predict(fl: torch.Tensor, y_l: torch.Tensor, fq: torch.Tensor, k: int = 20, temp: float = 0.07) -> np.ndarray:
    out = []
    for i in range(0, len(fq), 2048):
        s, j = (fq[i:i + 2048] @ fl.T).topk(k, dim=1)
        votes = torch.zeros(len(s), NUM_CLASSES, device=fl.device).scatter_add_(1, y_l[j], (s / temp).exp())
        out.append(votes.argmax(1).cpu())
    return torch.cat(out).numpy()


def _linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, seed: int, weight_mode: str, epochs: int = 150):
    torch.manual_seed(seed)
    dev = fl.device
    head = torch.nn.Linear(fl.shape[1], NUM_CLASSES).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-4)
    if weight_mode == "cw_inv":
        cw = 1.0 / torch.bincount(y_l, minlength=NUM_CLASSES).float().clamp(min=1)
        cw = cw / cw.mean()
    else:
        cw = None

    best_val_macro = -1.0
    best_pv = None
    best_pt = None
    for ep in range(epochs):
        for b in torch.randperm(len(fl), device=dev).split(512):
            loss = F.cross_entropy(head(fl[b]), y_l[b], weight=cw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep >= 30 and (ep + 1) % 5 == 0:
            with torch.no_grad():
                pv = head(fv).argmax(1).cpu().numpy()
                vm = float(f1_score(y_v_np, pv, labels=list(range(NUM_CLASSES)), average="macro", zero_division=0))
                if vm > best_val_macro:
                    best_val_macro = vm
                    best_pv = pv
                    best_pt = head(ft).argmax(1).cpu().numpy()
    return _compute_detail(y_v_np, best_pv), _compute_detail(y_t_np, best_pt)


def _summarize_probe_runs(runs: list[tuple[dict, dict]]) -> dict:
    val_macros = [r[0]["macro_f1"] for r in runs]
    tst_macros = [r[1]["macro_f1"] for r in runs]
    val_s = [r[0]["scratch_f1"] for r in runs]
    tst_s = [r[1]["scratch_f1"] for r in runs]
    return {
        "val_macro_mean": float(np.mean(val_macros)),
        "val_macro_std": float(np.std(val_macros)),
        "test_macro_mean": float(np.mean(tst_macros)),
        "test_macro_std": float(np.std(tst_macros)),
        "val_scratch_mean": float(np.mean(val_s)),
        "test_scratch_mean": float(np.mean(tst_s)),
        "val_s_to_none_mean": float(np.mean([r[0]["s_to_none"] for r in runs])),
        "val_none_to_s_mean": float(np.mean([r[0]["none_to_s"] for r in runs])),
        "test_s_to_none_mean": float(np.mean([r[1]["s_to_none"] for r in runs])),
        "test_none_to_s_mean": float(np.mean([r[1]["none_to_s"] for r in runs])),
        "seed0_val": runs[0][0],
        "seed0_test": runs[0][1],
    }


def _detect_encoder_flags(sd: dict):
    keys = set(sd.keys())
    if "conv1.0.weight" in keys:
        stem = "deep3"
    elif "conv1.weight" in keys and sd["conv1.weight"].shape[-1] == 3:
        stem = True
    else:
        stem = False
    wmodels.SOFT_STEM = stem
    wmodels.POOL_MODE = None
    wmodels.USE_SA = False
    wmodels.INPUT_DILATE = 0
    wmodels.IMAGENET = False


@torch.no_grad()
def _predict_ft_model(model, ds, idx, device, bs: int = 1024) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(idx), bs):
        x = to_input(ds.fetch(idx[i:i + bs], device))
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
        preds.append(logits.argmax(1).cpu())
    return torch.cat(preds).numpy()


def _stratify_metrics(y_np: np.ndarray, p_np: np.ndarray, dies_split: np.ndarray | None) -> dict:
    res = {"all": _compute_detail(y_np, p_np)}
    if dies_split is not None:
        small = dies_split < 1200
        large = dies_split >= 1200
        res["small_lt1200"] = _compute_detail(y_np[small], p_np[small])
        res["large_ge1200"] = _compute_detail(y_np[large], p_np[large])
    return res


def main():
    p = argparse.ArgumentParser(description="Frozen SSL & Die-Stratified FT Evaluator")
    p.add_argument("--cache", required=True)
    p.add_argument("--dies", default=None, help="Path to wm811k_shapes_dies.npy")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoders", nargs="*", default=[], help="name=path pairs")
    p.add_argument("--ft_dirs", nargs="*", default=[], help="name=run_dir pairs")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = WM811K(args.cache, size=96, split_seed=0)
    lab = ds.labeled_subset(args.frac, seed=args.seed)
    y_l = torch.as_tensor(ds.labels[lab], device=device)
    y_v_np = ds.labels[ds.val]
    y_t_np = ds.labels[ds.test]

    dies_path = args.dies or os.path.join(args.cache, "wm811k_shapes_dies.npy")
    dies_all = np.load(dies_path)[:, 2] if os.path.exists(dies_path) else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None

    out = {"frozen": {}, "finetuned": {}}

    for spec in args.encoders:
        name, ckpt = spec.split("=", 1)
        if not os.path.exists(ckpt):
            print(f"[warn] missing encoder {ckpt}", flush=True)
            continue
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        _detect_encoder_flags(sd)
        enc, _ = _encoder("resnet18")
        enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
        enc = enc.to(device)
        fl, fv, ft = (embed(enc, ds, idx, device) for idx in (lab, ds.val, ds.test))
        knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
        knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
        lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
        lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
        out["frozen"][name] = {
            "ckpt": ckpt,
            "knn_val": knn_val,
            "knn_test": knn_tst,
            "linear_cw_inv": lin_cw,
            "linear_unweighted": lin_unw,
        }
        print(
            f"[Frozen {name}] kNN Val/Tst={knn_val['macro_f1']:.4f}/{knn_tst['macro_f1']:.4f} | "
            f"Lin(cw) Val/Tst={lin_cw['val_macro_mean']:.4f}/{lin_cw['test_macro_mean']:.4f} S={lin_cw['val_scratch_mean']:.4f} | "
            f"Lin(unw) Val={lin_unw['val_macro_mean']:.4f} S={lin_unw['val_scratch_mean']:.4f}",
            flush=True,
        )

    for spec in args.ft_dirs:
        name, rdir = spec.split("=", 1)
        ckpt = os.path.join(rdir, "best.pt")
        mjson = os.path.join(rdir, "metrics.json")
        if not os.path.exists(ckpt):
            print(f"[warn] missing FT ckpt {ckpt}", flush=True)
            continue
        wmodels.SOFT_STEM = False
        wmodels.POOL_MODE = None
        wmodels.USE_SA = False
        wmodels.INPUT_DILATE = 0
        wmodels.IMAGENET = False
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model = build_model("resnet18", NUM_CLASSES).to(device)
        model.load_state_dict(sd)
        pv = _predict_ft_model(model, ds, ds.val, device)
        pt = _predict_ft_model(model, ds, ds.test, device)
        entry = {
            "run_dir": rdir,
            "val_strat": _stratify_metrics(y_v_np, pv, dies_val),
            "test_strat": _stratify_metrics(y_t_np, pt, dies_test),
        }
        if os.path.exists(mjson):
            with open(mjson, encoding="utf-8") as fh:
                mj = json.load(fh)
            entry["best_epoch"] = mj.get("best_epoch")
        out["finetuned"][name] = entry
        va = entry["val_strat"]["all"]
        ta = entry["test_strat"]["all"]
        msg = f"[FT {name}] Val={va['macro_f1']:.4f}(S={va['scratch_f1']:.4f}, S->n={va['s_to_none']}, n->S={va['none_to_s']}) | Test={ta['macro_f1']:.4f}(S={ta['scratch_f1']:.4f}, S->n={ta['s_to_none']}, n->S={ta['none_to_s']})"
        if "small_lt1200" in entry["test_strat"]:
            sm = entry["test_strat"]["small_lt1200"]
            lg = entry["test_strat"]["large_ge1200"]
            msg += f" | Tst<1200={sm['macro_f1']:.4f}(S={sm['scratch_f1']:.4f}) Tst>=1200={lg['macro_f1']:.4f}(S={lg['scratch_f1']:.4f})"
        print(msg, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
