"""Track B Stage 1 Pre-Registered Ablation: `b0_ctrl` ⊂ `null_diff` (+0) ⊂ `drt_net` (+324).

Protocol: research_notes/2026-12-30_creative_methods/track_b_drt_net_protocol.md
- Same `wmr131k_rzp` encoder initialized from per-seed `diegrid_similar_die_wmr131k_rzp_e50.pt`.
- Exact strong recipe: 60ep, 28 steps/ep, batch_size=256, AdamW(lr=1.5e-3, wd=3e-4),
  5ep warmup + cosine, BalancedSampler(power=0.35), hflip + rotate, AMP fp16.
- Records:
  * Val/Test Macro F1, Scratch F1, Donut/Loc/Edge-Loc F1, d->n, n->d, d->d, 4 target pairs
  * Small (<1200) & Large (>=1200) present-class Macro F1
  * Empty-wafer FP rate across all 58,328 `fr == 0` unlabeled wafers
  * Empty-wafer product silhouette AUC (`x_0` of Val wafers predicting true defect vs none)
- Includes `--smoke_test` (CPU verification T1-T6) and `--summarize` (automated pre-registered gate).
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.drt_net import (
    DRTWMRNet,
    _cells_to_pixels,
    _extract_native_cells,
    make_drt_views,
    permute_diegrid_within_rings,
)
from wafer.models import to_input

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")

DEFAULT_CACHE = r"F:\umm_export\umm_models\wafer_cache"
DEFAULT_DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
DEFAULT_SSL_ROOT = r"F:\umm_export\umm_models\wafer_cache\ver3\runs\wmr131k_rzp\p0.05"
DEFAULT_OUT_ROOT = r"F:\umm_export\capstone-WM-811K\results\drt_stage1"
DEFAULT_CKPT_ROOT = r"F:\umm_export\umm_models\wafer_cache\drt_stage1"


def load_dataset(cache_dir: str, mmap: bool = False) -> WM811K:
    if not mmap:
        return WM811K(cache_dir, size=96, split_seed=0)
    ds = WM811K.__new__(WM811K)
    ds.size = 96
    ds.packed = np.load(os.path.join(cache_dir, "wm811k_96_packed.npy"), mmap_mode="r")
    ds.labels = np.load(os.path.join(cache_dir, "wm811k_labels.npy"))
    ds.unlabeled = np.nonzero(ds.labels < 0)[0]
    ds.train, ds.val, ds.test = ds._split(0)
    return ds


def compute_empty_unlab_idx(ds: WM811K, chunk: int = 8192) -> np.ndarray:
    idx = ds.unlabeled
    n = len(idx)
    is_empty = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        sub = ds.packed[idx[i:j]]
        n_fail = np.zeros(j - i, dtype=np.int64)
        for sh in (0, 2, 4, 6):
            n_fail += (((sub >> sh) & 3) == 2).sum(axis=(1, 2))
        is_empty[i:j] = (n_fail == 0)
    return idx[is_empty]


def load_diegrid_into_drt(mode: str, ssl_root: str, seed: int, device: torch.device) -> tuple[DRTWMRNet, str]:
    enc_path = os.path.join(ssl_root, f"seed{seed}", "diegrid_similar_die_wmr131k_rzp_e50.pt")
    if not os.path.exists(enc_path):
        raise FileNotFoundError(f"Missing diegrid encoder: {enc_path}")
    model = DRTWMRNet(mode=mode, num_classes=NUM_CLASSES)
    sd = torch.load(enc_path, map_location="cpu", weights_only=True)
    bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, unexpected = model.load_state_dict(bb_sd, strict=False)
    expected_missing = {
        "b0_ctrl": {"fc.weight", "fc.bias"},
        "null_diff": {"w_base.weight", "b_def", "beta_margin"},
        "drt_net": {"w_base.weight", "b_def", "beta_margin", "dw_rad.weight"},
    }[mode]
    print(f"[init:{mode}] {os.path.basename(enc_path)} (s{seed}) | missing={missing} unexpected={unexpected}", flush=True)
    assert set(missing) == expected_missing, f"Missing mismatch for {mode}: {missing} vs {expected_missing}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    return model.to(device), enc_path


@torch.no_grad()
def predict_probs_drt(
    model: DRTWMRNet,
    ds: WM811K,
    hw_all: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    eval_mc: int = 4,
    n_rings: int = 10,
    batch_size: int = 512,
    eval_seed: int = 2026,
) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    for i in range(0, len(indices), batch_size):
        b_idx = indices[i:i + batch_size]
        x_raw = ds.fetch(b_idx, device)
        if model.mode == "b0_ctrl":
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(to_input(x_raw))
        elif model.mode == "null_diff":
            x_in = to_input(x_raw)
            x0_in = to_input((x_raw > 0.5).to(x_raw.dtype))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_in, x0_in=x0_in)
        else:
            hw = hw_all[b_idx].to(device)
            x_in, x0_in, rings_in = make_drt_views(
                x_raw, hw, n_ring_mc=eval_mc, n_rings=n_rings, augment=False, gen=gen
            )
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_in, x0_in=x0_in, rings_in=rings_in)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def eval_empty_and_silhouette(
    model: DRTWMRNet,
    ds: WM811K,
    hw_all: torch.Tensor,
    empty_idx: np.ndarray,
    device: torch.device,
    n_rings: int = 10,
    batch_size: int = 512,
) -> dict:
    """Measure (1) EmptyFP on 58,328 fr==0 unlabeled wafers and (2) Val empty-silhouette AUC."""
    model.eval()
    use_amp = device.type == "cuda"
    gen = torch.Generator(device=device)
    gen.manual_seed(9999)

    def _run_empty_probs(indices: np.ndarray, erase_fails: bool) -> np.ndarray:
        out = []
        for i in range(0, len(indices), batch_size):
            b_idx = indices[i:i + batch_size]
            x_raw = ds.fetch(b_idx, device)
            if erase_fails:
                x_raw = (x_raw > 0.5).to(x_raw.dtype)
            if model.mode == "b0_ctrl":
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(to_input(x_raw))
            elif model.mode == "null_diff":
                xi = to_input(x_raw)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(xi, x0_in=xi)
            else:
                hw = hw_all[b_idx].to(device)
                xi, x0i, ri = make_drt_views(x_raw, hw, n_ring_mc=1, n_rings=n_rings, augment=False, gen=gen)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(xi, x0_in=x0i, rings_in=ri)
            out.append(torch.softmax(lg.float(), dim=1).cpu().numpy())
        return np.concatenate(out, axis=0)

    p_emp = _run_empty_probs(empty_idx, erase_fails=False)
    pred_emp = p_emp.argmax(axis=1)
    n_tot = int(len(empty_idx))
    n_fp = int((pred_emp != NONE_IDX).sum())
    n_sc = int((pred_emp == SCRATCH_IDX).sum())

    # Empty-wafer silhouette shortcut AUC on Val (erase all fails -> predict true defect vs none)
    p_val0 = _run_empty_probs(ds.val, erase_fails=True)
    y_val_def = (ds.labels[ds.val] != NONE_IDX).astype(np.int64)
    p_def0 = 1.0 - p_val0[:, NONE_IDX]
    sil_auc = 0.5 if float(np.std(p_def0)) < 1e-12 else float(roc_auc_score(y_val_def, p_def0))
    return {
        "n_empty": n_tot,
        "defect_fp_count": n_fp,
        "defect_fp_rate": round(n_fp / max(n_tot, 1), 6),
        "scratch_fp_count": n_sc,
        "val_empty_silhouette_auc": round(sil_auc, 6),
    }


def enrich_metrics(y_true: np.ndarray, probs: np.ndarray, dies_split: np.ndarray) -> dict:
    base = T._stratify(y_true, probs, dies_split)
    cm = np.asarray(base["all"]["confusion"], dtype=np.int64)
    d2n = int(cm[:NONE_IDX, NONE_IDX].sum())
    n2d = int(cm[NONE_IDX, :NONE_IDX].sum())
    d2d = int(cm[:NONE_IDX, :NONE_IDX].sum() - np.trace(cm[:NONE_IDX, :NONE_IDX]))
    base["all"]["defect_to_none"] = d2n
    base["all"]["none_to_defect"] = n2d
    base["all"]["none_defect_total_err"] = d2n + n2d
    base["all"]["defect_to_defect_err"] = d2d
    base["all"]["pair_el_er"] = int(cm[2, 3] + cm[3, 2])
    base["all"]["pair_dn_loc"] = int(cm[1, 4] + cm[4, 1])
    base["all"]["pair_el_loc"] = int(cm[2, 4] + cm[4, 2])
    base["all"]["pair_loc_ct"] = int(cm[4, 0] + cm[0, 4])

    y_pred = probs.argmax(axis=1)
    for tag, mask in (("small_lt1200", dies_split < 1200), ("large_ge1200", dies_split >= 1200)):
        yt, yp = y_true[mask], y_pred[mask]
        present = [c for c in range(NUM_CLASSES) if (yt == c).any()]
        base[tag]["macro_f1_present"] = round(float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)), 6)
        base[tag]["present_classes"] = len(present)
    return base


def get_peak_rss_gb() -> float:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
        k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 1e9
    except Exception:
        pass
    return -1.0


def run_one(
    mode: str,
    seed: int,
    frac: float,
    epochs: int,
    ds: WM811K,
    shapes_dies: np.ndarray,
    hw_all: torch.Tensor,
    empty_idx: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
):
    out_dir = os.path.join(args.out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(args.ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    tag = f"drt_{mode}"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not args.overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model, enc_path = load_diegrid_into_drt(mode, args.ssl_root, seed, device)
    n_params = sum(p.numel() for p in model.parameters())

    batch_size = 256
    lr = 1.5e-3
    wd = 3e-4
    warmup_epochs = 5
    sample_pow = 0.35
    steps = math.ceil(len(lab) / batch_size)  # 28

    sampler = T.BalancedSampler(ds.labels[lab], seed, power=sample_pow)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = T._make_scheduler(opt, total_steps=epochs * steps, warmup_steps=warmup_epochs * steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n=== [{tag}] seed={seed} params={n_params:,} steps/ep={steps} ep={epochs} n_rings={args.n_rings} ===", flush=True)
    dies_val = shapes_dies[ds.val, 2]
    dies_test = shapes_dies[ds.test, 2]
    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps):
            idx = lab[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            x_raw = ds.fetch(idx, device)

            opt.zero_grad(set_to_none=True)
            if mode == "b0_ctrl":
                with torch.no_grad():
                    x_in = to_input(A.hflip(A.rotate(x_raw)))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x_in)
                    loss = criterion(logits, y)
            elif mode == "null_diff":
                with torch.no_grad():
                    x_aug = A.hflip(A.rotate(x_raw))
                    x_in = to_input(x_aug)
                    x0_in = to_input((x_aug > 0.5).to(x_aug.dtype))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x_in, x0_in=x0_in)
                    loss = criterion(logits, y)
            else:
                hw = hw_all[idx].to(device)
                x_in, x0_in, rings_in = make_drt_views(x_raw, hw, n_ring_mc=1, n_rings=args.n_rings, augment=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(x_in, x0_in=x0_in, rings_in=rings_in)
                    loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            tot_loss += float(loss.item())

        # Use eval_mc=2 during epoch selection for speed, then eval_mc=args.eval_mc on best/last
        val_probs = predict_probs_drt(model, ds, hw_all, ds.val, device, eval_mc=2, n_rings=args.n_rings)
        val_m = T.compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, epochs):
            cm = val_m["confusion"]
            d2n = sum(cm[c][NONE_IDX] for c in range(NONE_IDX))
            n2d = sum(cm[NONE_IDX][c] for c in range(NONE_IDX))
            rmax = max(v.max().item() for k, v in model.state_dict().items() if "running_var" in k)
            extra = ""
            if mode != "b0_ctrl":
                cb = model._c_base().detach()
                extra += f" mrg={(cb[NONE_IDX] - cb[:NONE_IDX].max()).item():.2f}"
            if mode == "drt_net":
                extra += f" |dW|={model.dw_rad.weight.detach().norm().item():.3f}"
            print(
                f"  ep={ep:2d}/{epochs} loss={tot_loss/steps:.4f} maxVar={rmax:.1f}{extra} val={val_m['macro_f1']:.4f} "
                f"best={best_val_f1:.4f} S={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]} (d->n={d2n} n->d={n2d})",
                flush=True,
            )

    last_val = enrich_metrics(ds.labels[ds.val], predict_probs_drt(model, ds, hw_all, ds.val, device, eval_mc=args.eval_mc, n_rings=args.n_rings), dies_val)
    last_test = enrich_metrics(ds.labels[ds.test], predict_probs_drt(model, ds, hw_all, ds.test, device, eval_mc=args.eval_mc, n_rings=args.n_rings), dies_test)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    best_val = enrich_metrics(ds.labels[ds.val], predict_probs_drt(model, ds, hw_all, ds.val, device, eval_mc=args.eval_mc, n_rings=args.n_rings), dies_val)
    best_test = enrich_metrics(ds.labels[ds.test], predict_probs_drt(model, ds, hw_all, ds.test, device, eval_mc=args.eval_mc, n_rings=args.n_rings), dies_test)
    empty_diag = eval_empty_and_silhouette(model, ds, hw_all, empty_idx, device, n_rings=args.n_rings)
    elapsed = time.time() - t0

    out = {
        "mode": mode, "seed": seed, "frac": frac, "epochs": epochs, "n_lab": int(len(lab)),
        "params": int(n_params), "enc_ckpt": enc_path, "n_rings": int(args.n_rings), "eval_mc": int(args.eval_mc),
        "best_epoch": int(best_ep), "elapsed_sec": round(elapsed, 1),
        "val": best_val, "test_argmax": best_test,
        "last_val": last_val, "last_test": last_test,
        "empty_diag": empty_diag,
    }
    if mode == "drt_net":
        out["final_dw_rad_norm"] = round(float(model.dw_rad.weight.detach().norm().item()), 4)
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    va, ta = best_val["all"], best_test["all"]
    print(
        f"[DONE {tag} s{seed}] {elapsed:.1f}s (best_ep={best_ep}) | "
        f"Val={va['macro_f1']:.4f} S={va['per_class_f1']['Scratch']:.4f} "
        f"(d->n={va['defect_to_none']} n->d={va['none_to_defect']} d->d={va['defect_to_defect_err']}) | "
        f"Test={ta['macro_f1']:.4f} S={ta['per_class_f1']['Scratch']:.4f} | "
        f"EmptyFP={empty_diag['defect_fp_rate']*100:.2f}% SilAUC={empty_diag['val_empty_silhouette_auc']:.4f}",
        flush=True,
    )


def summarize_and_gate(out_root: str, frac: float, seeds: list[int]):
    modes = ["b0_ctrl", "null_diff", "drt_net"]
    table = {}
    for m in modes:
        recs = []
        for s in seeds:
            p = os.path.join(out_root, f"p{frac:g}", f"seed{s}", f"drt_{m}_metrics.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    recs.append(json.load(fh))
        if recs:
            table[m] = recs

    print(f"\n=== Track B DRT-Net Stage 1 Summary (frac={frac}, seeds={seeds}) ===")
    print(f"{'Mode':11s} | {'N':1s} | {'Val Macro':13s} | {'Test Macro':13s} | {'Val S':6s} | {'d<->n':6s} | {'d->d':5s} | {'Sm(p)':6s} | {'EmptyFP':7s} | {'SilAUC':6s}")
    print("-" * 102)
    stats = {}
    for m in modes:
        if m not in table:
            continue
        recs = table[m]
        vm = np.array([r["val"]["all"]["macro_f1"] for r in recs])
        tm = np.array([r["test_argmax"]["all"]["macro_f1"] for r in recs])
        vs = np.array([r["val"]["all"]["per_class_f1"]["Scratch"] for r in recs])
        vdn = np.array([r["val"]["all"]["none_defect_total_err"] for r in recs])
        vdd = np.array([r["val"]["all"]["defect_to_defect_err"] for r in recs])
        vsm = np.array([r["val"]["small_lt1200"]["macro_f1_present"] for r in recs])
        efp = np.array([r["empty_diag"]["defect_fp_rate"] * 100.0 for r in recs])
        sau = np.array([r["empty_diag"]["val_empty_silhouette_auc"] for r in recs])
        stats[m] = dict(vm=vm, tm=tm, vs=vs, vdn=vdn, vdd=vdd, vsm=vsm, efp=efp, sau=sau)
        print(
            f"{m:11s} | {len(recs):1d} | {vm.mean():.4f}+/-{vm.std():.4f} | {tm.mean():.4f}+/-{tm.std():.4f} | "
            f"{vs.mean():.4f} | {vdn.mean():6.1f} | {vdd.mean():5.1f} | {vsm.mean():.4f} | {efp.mean():6.2f}% | {sau.mean():.4f}"
        )

    if "b0_ctrl" in stats and len(stats["b0_ctrl"]["vm"]) == len(seeds):
        b0 = stats["b0_ctrl"]
        for cand in ("null_diff", "drt_net"):
            if cand not in stats or len(stats[cand]["vm"]) != len(seeds):
                continue
            c = stats[cand]
            d_vm = float(c["vm"].mean() - b0["vm"].mean())
            wins = int((c["vm"] > b0["vm"]).sum())
            ok_gain = (d_vm >= 0.0030 and wins == len(seeds)) or (d_vm >= 0.0040 and wins >= max(2, len(seeds) - 1))
            ok_err = (c["vdn"].mean() < b0["vdn"].mean()) or (c["vdd"].mean() < b0["vdd"].mean())
            ok_sc = float(c["vs"].mean() - b0["vs"].mean()) >= -0.0050
            ok_sm = float(c["vsm"].mean() - b0["vsm"].mean()) >= 0.0
            ok_emp = float(c["efp"].max()) == 0.0 and abs(float(c["sau"].mean()) - 0.5) < 1e-4
            verdict = "PASS -> PROMOTE TO +soft_kd & OOD" if all((ok_gain, ok_err, ok_sc, ok_sm, ok_emp)) else "FAIL -> DO NOT PROMOTE"
            print(f"\n[GATE:{cand}] dVal={d_vm:+.4f} wins={wins}/{len(seeds)} d(d<->n)={c['vdn'].mean()-b0['vdn'].mean():+.1f} "
                  f"d(d->d)={c['vdd'].mean()-b0['vdd'].mean():+.1f} dS={c['vs'].mean()-b0['vs'].mean():+.4f} "
                  f"EmptyFP={c['efp'].max():.2f}% SilAUC={c['sau'].mean():.4f} => {verdict}")


def run_smoke_test(args: argparse.Namespace):
    """CPU smoke test T1-T6: die-grid roundtrip, ring invariant, empty==0 in train&eval, BN purity, diegrid ckpt, grads, PeakRSS."""
    print("=== [CPU SMOKE TEST] Track B DRT-Net (T1-T6) ===", flush=True)
    device = torch.device("cpu")
    ds = load_dataset(args.cache, mmap=args.mmap)
    sd = np.load(args.dies)
    hw_all = torch.from_numpy(sd[:, :2].copy()).long()

    idx = ds.train[:32]
    x_raw = ds.fetch(idx, device)
    hw = hw_all[idx]

    # T1: Exact native die-grid roundtrip & ring-permutation invariants (for h,w <= 96)
    cells, inside = _extract_native_cells(x_raw, hw)
    recon = _cells_to_pixels(cells, hw)
    small_mask = (hw[:, 0] <= 96) & (hw[:, 1] <= 96)
    assert torch.equal(x_raw[small_mask], recon[small_mask]), "T1 failed: native die-grid roundtrip not bit-exact!"
    xr = permute_diegrid_within_rings(x_raw, hw, n_rings=args.n_rings)
    cells_r, _ = _extract_native_cells(xr, hw)
    assert torch.equal(cells > 0.5, cells_r > 0.5), "T1 failed: ring perm changed valid die mask!"
    assert torch.equal((cells == 2).sum((1, 2)), (cells_r == 2).sum((1, 2))), "T1 failed: ring perm changed fail die count!"
    x0_raw = (x_raw > 0.5).float()
    assert torch.equal(permute_diegrid_within_rings(x0_raw, hw, n_rings=args.n_rings), x0_raw), "T1 failed: empty wafer altered!"
    print("[T1 OK] Native (h,w) die-grid roundtrip bit-exact & ring perm preserves exact die blocks/counts", flush=True)

    # T2: Encoder checkpoint loading for all 3 modes & all 3 seeds
    for mode in ("b0_ctrl", "null_diff", "drt_net"):
        for s in (0, 1, 2):
            m, _ = load_diegrid_into_drt(mode, args.ssl_root, s, device)
            del m
    print("[T2 OK] diegrid_similar_die encoder loads cleanly across all 3 modes x 3 seeds", flush=True)

    # T3: Exact Empty-Wafer theorem & constant silhouette logit in BOTH train() and eval() modes!
    for mode in ("null_diff", "drt_net"):
        m, _ = load_diegrid_into_drt(mode, args.ssl_root, 0, device)
        # Put non-zero weights on dw_rad and random b_def to verify worst-case!
        with torch.no_grad():
            m.b_def.copy_(torch.linspace(-2.0, 2.0, 8))
            if mode == "drt_net":
                m.dw_rad.weight.normal_(0.0, 0.5)
        for is_train in (True, False):
            m.train(is_train)
            # Mix real wafers + empty wafers in same batch
            x_mix = x_raw.clone()
            x_mix[:8] = x0_raw[:8]
            x_in, x0_in, rings_in = make_drt_views(x_mix, hw, n_ring_mc=2, n_rings=args.n_rings, augment=is_train)
            lg = m(x_in, x0_in=x0_in, rings_in=rings_in)
            c_base = m._c_base()
            max_err = float((lg[:8] - c_base.unsqueeze(0)).abs().max().item())
            assert max_err < 1e-4, f"T3 failed ({mode}, train={is_train}): max_err={max_err}"
            assert (lg[:8].argmax(dim=1) == NONE_IDX).all(), f"T3 failed: empty wafer not predicted none!"
    print("[T3 OK] Empty wafer == c_base (<1e-4) & argmax==none in BOTH train() and eval()", flush=True)

    # T4: Matched-Stats BN purity (running_mean/var after drt_net forward matches x-only WMRBody exactly!)
    m_b0, _ = load_diegrid_into_drt("b0_ctrl", args.ssl_root, 0, device)
    m_drt, _ = load_diegrid_into_drt("drt_net", args.ssl_root, 0, device)
    m_b0.train(); m_drt.train()
    x_in, x0_in, rings_in = make_drt_views(x_raw, hw, n_ring_mc=1, n_rings=args.n_rings, augment=False)
    _ = m_b0(x_in)
    _ = m_drt(x_in, x0_in=x0_in, rings_in=rings_in)
    bn_diff = max(
        float((b1.running_mean - b2.running_mean).abs().max().item())
        for (_, b1), (_, b2) in zip(m_b0.body.named_modules(), m_drt.body.named_modules())
        if isinstance(b1, nn.BatchNorm2d)
    )
    assert bn_diff < 1e-6, f"T4 failed: BN running stats polluted! max_diff={bn_diff}"
    print(f"[T4 OK] Matched-Stats BN purity verified (max running_mean diff={bn_diff:.2e})", flush=True)

    # T5: End-to-end 2-step finite loss & non-zero gradients on body, w_base, dw_rad, b_def, beta_margin
    m_drt, _ = load_diegrid_into_drt("drt_net", args.ssl_root, 0, device)
    m_drt.train()
    opt = torch.optim.AdamW(m_drt.parameters(), lr=1.5e-3)
    y = torch.from_numpy(ds.labels[idx]).long()
    for step in range(2):
        opt.zero_grad()
        x_in, x0_in, rings_in = make_drt_views(x_raw, hw, n_ring_mc=1, n_rings=args.n_rings, augment=True)
        lg = m_drt(x_in, x0_in=x0_in, rings_in=rings_in)
        assert lg.shape == (32, NUM_CLASSES)
        loss = F.cross_entropy(lg, y)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            g_body = float(m_drt.body.s1_c1.weight.grad.norm().item())
            g_wb = float(m_drt.w_base.weight.grad.norm().item())
            g_dwr = float(m_drt.dw_rad.weight.grad.norm().item())
            g_bdef = float(m_drt.b_def.grad.norm().item())
            g_bm = abs(float(m_drt.beta_margin.grad.item()))
            assert min(g_body, g_wb, g_dwr, g_bdef, g_bm) > 0.0, f"Zero grad: {g_body},{g_wb},{g_dwr},{g_bdef},{g_bm}"
            print(f"[T5 OK] 2-step grads finite & non-zero: body={g_body:.3f} w_base={g_wb:.3f} dw_rad={g_dwr:.3f} b_def={g_bdef:.3f} beta_m={g_bm:.4f}", flush=True)
        opt.step()

    # T6: Peak RSS RAM
    print(f"[T6 OK] PeakRSS={get_peak_rss_gb():.2f}GB (mmap={args.mmap})", flush=True)
    print("=== [CPU SMOKE TEST] ALL 6 CHECKS PASSED ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["b0_ctrl", "null_diff", "drt_net"],
                   choices=["b0_ctrl", "null_diff", "drt_net"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--n_rings", type=int, default=10)
    p.add_argument("--eval_mc", type=int, default=4)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--dies", default=DEFAULT_DIES)
    p.add_argument("--ssl_root", default=DEFAULT_SSL_ROOT)
    p.add_argument("--out_root", default=DEFAULT_OUT_ROOT)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--mmap", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()

    if a.summarize:
        summarize_and_gate(a.out_root, a.frac, a.seeds)
        return
    if a.smoke_test:
        run_smoke_test(a)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(a.cache, mmap=a.mmap)
    shapes_dies = np.load(a.dies)
    hw_all = torch.from_numpy(shapes_dies[:, :2].copy()).long()
    empty_idx = compute_empty_unlab_idx(ds)
    print(f"[setup] device={device} empty_unlab={len(empty_idx)}/{len(ds.unlabeled)}", flush=True)

    for seed in a.seeds:
        for mode in a.modes:
            run_one(mode, seed, a.frac, a.epochs, ds, shapes_dies, hw_all, empty_idx, a, device)


if __name__ == "__main__":
    main()
