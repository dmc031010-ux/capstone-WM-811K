"""Track B S-Tier Runner: DRT-Net Standalone OOD (`sup`), DRT-Student DP-KD (`dp_kd_drt`), & DRT2-KD (`drt2_kd`).

Protocol: research_notes/2026-12-30_creative_methods/track_b_stier_protocol.md
Clean single-variable ladder matching `run_blindspot_ood_bench.py` & `run_dp_kd.py` 100%:
  - Same `make_unseen_product_split(seed=0)` (0% product overlap in Train/Val/Test & Unlabeled pool)
  - Same `diegrid_none_die_wmr131k_rzp_e50.pt` SSL init
  - Same 60,000 non-empty unlabeled pool (`fr > 0.02`), `T=2.0`, `lam_u=1.0`, `56 steps/ep`, `60ep`
  - Fast exact 2-bit packed Val ring cache (zero redundant per-epoch argsorts, bit-exact Val eval)
  - Full Reviewer #2 metrics: Val/Test 9-cls & 7-cls Macro, Scratch, Small/Large(present),
    Empty-Wafer OOD FAR (58,328), Near-Empty OOD FAR (0-0.5%, 0.5-2%), Val x_0 SilAUC,
    and `eval_mc in {1, 2, 4}` accuracy-latency frontier.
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

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import run_spwnet_v2_tournament as T
from scripts.run_blindspot_ood_bench import make_unseen_product_split
from scripts.run_dp_kd import compute_strat_clean, make_unlab_weights_pow
from sp_wnet import optimize_class_scales
from wafer import augment as A
from wafer.data import CLASSES, NUM_CLASSES, WM811K, pack2bit, unpack2bit
from wafer.drt_net import DRTWMRNet, make_drt_views, permute_diegrid_within_rings
from wafer.engine import BalancedSampler, set_seed
from wafer.models import to_input

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")

DEFAULT_CACHE = r"F:\umm_export\umm_models\wafer_cache"
DEFAULT_DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
DEFAULT_FR = r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy"
DEFAULT_OUT = r"F:\umm_export\capstone-WM-811K\results\drt_stier"
DEFAULT_DPKD_ROOT = r"F:\umm_export\capstone-WM-811K\results\dp_kd"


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


def load_drt_from_ssl(enc_ckpt: str, device: torch.device) -> DRTWMRNet:
    assert os.path.exists(enc_ckpt), f"Missing SSL ckpt: {enc_ckpt}"
    model = DRTWMRNet(mode="drt_net", num_classes=NUM_CLASSES)
    sd = torch.load(enc_ckpt, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("encoder", "model", "state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
    missing, unexpected = model.load_state_dict(bb_sd, strict=False)
    expected = {"w_base.weight", "b_def", "beta_margin", "dw_rad.weight"}
    print(f"[DRT Init] {os.path.basename(enc_ckpt)} | missing={missing} unexpected={unexpected}", flush=True)
    assert set(missing) == expected, f"Missing mismatch: {missing} vs {expected}"
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    return model.to(device)


@torch.no_grad()
def precompute_packed_rings(
    ds: WM811K,
    hw_all: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    n_mc: int = 2,
    n_rings: int = 10,
    bs: int = 512,
    seed: int = 2026,
) -> np.ndarray:
    """Precompute `n_mc` native die-grid ring permutations as 2-bit packed uint8 (n_mc, N, 96, 24).

    Uses only ~55 MB per MC view for 24K wafers while eliminating redundant per-epoch GPU argsorts!
    """
    n = len(indices)
    out = np.empty((n_mc, n, 96, 24), dtype=np.uint8)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    for i in range(0, n, bs):
        j = min(i + bs, n)
        b_idx = indices[i:j]
        x_raw = ds.fetch(b_idx, device)
        hw = hw_all[b_idx].to(device)
        for m in range(n_mc):
            xr = permute_diegrid_within_rings(x_raw, hw, n_rings=n_rings, gen=gen)
            out[m, i:j] = pack2bit(xr[:, 0].round().clamp(0, 2).to(torch.uint8).cpu().numpy())
    return out


@torch.no_grad()
def predict_drt_cached(
    model: DRTWMRNet,
    ds: WM811K,
    indices: np.ndarray,
    packed_rings: np.ndarray,
    device: torch.device,
    n_mc: int | None = None,
    bs: int = 512,
) -> np.ndarray:
    model.eval()
    m_use = packed_rings.shape[0] if n_mc is None else min(int(n_mc), packed_rings.shape[0])
    n = len(indices)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        j = min(i + bs, n)
        x_raw = ds.fetch(indices[i:j], device)
        x_in = to_input(x_raw)
        x0_in = to_input((x_raw > 0.5).to(x_raw.dtype))
        rings_in = [
            to_input(unpack2bit(torch.from_numpy(packed_rings[m, i:j]).to(device, non_blocking=True)))
            for m in range(m_use)
        ]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x_in, x0_in=x0_in, rings_in=rings_in)
        out[i:j] = F.softmax(lg.float(), dim=1).cpu().numpy()
    return out


@torch.no_grad()
def predict_drt_c4_ram(
    ckpt_path: str,
    packed_ram: np.ndarray,
    hw_ram: torch.Tensor,
    device: torch.device,
    n_mc: int = 2,
    n_rings: int = 10,
    bs: int = 256,
    eval_seed: int = 2026,
) -> np.ndarray:
    """Exact 4-view C4 TTA soft probabilities from a DRT-Net teacher on unlabeled wafers.

    Ring permutations are computed on UNROTATED native `(h, w)` die grid first, then `[x, x0, rings...]`
    are rotated jointly by `rot90(k=0,1,2,3)` matching `predict_1ch_d4_ram` / `predict_2ch_d4_ram`.
    """
    model = DRTWMRNet(mode="drt_net", num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    for i in range(0, n, bs):
        j = min(i + bs, n)
        x_raw = unpack2bit(torch.from_numpy(packed_ram[i:j]).to(device, non_blocking=True))
        hw = hw_ram[i:j].to(device)
        x0_raw = (x_raw > 0.5).to(x_raw.dtype)
        rings_raw = [permute_diegrid_within_rings(x_raw, hw, n_rings=n_rings, gen=gen) for _ in range(n_mc)]
        x_in = to_input(x_raw)
        x0_in = to_input(x0_raw)
        rings_in = [to_input(r) for r in rings_raw]

        acc = torch.zeros((j - i, NUM_CLASSES), device=device, dtype=torch.float32)
        for k in range(4):
            if k == 0:
                xv, x0v, rv = x_in, x0_in, rings_in
            else:
                xv = torch.rot90(x_in, k, dims=(-2, -1))
                x0v = torch.rot90(x0_in, k, dims=(-2, -1))
                rv = [torch.rot90(r, k, dims=(-2, -1)) for r in rings_in]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(model(xv, x0_in=x0v, rings_in=rv).float(), dim=1)
        out[i:j] = (acc / 4.0).cpu().numpy()
    return out


@torch.no_grad()
def eval_drt_ood_safety(
    model: DRTWMRNet,
    ds: WM811K,
    hw_all: torch.Tensor,
    fr_all: np.ndarray,
    device: torch.device,
    n_rings: int = 10,
    bs: int = 512,
) -> tuple[dict, dict, float]:
    """Evaluate:
      1. Empty-Wafer OOD FAR across ALL ~58,328 `fr == 0` unlabeled wafers
      2. Near-Empty OOD FAR (`0 < fr <= 0.5%` and `0.5% < fr <= 2%`, 2,000 each matching `run_dp_kd.py`)
      3. Val empty-silhouette AUC (`x_0` of Val wafers predicting defect vs none)
    """
    model.eval()
    use_amp = device.type == "cuda"
    gen = torch.Generator(device=device)
    gen.manual_seed(9999)

    def _run_probs(indices: np.ndarray, erase_fails: bool = False, n_mc: int = 2) -> np.ndarray:
        out = np.empty((len(indices), NUM_CLASSES), dtype=np.float32)
        for i in range(0, len(indices), bs):
            j = min(i + bs, len(indices))
            b_idx = indices[i:j]
            x_raw = ds.fetch(b_idx, device)
            if erase_fails:
                x_raw = (x_raw > 0.5).to(x_raw.dtype)
                xi = to_input(x_raw)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(xi, x0_in=xi, rings_in=[xi])
            else:
                hw = hw_all[b_idx].to(device)
                xi, x0i, ri = make_drt_views(x_raw, hw, n_ring_mc=n_mc, n_rings=n_rings, augment=False, gen=gen)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg = model(xi, x0_in=x0i, rings_in=ri)
            out[i:j] = F.softmax(lg.float(), dim=1).cpu().numpy()
        return out

    # 1. Exact Empty-Wafer OOD (all ~58,328 fr == 0 unlabeled wafers; permute on empty wafer == identity!)
    empty_idx = ds.unlabeled[fr_all[ds.unlabeled] == 0.0]
    p_emp = _run_probs(empty_idx, erase_fails=True, n_mc=1)
    pred_emp = p_emp.argmax(axis=1)
    n_al = int((pred_emp != NONE_IDX).sum())
    n_sc = int((pred_emp == SCRATCH_IDX).sum())
    far_empty = {
        "n_empty": int(len(empty_idx)),
        "n_alarm": n_al,
        "far_pct": round(100.0 * n_al / max(1, len(empty_idx)), 4),
        "n_scratch_alarm": n_sc,
    }

    # 2. Near-Empty OOD FAR (same rng=0 & bands as run_dp_kd.py)
    rng_f = np.random.default_rng(0)
    near_empty = {}
    for bname, lo, hi in [("fr_0_0.5pct", 0.0, 0.005), ("fr_0.5_2pct", 0.005, 0.02)]:
        pool = ds.unlabeled[(fr_all[ds.unlabeled] > lo) & (fr_all[ds.unlabeled] <= hi)]
        samp = rng_f.choice(pool, size=min(2000, len(pool)), replace=False)
        p_sub = _run_probs(samp, erase_fails=False, n_mc=2)
        near_empty[bname] = round(100.0 * float((p_sub.argmax(axis=1) != NONE_IDX).mean()), 3)

    # 3. Val Empty-Silhouette AUC
    p_val0 = _run_probs(ds.val, erase_fails=True, n_mc=1)
    y_val_def = (ds.labels[ds.val] != NONE_IDX).astype(np.int64)
    p_def0 = 1.0 - p_val0[:, NONE_IDX]
    sil_auc = 0.5 if float(np.std(p_def0)) < 1e-12 else float(roc_auc_score(y_val_def, p_def0))
    return far_empty, near_empty, round(sil_auc, 6)


@torch.no_grad()
def benchmark_drt_latency_ms(
    model: DRTWMRNet,
    ds: WM811K,
    hw_all: torch.Tensor,
    indices: np.ndarray,
    device: torch.device,
    n_mc: int,
    n_rings: int = 10,
    bs: int = 256,
    iters: int = 10,
) -> float:
    """Measure end-to-end DRT-Net inference latency (ms/wafer, including native die-grid ring perm)."""
    model.eval()
    sub = indices[:bs]
    x_raw = ds.fetch(sub, device)
    hw = hw_all[sub].to(device)
    use_amp = device.type == "cuda"
    for _ in range(3):
        xi, x0i, ri = make_drt_views(x_raw, hw, n_ring_mc=n_mc, n_rings=n_rings, augment=False)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = model(xi, x0_in=x0i, rings_in=ri)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        xi, x0i, ri = make_drt_views(x_raw, hw, n_ring_mc=n_mc, n_rings=n_rings, augment=False)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = model(xi, x0_in=x0i, rings_in=ri)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / (iters * len(sub)), 5)


def enrich_cm_pairs(strat: dict) -> dict:
    cm = np.asarray(strat["all"]["confusion"], dtype=np.int64)
    d2n = int(cm[:NONE_IDX, NONE_IDX].sum())
    n2d = int(cm[NONE_IDX, :NONE_IDX].sum())
    d2d = int(cm[:NONE_IDX, :NONE_IDX].sum() - np.trace(cm[:NONE_IDX, :NONE_IDX]))
    strat["all"]["defect_to_none"] = d2n
    strat["all"]["none_to_defect"] = n2d
    strat["all"]["none_defect_total_err"] = d2n + n2d
    strat["all"]["defect_to_defect_err"] = d2d
    strat["all"]["pair_el_er"] = int(cm[2, 3] + cm[3, 2])
    strat["all"]["pair_el_to_er"] = int(cm[2, 3])
    strat["all"]["pair_er_to_el"] = int(cm[3, 2])
    strat["all"]["pair_dn_loc"] = int(cm[1, 4] + cm[4, 1])
    strat["all"]["pair_el_loc"] = int(cm[2, 4] + cm[4, 2])
    strat["all"]["pair_loc_ct"] = int(cm[4, 0] + cm[0, 4])
    return strat


def run_smoke_test(a: argparse.Namespace):
    """CPU smoke test verifying split disjointness, SSL load, KD step on DRT-Net, EmptyFP==0, & PeakRSS."""
    print("=== [CPU SMOKE TEST] Track B S-Tier Runner ===", flush=True)
    device = torch.device("cpu")
    labels = np.load(os.path.join(a.cache, "wm811k_labels.npy"))
    shapes_dies = np.load(a.dies)
    fr_all = np.load(a.fail_ratio)

    # T1: Unseen-Product split & unlabeled product disjointness
    tr_idx, va_idx, te_idx = make_unseen_product_split(labels, shapes_dies, seed=0)
    prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
    heldout = set(prod_all[va_idx].tolist()) | set(prod_all[te_idx].tolist())
    unlab = np.nonzero(labels < 0)[0]
    unlab_cand = unlab[(fr_all[unlab] > 0.02) & (~np.isin(prod_all[unlab], list(heldout)))]
    assert len(set(prod_all[unlab_cand]) & heldout) == 0
    print(f"[T1 OK] Unseen-Product split: Tr={len(tr_idx):,} Va={len(va_idx):,} Te={len(te_idx):,} UnlabCand={len(unlab_cand):,} (0% product overlap)", flush=True)

    # T2: Verify DP-KD cached teacher arrays match exact unlab_idx length for both regimes
    for reg in ("random", "unseen_product"):
        tdir = os.path.join(a.dpkd_root, reg, "teacher_cache")
        for s in (0, 1, 2):
            for pref in ("p_raw", "p_bsv2"):
                fp = os.path.join(tdir, f"{pref}_s{s}_n60000.npy")
                assert os.path.exists(fp), f"Missing cached teacher: {fp}"
    print("[T2 OK] All 12 cached DP-KD teacher arrays (p_raw, p_bsv2 x 3 seeds x 2 regimes) present", flush=True)

    # T3: DRT-Net KD forward/backward step + exact scale invariance + empty wafer == c_base
    enc_ckpt = os.path.join(a.cache, "ver3", "runs", "wmr131k_rzp", "p0.05", "seed0", "diegrid_none_die_wmr131k_rzp_e50.pt")
    model = load_drt_from_ssl(enc_ckpt, device)
    model.train()
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 96), indexing="ij")
    disk = ((xx * xx + yy * yy) <= 0.90**2).float().view(1, 1, 96, 96)
    raw_l = disk.repeat(8, 1, 1, 1); raw_l[:4, 0, 35:55, 48] = 2.0
    raw_u = disk.repeat(8, 1, 1, 1); raw_u[:4, 0, 40:48, 40:48] = 2.0
    hw_all_t = torch.tensor([[32, 32]] * 8 + [[64, 64]] * 8, dtype=torch.long)
    x_in, x0_in, rings_in = make_drt_views(torch.cat([raw_l, raw_u], 0), hw_all_t, n_ring_mc=1, n_rings=10, augment=True)
    lg_all = model(x_in, x0_in=x0_in, rings_in=rings_in)
    y_l = torch.tensor([6] * 4 + [8] * 4, dtype=torch.long)
    p_u = F.softmax(torch.randn(8, NUM_CLASSES), dim=1)
    l_sup = F.cross_entropy(lg_all[:8], y_l)
    l_kd = F.kl_div(F.log_softmax(lg_all[8:].float() / 2.0, dim=1), p_u, reduction="batchmean") * 4.0
    loss = l_sup + l_kd
    assert torch.isfinite(loss)
    loss.backward()
    rad = abs((model.body.s1_c1.weight.grad * model.body.s1_c1.weight).sum().item()) / (
        model.body.s1_c1.weight.grad.norm().item() * model.body.s1_c1.weight.norm().item() + 1e-12
    )
    assert rad < 1e-3, f"BN scale invariance broken: {rad}"
    # Check empty wafer == c_base in eval mode
    model.eval()
    with torch.no_grad():
        xi = to_input(disk.repeat(4, 1, 1, 1))
        lg0 = model(xi, x0_in=xi, rings_in=[xi])
        err0 = (lg0 - model._c_base().unsqueeze(0)).abs().max().item()
        assert err0 < 1e-5 and (lg0.argmax(1) == NONE_IDX).all()
    print(f"[T3 OK] DRT-Net KD step finite (sup={l_sup.item():.3f}, kd={l_kd.item():.3f}), scale_grad={rad:.2e}, empty_err={err0:.2e}", flush=True)
    print(f"[T4 OK] PeakRSS={get_peak_rss_gb():.2f} GB", flush=True)
    print("=== [CPU SMOKE TEST] ALL CHECKS PASSED ===", flush=True)


def run_one(seed: int, a: argparse.Namespace, ds: WM811K, shapes_dies: np.ndarray, fr_all: np.ndarray, hw_all: torch.Tensor, device: torch.device):
    dies_all = shapes_dies[:, 2]
    tag = a.tag or f"{a.regime}_{a.mode}"
    out_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    if os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip] {mjson_path} exists", flush=True)
        return

    enc_ckpt = os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", f"p{a.frac:g}", f"seed{seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    if a.splits_dir:
        lab = np.load(os.path.join(a.splits_dir, f"{a.regime}_lab_s{seed}.npy"))
    else:
        lab = ds.labeled_subset(a.frac, seed=seed)

    # Precompute packed fixed-seed Val/Test rings ONCE per seed/regime (cached on ds object across seeds!)
    if not hasattr(ds, "_drt_val_rings"):
        t_r = time.time()
        ds._drt_val_rings = precompute_packed_rings(ds, hw_all, ds.val, device, n_mc=4, n_rings=a.n_rings, seed=2026)
        ds._drt_test_rings = precompute_packed_rings(ds, hw_all, ds.test, device, n_mc=4, n_rings=a.n_rings, seed=2026)
        print(f"[Packed Ring Cache] Val={ds._drt_val_rings.shape} Test={ds._drt_test_rings.shape} "
              f"({(ds._drt_val_rings.nbytes + ds._drt_test_rings.nbytes)/1e6:.1f} MB) in {time.time()-t_r:.1f}s", flush=True)

    # Prepare unlabeled pool & teacher targets for KD modes (`dp_kd_drt` or `drt2_kd`)
    is_kd = a.mode in ("dp_kd_drt", "drt2_kd")
    if is_kd:
        if a.splits_dir:
            unlab_idx = np.load(os.path.join(a.splits_dir, f"{a.regime}_unlab60k.npy"))
        else:
            if a.regime == "unseen_product":
                prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
                heldout = set(prod_all[ds.val].tolist()) | set(prod_all[ds.test].tolist())
                unlab_cand = ds.unlabeled[(fr_all[ds.unlabeled] > 0.02) & (~np.isin(prod_all[ds.unlabeled], list(heldout)))]
            else:
                unlab_cand = ds.unlabeled[fr_all[ds.unlabeled] > 0.02]
            rng_pool = np.random.default_rng(0)
            unlab_idx = np.sort(rng_pool.choice(unlab_cand, size=min(a.unlab_pool, len(unlab_cand)), replace=False))
        packed_unlab = np.array(ds.packed[unlab_idx], copy=True)
        # Safety assert: ensure zero corrupted/dummy rows in unlabeled pool
        n_dum = int(((packed_unlab[:, 0, 0] == 2) & (packed_unlab.sum(axis=(1, 2)) == 2)).sum())
        assert n_dum == 0, f"FATAL: {n_dum} dummy/unpacked rows in unlab_idx!"
        hw_unlab = hw_all[unlab_idx]

        dpkd_tcache = os.path.join(a.dpkd_root, a.regime, "teacher_cache")
        bs_p_file = os.path.join(dpkd_tcache, f"p_bsv2_s{seed}_n{len(unlab_idx)}.npy")
        assert os.path.exists(bs_p_file), f"Missing p_bsv2 cache: {bs_p_file}"
        p_bs = np.load(bs_p_file)

        if a.mode == "dp_kd_drt":
            raw_p_file = os.path.join(dpkd_tcache, f"p_raw_s{seed}_n{len(unlab_idx)}.npy")
            assert os.path.exists(raw_p_file), f"Missing p_raw cache: {raw_p_file}"
            p_t1 = np.load(raw_p_file)
            teacher_desc = f"0.5*p_raw + 0.5*p_bsv2 (exact DP-KD cache)"
        else:
            # Stage C: DRT2-KD — replace Raw_1ch teacher with same-seed DRT-Net `sup` teacher!
            drt_ckpt = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{seed}", f"{a.regime}_sup_best.pt")
            assert os.path.exists(drt_ckpt), f"Missing DRT-Net sup teacher ckpt: {drt_ckpt} (run --mode sup first!)"
            stier_tcache = os.path.join(a.out, a.regime, "teacher_cache")
            os.makedirs(stier_tcache, exist_ok=True)
            drt_p_file = os.path.join(stier_tcache, f"p_drt_s{seed}_n{len(unlab_idx)}.npy")
            if os.path.exists(drt_p_file) and not a.overwrite_teacher:
                p_t1 = np.load(drt_p_file)
            else:
                t_c = time.time()
                p_t1 = predict_drt_c4_ram(drt_ckpt, packed_unlab, hw_unlab, device, n_mc=2, n_rings=a.n_rings)
                np.save(drt_p_file, p_t1)
                print(f"[Teacher Cache] p_drt s{seed} ({len(unlab_idx):,}) in {time.time()-t_c:.1f}s | pred={np.bincount(p_t1.argmax(1), minlength=9).tolist()}", flush=True)
            teacher_desc = f"0.5*p_drt(C4-TTA) + 0.5*p_bsv2(C4-TTA) (DRT2-KD)"

        p_target = (1.0 - a.w_bs) * p_t1 + a.w_bs * p_bs
        u_weights = make_unlab_weights_pow(p_target, power=0.35)
        u_cdf = np.cumsum(u_weights)
        u_cdf[-1] = 1.0
        p_t_gpu = torch.from_numpy(p_target).to(device=device, dtype=torch.float32)
        if a.temp != 1.0:
            p_t_gpu = torch.pow(p_t_gpu.clamp_min(1e-8), 1.0 / a.temp)
            p_t_gpu = p_t_gpu / p_t_gpu.sum(dim=1, keepdim=True)
        u_rng = np.random.default_rng(seed + 777)
    else:
        teacher_desc = "none (supervised DRT-Net)"

    set_seed(seed)
    model = load_drt_from_ssl(enc_ckpt, device)
    n_params = sum(p.numel() for p in model.parameters())
    batch_size = 256
    steps = a.steps_per_ep if is_kd else math.ceil(len(lab) / batch_size)
    lab_sampler = BalancedSampler(ds.labels[lab], seed, power=0.35)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, total_steps=a.epochs * steps, warmup_steps=5 * steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"\n=== [{tag}] seed={seed} n_lab={len(lab):,} steps/ep={steps} ep={a.epochs} params={n_params:,} | {teacher_desc} ===", flush=True)
    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_sup = tot_kd = 0.0
        w_u = (a.lam_u * min(1.0, ep / 10.0)) if is_kd else 0.0
        for _ in range(steps):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()
            raw_l = ds.fetch(l_idx, device)
            hw_l = hw_all[l_idx].to(device)

            opt.zero_grad(set_to_none=True)
            if not is_kd:
                x_in, x0_in, rings_in = make_drt_views(raw_l, hw_l, n_ring_mc=1, n_rings=a.n_rings, augment=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg_l = model(x_in, x0_in=x0_in, rings_in=rings_in)
                    l_sup = criterion(lg_l, y_l)
                    loss = l_sup
                tot_sup += float(l_sup.item())
            else:
                u_pos = np.clip(np.searchsorted(u_cdf, u_rng.random(batch_size)), 0, len(unlab_idx) - 1)
                p_u = p_t_gpu[torch.from_numpy(u_pos).to(device)]
                raw_u = unpack2bit(torch.from_numpy(packed_unlab[u_pos]).to(device, non_blocking=True))
                hw_u = hw_unlab[u_pos].to(device)
                raw_all = torch.cat([raw_l, raw_u], dim=0)
                hw_cat = torch.cat([hw_l, hw_u], dim=0)
                x_in, x0_in, rings_in = make_drt_views(raw_all, hw_cat, n_ring_mc=1, n_rings=a.n_rings, augment=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    lg_all = model(x_in, x0_in=x0_in, rings_in=rings_in)
                    lg_l, lg_u = lg_all[:batch_size], lg_all[batch_size:]
                    l_sup = criterion(lg_l, y_l)
                    l_kd = F.kl_div(F.log_softmax(lg_u.float() / a.temp, dim=1), p_u, reduction="batchmean") * (a.temp ** 2)
                    loss = l_sup + w_u * l_kd
                tot_sup += float(l_sup.item())
                tot_kd += float(l_kd.item())

            scaler.scale(loss).backward()
            sb = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= sb:
                sched.step()

        # Fast exact packed Val evaluation (eval_mc=2 during epoch selection, eval_mc=1/2/4 at final)
        val_probs = predict_drt_cached(model, ds, ds.val, ds._drt_val_rings, device, n_mc=2)
        val_m = T.compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, a.epochs):
            cm = val_m["confusion"]
            d2n = sum(cm[c][NONE_IDX] for c in range(NONE_IDX))
            n2d = sum(cm[NONE_IDX][c] for c in range(NONE_IDX))
            rmax = max(v.max().item() for k, v in model.state_dict().items() if "running_var" in k)
            cb = model._c_base().detach()
            mrg = (cb[NONE_IDX] - cb[:NONE_IDX].max()).item()
            dw_n = model.dw_rad.weight.detach().norm().item()
            kd_s = f" kd={tot_kd/steps:.4f}" if is_kd else ""
            print(
                f"  ep={ep:2d}/{a.epochs} sup={tot_sup/steps:.4f}{kd_s} maxVar={rmax:.1f} mrg={mrg:.2f} |dW|={dw_n:.3f} "
                f"val={val_m['macro_f1']:.4f} best={best_val_f1:.4f} S={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]} (d->n={d2n} n->d={n2d})",
                flush=True,
            )

    # Final evaluation on best checkpoint: primary eval_mc=4 + frontier eval_mc in {1, 2, 4}
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    val_probs = predict_drt_cached(model, ds, ds.val, ds._drt_val_rings, device, n_mc=4)
    test_probs = predict_drt_cached(model, ds, ds.test, ds._drt_test_rings, device, n_mc=4)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])

    val_s = enrich_cm_pairs(compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val]))
    val_ts = enrich_cm_pairs(compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val], scales=scales))
    test_s = enrich_cm_pairs(compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test]))
    test_ts = enrich_cm_pairs(compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test], scales=scales))

    mc_frontier = {}
    for mc in (1, 2, 4):
        vp_mc = val_probs if mc == 4 else predict_drt_cached(model, ds, ds.val, ds._drt_val_rings, device, n_mc=mc)
        tp_mc = test_probs if mc == 4 else predict_drt_cached(model, ds, ds.test, ds._drt_test_rings, device, n_mc=mc)
        lat = benchmark_drt_latency_ms(model, ds, hw_all, ds.val, device, n_mc=mc, n_rings=a.n_rings)
        mc_frontier[f"mc{mc}"] = {
            "val_macro_f1": round(float(T.compute_metrics(ds.labels[ds.val], vp_mc)["macro_f1"]), 6),
            "test_macro_f1": round(float(T.compute_metrics(ds.labels[ds.test], tp_mc)["macro_f1"]), 6),
            "ms_per_wafer": lat,
        }

    far_empty, near_empty, sil_auc = eval_drt_ood_safety(model, ds, hw_all, fr_all, device, n_rings=a.n_rings)
    elapsed = round(time.time() - t0, 1)
    payload = dict(
        tag=tag, regime=a.regime, mode=a.mode, seed=seed, frac=a.frac,
        params=n_params, best_ep=best_ep, train_sec=elapsed, enc_ckpt=enc_ckpt,
        teacher_desc=teacher_desc, n_rings=a.n_rings, eval_mc=4,
        val=val_s, val_tuned=val_ts, test_argmax=test_s, test_tuned=test_ts,
        scales=scales.tolist(), empty_wafer_ood=far_empty,
        near_empty_ood_far_pct=near_empty, val_empty_silhouette_auc=sil_auc,
        mc_frontier=mc_frontier, final_dw_rad_norm=round(float(model.dw_rad.weight.detach().norm().item()), 4),
    )
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    va, ta, tt = val_s["all"], test_s["all"], test_ts["all"]
    print(
        f"-> [{tag} s{seed}] Val={va['macro_f1']:.4f} (7cls={va['macro_f1_7cls']:.4f}, S={va['per_class_f1']['Scratch']:.4f}, "
        f"Sm={val_s['small_lt1200']['macro_f1_present']:.4f}) | Test={ta['macro_f1']:.4f} (7cls={ta['macro_f1_7cls']:.4f}, "
        f"Tuned={tt['macro_f1']:.4f}, S={ta['per_class_f1']['Scratch']:.4f}, S->n={ta['confusion'][6][8]}, n->S={ta['confusion'][8][6]}) | "
        f"FAR: 0%={far_empty['far_pct']:.2f}%, 0-0.5%={near_empty['fr_0_0.5pct']:.2f}%, 0.5-2%={near_empty['fr_0.5_2pct']:.2f}% | "
        f"SilAUC={sil_auc:.4f} | mc1={mc_frontier['mc1']['test_macro_f1']:.4f}({mc_frontier['mc1']['ms_per_wafer']:.3f}ms) ({elapsed}s)",
        flush=True,
    )


def summarize(a: argparse.Namespace):
    print(f"\n=== Track B S-Tier Summary (regime={a.regime}, frac={a.frac}, seeds={a.seeds}) ===")
    print(f"{'Tag':26s} | {'N':1s} | {'Val Macro':15s} | {'Test Macro':15s} | {'Val7':6s} | {'Tst7':6s} | {'ValS':6s} | {'TstS':6s} | {'Sm(T)':6s} | {'FAR0%':6s} | {'FAR05%':6s} | {'SilAUC':6s}")
    print("-" * 132)
    for mode in ("sup", "dp_kd_drt", "drt2_kd"):
        recs = []
        for s in a.seeds:
            p = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{s}", f"{a.regime}_{mode}_metrics.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    recs.append(json.load(fh))
        if not recs:
            continue
        vm = np.array([r["val"]["all"]["macro_f1"] for r in recs])
        tm = np.array([r["test_argmax"]["all"]["macro_f1"] for r in recs])
        v7 = np.array([r["val"]["all"]["macro_f1_7cls"] for r in recs])
        t7 = np.array([r["test_argmax"]["all"]["macro_f1_7cls"] for r in recs])
        vs = np.array([r["val"]["all"]["per_class_f1"]["Scratch"] for r in recs])
        ts = np.array([r["test_argmax"]["all"]["per_class_f1"]["Scratch"] for r in recs])
        smt = np.array([r["test_argmax"]["small_lt1200"]["macro_f1_present"] for r in recs])
        f0 = np.array([r["empty_wafer_ood"]["far_pct"] for r in recs])
        f05 = np.array([r["near_empty_ood_far_pct"]["fr_0_0.5pct"] for r in recs])
        sau = np.array([r["val_empty_silhouette_auc"] for r in recs])
        print(
            f"{a.regime+'_'+mode:26s} | {len(recs):1d} | {vm.mean():.4f}+/-{vm.std():.4f} | {tm.mean():.4f}+/-{tm.std():.4f} | "
            f"{v7.mean():.4f} | {t7.mean():.4f} | {vs.mean():.4f} | {ts.mean():.4f} | {smt.mean():.4f} | "
            f"{f0.mean():5.2f}% | {f05.mean():5.2f}% | {sau.mean():.4f}"
        )


def main():
    p = argparse.ArgumentParser(description="Track B S-Tier Runner (DRT-Net OOD + DP-KD + DRT2-KD)")
    p.add_argument("--regime", choices=["unseen_product", "random"], default="unseen_product")
    p.add_argument("--mode", choices=["sup", "dp_kd_drt", "drt2_kd"], default="sup")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps_per_ep", type=int, default=56)
    p.add_argument("--unlab_pool", type=int, default=60000)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--w_bs", type=float, default=0.5)
    p.add_argument("--n_rings", type=int, default=10)
    p.add_argument("--tag", default=None)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--dies", default=DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=DEFAULT_FR)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--dpkd_root", default=DEFAULT_DPKD_ROOT)
    p.add_argument("--splits_dir", default=None, help="Optional dir with exact pre-saved split/unlab .npy indices (eliminates cross-OS numpy tie-break drift)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--overwrite_teacher", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()

    if a.summarize:
        summarize(a)
        return
    if a.smoke_test:
        run_smoke_test(a)
        return

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    shapes_dies = np.load(a.dies)
    fr_all = np.load(a.fail_ratio)
    hw_all = torch.from_numpy(shapes_dies[:, :2].copy()).long()
    ds = WM811K(a.cache, size=96, split_seed=0)
    if a.splits_dir:
        ds.train = np.load(os.path.join(a.splits_dir, f"{a.regime}_tr.npy"))
        ds.val = np.load(os.path.join(a.splits_dir, f"{a.regime}_va.npy"))
        ds.test = np.load(os.path.join(a.splits_dir, f"{a.regime}_te.npy"))
        print(f"[Loaded Exact Splits from {a.splits_dir}] {a.regime}: Train={len(ds.train):,}, Val={len(ds.val):,}, Test={len(ds.test):,}", flush=True)
    elif a.regime == "unseen_product":
        tr_idx, va_idx, te_idx = make_unseen_product_split(ds.labels, shapes_dies, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        print(f"[Unseen-Product Split] Train={len(tr_idx):,}, Val={len(va_idx):,}, Test={len(te_idx):,}", flush=True)

    for seed in a.seeds:
        run_one(seed, a, ds, shapes_dies, fr_all, hw_all, device)


if __name__ == "__main__":
    main()
