"""Track B 60-Second Pre-Training Gate Probe: NARP-v2 vs DRT (Discrete Ring-Null Telescoping).

Strictly follows /wafer-map-knowledge & Claude Opus 5.6 Section 6 Gate:
- NEVER touches Val or Test! Uses ONLY the exact 32,482 non-exposed train pool
  (ds.train minus 5% labeled of seeds 0, 1, 2; all 17,482 defects + 15,000 none),
  twin-grouped 2-fold CV, evaluated across all 3 seeds of wmr131k_rzp_diegrid_best.pt.
- Evaluates BOTH:
  (1) 71% error axis: none vs ANY defect (AnyAUPRC, AnyFP@95%R, HardAUC on p_def in [0.1, 0.9])
  (2) Minority Scratch: none vs Scratch (ScAUPRC, ScFP@matched_recall)
  (3) 30% defect-vs-defect + full 9-class axis: 9-class Macro F1, total errors,
      and target pairs (Edge-Loc<->Edge-Ring, Donut->Loc, Edge-Loc<->Loc, Loc<->Center).
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
DEFAULT_CACHE = r"F:\umm_export\umm_models\wafer_cache"
DEFAULT_CKPT_ROOT = r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid"
DEFAULT_OUT = r"F:\umm_export\capstone-WM-811K\research_notes\2026-12-30_creative_methods\probe_trackb_narp_drt_results.json"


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


def build_ring_ids(H: int = 96, n_rings: int = 16, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    y = torch.linspace(-1.0, 1.0, H, device=device)
    x = torch.linspace(-1.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy)
    ring = torch.clamp((r * n_rings).long(), 0, n_rings - 1)
    return ring.reshape(1, H * H)


def permute_within_rings_exact(x_raw: torch.Tensor, ring_flat: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Exact discrete permutation of valid dies {1, 2} strictly within each concentric ring.

    Preserves: exact valid mask, exact per-ring fail count, exact discrete values {0, 1, 2}.
    Empty wafer (fr==0) maps identically to itself.
    """
    B, _, H, W = x_raw.shape
    xf = x_raw.view(B, H * W)
    valid = xf > 0.5
    base = ring_flat.expand(B, -1).float() * 4.0 + (~valid).float() * 1000.0
    # Deterministic slot order per (ring, valid)
    idx_ramp = torch.arange(H * W, device=x_raw.device, dtype=torch.float32).view(1, -1) / float(H * W + 1)
    pos_order = torch.argsort(base + idx_ramp, dim=1)
    # Random permutation inside each (ring, valid)
    rnd = torch.rand((B, H * W), device=x_raw.device, generator=gen)
    val_order = torch.argsort(base + rnd, dim=1)
    vals_shuffled = torch.gather(xf, 1, val_order)
    out = torch.empty_like(xf)
    out.scatter_(1, pos_order, vals_shuffled)
    return out.view(B, 1, H, W)


class PRPoolV2Extractor:
    """Zero-parameter deterministic PR-Pool v2 moment extractor on 12x12 feature maps."""

    def __init__(self, H: int = 12, device: torch.device = torch.device("cpu")):
        y = torch.linspace(-1.0, 1.0, H, device=device)
        x = torch.linspace(-1.0, 1.0, H, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        r = torch.sqrt(xx * xx + yy * yy).clamp(max=1.2)
        th = torch.atan2(yy, xx)
        self.yy = yy.reshape(1, 1, H * H)
        self.xx = xx.reshape(1, 1, H * H)
        self.r = r.reshape(1, 1, H * H)
        self.c1 = torch.cos(th).reshape(1, 1, H * H)
        self.s1 = torch.sin(th).reshape(1, 1, H * H)
        self.c2 = torch.cos(2.0 * th).reshape(1, 1, H * H)
        self.s2 = torch.sin(2.0 * th).reshape(1, 1, H * H)

    def extract_moments(self, feat: torch.Tensor, v12: torch.Tensor) -> torch.Tensor:
        """feat: (B, C, 12, 12), v12: (B, 1, 12, 12) -> (B, 7*C) O(2)-invariant moments."""
        B, C, H, W = feat.shape
        vm = (v12 > 0.5).float().view(B, 1, H * W)
        n_v = vm.sum(dim=2).clamp_min(1.0)  # (B, 1)
        a = feat.float().abs().view(B, C, H * W) * vm
        E = a.sum(dim=2)  # (B, C)
        eps = 1e-6
        q = a / (E.unsqueeze(2) + eps)  # (B, C, N)
        g = E / (E + 1.0)  # smooth zero-anchored gate

        e_feat = torch.log1p(E / n_v)
        mu_r = (q * self.r).sum(dim=2)
        r_bar = g * mu_r
        var_r = (q * (self.r - mu_r.unsqueeze(2)) ** 2).sum(dim=2)
        sig_r = g * (torch.sqrt(var_r + eps) - math.sqrt(eps))

        mc1 = (q * self.c1).sum(dim=2)
        ms1 = (q * self.s1).sum(dim=2)
        R1 = g * (torch.sqrt(mc1 * mc1 + ms1 * ms1 + eps) - math.sqrt(eps))

        mc2 = (q * self.c2).sum(dim=2)
        ms2 = (q * self.s2).sum(dim=2)
        R2 = g * (torch.sqrt(mc2 * mc2 + ms2 * ms2 + eps) - math.sqrt(eps))

        my = (q * self.yy).sum(dim=2)
        mx = (q * self.xx).sum(dim=2)
        dy = self.yy - my.unsqueeze(2)
        dx = self.xx - mx.unsqueeze(2)
        syy = (q * dy * dy).sum(dim=2)
        sxx = (q * dx * dx).sum(dim=2)
        syx = (q * dy * dx).sum(dim=2)
        tr = syy + sxx
        disc = torch.sqrt((syy - sxx) ** 2 + 4.0 * syx * syx + eps)
        alpha = g * (disc / (tr + eps))

        mnorm = torch.sqrt(my * my + mx * mx + eps)
        vy = my / mnorm
        vx = mx / mnorm
        rad_tan = g * (((vy * vy - vx * vx) * (syy - sxx) + 4.0 * vy * vx * syx) / (tr + eps))

        return torch.cat([e_feat, r_bar, sig_r, R1, R2, alpha, rad_tan], dim=1)


def auroc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y = y_true[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * y).sum() / n_pos)


def fp_at_recall(y_true: np.ndarray, scores: np.ndarray, target_recall: float) -> int:
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0
    need_tp = max(1, int(math.ceil(target_recall * n_pos)))
    tp = np.cumsum(y)
    idx = min(int(np.searchsorted(tp, need_tp)), len(y) - 1)
    return int((1 - y[:idx + 1]).sum())


def fit_binary_2fold(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, device: torch.device, l2: float = 1e-2) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for f in (0, 1):
        tr = fold_ids != f
        va = fold_ids == f
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(device)
        ytr = torch.from_numpy(y[tr].astype(np.float32)).to(device)
        Xva = torch.from_numpy(((X[va] - mu) / sd).astype(np.float32)).to(device)

        w = torch.zeros(Xtr.shape[1], device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + l2 * (w * w).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            oof[va] = (Xva @ w + b).cpu().numpy()
    return oof


def fit_multiclass_2fold(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray, device: torch.device, l2: float = 1e-2) -> np.ndarray:
    oof_logits = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
    for f in (0, 1):
        tr = fold_ids != f
        va = fold_ids == f
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(device)
        ytr = torch.from_numpy(y[tr].astype(np.int64)).to(device)
        Xva = torch.from_numpy(((X[va] - mu) / sd).astype(np.float32)).to(device)

        W = torch.zeros((Xtr.shape[1], NUM_CLASSES), device=device, requires_grad=True)
        b = torch.zeros(NUM_CLASSES, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(Xtr @ W + b, ytr) + l2 * (W * W).mean()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            oof_logits[va] = (Xva @ W + b).cpu().numpy()
    return oof_logits


def multiclass_diag(y_true: np.ndarray, logits: np.ndarray) -> dict:
    y_pred = logits.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    f1s = f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    d2n = int(cm[:8, 8].sum())
    n2d = int(cm[8, :8].sum())
    d2d = int(cm[:8, :8].sum() - np.trace(cm[:8, :8]))
    # Target pairs from s1_soft_kd X-Ray
    el_er = int(cm[2, 3] + cm[3, 2])
    dn_loc = int(cm[1, 4] + cm[4, 1])
    el_loc = int(cm[2, 4] + cm[4, 2])
    loc_ct = int(cm[4, 0] + cm[0, 4])
    return {
        "macro_f1": float(np.mean(f1s)),
        "scratch_f1": float(f1s[SCRATCH_IDX]),
        "donut_f1": float(f1s[1]),
        "loc_f1": float(f1s[4]),
        "edgeloc_f1": float(f1s[2]),
        "d_to_n": d2n,
        "n_to_d": n2d,
        "d_n_tot": d2n + n2d,
        "d_to_d": d2d,
        "pair_el_er": el_er,
        "pair_dn_loc": dn_loc,
        "pair_el_loc": el_loc,
        "pair_loc_ct": loc_ct,
        "target_4pairs": el_er + dn_loc + el_loc + loc_ct,
    }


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=DEFAULT_CACHE)
    p.add_argument("--ckpt_root", default=DEFAULT_CKPT_ROOT)
    p.add_argument("--out_json", default=DEFAULT_OUT)
    p.add_argument("--n_none", type=int, default=15000)
    p.add_argument("--pool_frac", type=float, default=1.0, help="Stratified fraction of 32,482 pool for fast CPU mode")
    p.add_argument("--n_ring_mc", type=int, default=4, help="Number of discrete ring-permuted twins per wafer")
    p.add_argument("--n_rings", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mmap", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device)
    t0 = time.time()
    ds = load_dataset(args.cache, mmap=args.mmap)
    ring_flat = build_ring_ids(96, args.n_rings, device)
    pr_ext = PRPoolV2Extractor(12, device)

    if args.smoke:
        x = ds.fetch(ds.train[:32], device)
        x0 = (x > 0.5).float()
        xr = permute_within_rings_exact(x, ring_flat)
        assert torch.equal(x > 0.5, xr > 0.5), "Ring perm broke valid mask!"
        assert torch.equal((x == 2).sum((1, 2, 3)), (xr == 2).sum((1, 2, 3))), "Ring perm changed fail count!"
        assert torch.equal(permute_within_rings_exact(x0, ring_flat), x0), "Empty wafer not invariant!"
        m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device).eval()
        with torch.no_grad():
            _, f12, v12 = m.encode_with_spatial(wm.to_input(x))
            _, f12_0, _ = m.encode_with_spatial(wm.to_input(x0))
            mom = pr_ext.extract_moments(f12 - f12_0, v12)
            mom0 = pr_ext.extract_moments(f12_0 - f12_0, v12)
        assert mom.shape == (32, 7 * 56) and torch.isfinite(mom).all()
        assert float(mom0.abs().max()) == 0.0, "PR-Pool non-zero on empty wafer!"
        print(f"[smoke OK] device={device} PeakRSS={get_peak_rss_gb():.2f}GB in {time.time()-t0:.1f}s", flush=True)
        return

    # Exact 32,482 non-exposed train pool (same as probe_novel_10_gpu.py & Track A autopsy; Val/Test untouched!)
    excl = set()
    for s in (0, 1, 2):
        excl.update(ds.labeled_subset(0.05, seed=s).tolist())
    pool = np.array([i for i in ds.train if i not in excl], dtype=np.int64)
    y_pool = ds.labels[pool]
    defect_idx = pool[y_pool != NONE_IDX]
    none_all = pool[y_pool == NONE_IDX]
    rng = np.random.default_rng(2026)
    none_sub = rng.choice(none_all, size=min(args.n_none, len(none_all)), replace=False)
    eval_idx = np.concatenate([defect_idx, none_sub])
    if args.pool_frac < 1.0:
        sub_parts = []
        ey_tmp = ds.labels[eval_idx]
        for c in range(NUM_CLASSES):
            ci = eval_idx[ey_tmp == c]
            k = max(min(len(ci), 50), int(round(len(ci) * args.pool_frac)))
            sub_parts.append(rng.choice(ci, size=min(k, len(ci)), replace=False))
        eval_idx = np.concatenate(sub_parts)
    eval_idx = np.sort(eval_idx)  # sequential mmap disk reads!
    eval_y = ds.labels[eval_idx]
    fold_ids = np.array([hashlib.md5(ds.packed[i].tobytes()).digest()[0] & 1 for i in eval_idx], dtype=np.int64)
    print(f"[probe] device={device} pool={len(eval_idx)} (defects={len(defect_idx)}, Scratch={(eval_y==SCRATCH_IDX).sum()}, none={len(none_sub)}) mc={args.n_ring_mc}", flush=True)

    y_any = (eval_y != NONE_IDX).astype(np.int64)
    sc_mask = (eval_y == NONE_IDX) | (eval_y == SCRATCH_IDX)
    y_sc = (eval_y[sc_mask] == SCRATCH_IDX).astype(np.int64)
    fold_sc = fold_ids[sc_mask]

    GROUPS = [
        "BASE_CNN_9d",
        "BASE_CNN_FEAT_36d",
        "A1_NullDiff_logits_9d",
        "A1_NullDiff_feat_36d",
        "A2_PRPool_raw_f12",
        "A2_PRPool_null_df12",
        "B1_DRT_logits_18d",
        "B2_DRT_feat_72d",
        "C_DRT_plus_NARP",
    ]

    per_seed = {}
    use_amp = device.type == "cuda"
    for s in (0, 1, 2):
        ts = time.time()
        ckpt_p = os.path.join(args.ckpt_root, f"seed{s}", "wmr131k_rzp_diegrid_best.pt")
        model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
        sd = torch.load(ckpt_p, map_location=device, weights_only=True)
        miss, unexp = model.load_state_dict(sd, strict=False)
        assert len(miss) == 0 and len(unexp) == 0
        model.eval()

        gen = torch.Generator(device=device)
        gen.manual_seed(1000 + s)

        z_x_l, f_x_l, z_0_l, f_0_l, z_r_l, f_r_l = [], [], [], [], [], []
        pr_raw_l, pr_diff_l = [], []

        with torch.no_grad():
            for i in range(0, len(eval_idx), args.batch_size):
                x_raw = ds.fetch(eval_idx[i:i + args.batch_size], device)
                x0_raw = (x_raw > 0.5).float()

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    fx, f12x, v12 = model.encode_with_spatial(wm.to_input(x_raw))
                    zx = model.fc(fx)
                    f0, f120, _ = model.encode_with_spatial(wm.to_input(x0_raw))
                    z0 = model.fc(f0)

                    fr_acc = torch.zeros_like(fx, dtype=torch.float32)
                    zr_acc = torch.zeros_like(zx, dtype=torch.float32)
                    for _ in range(args.n_ring_mc):
                        xr_raw = permute_within_rings_exact(x_raw, ring_flat, gen)
                        fr_m, _, _ = model.encode_with_spatial(wm.to_input(xr_raw))
                        zr_m = model.fc(fr_m)
                        fr_acc += fr_m.float()
                        zr_acc += zr_m.float()
                    fr_bar = fr_acc / float(args.n_ring_mc)
                    zr_bar = zr_acc / float(args.n_ring_mc)

                # PR-Pool v2 on raw f12 vs null-subtracted df12
                pr_raw = pr_ext.extract_moments(f12x, v12)
                pr_diff = pr_ext.extract_moments(f12x.float() - f120.float(), v12)

                z_x_l.append(zx.float().cpu().numpy())
                f_x_l.append(fx.float().cpu().numpy())
                z_0_l.append(z0.float().cpu().numpy())
                f_0_l.append(f0.float().cpu().numpy())
                z_r_l.append(zr_bar.cpu().numpy())
                f_r_l.append(fr_bar.cpu().numpy())
                pr_raw_l.append(pr_raw.cpu().numpy())
                pr_diff_l.append(pr_diff.cpu().numpy())

        zx = np.concatenate(z_x_l).astype(np.float64)
        fx = np.concatenate(f_x_l).astype(np.float64)
        z0 = np.concatenate(z_0_l).astype(np.float64)
        f0 = np.concatenate(f_0_l).astype(np.float64)
        zr = np.concatenate(z_r_l).astype(np.float64)
        fr = np.concatenate(f_r_l).astype(np.float64)
        pr_raw = np.nan_to_num(np.concatenate(pr_raw_l).astype(np.float64), 0.0, 0.0, 0.0)
        pr_diff = np.nan_to_num(np.concatenate(pr_diff_l).astype(np.float64), 0.0, 0.0, 0.0)

        # Hard boundary mask (CNN defect prob in [0.1, 0.9])
        pr_cnn = np.exp(zx - zx.max(axis=1, keepdims=True))
        pr_cnn /= pr_cnn.sum(axis=1, keepdims=True)
        p_def = 1.0 - pr_cnn[:, NONE_IDX]
        hard_mask = (p_def >= 0.10) & (p_def <= 0.90)
        cnn_pred_sc = (zx.argmax(axis=1)[sc_mask] == SCRATCH_IDX)
        base_sc_rec = float((cnn_pred_sc & (y_sc == 1)).sum() / max(1, y_sc.sum()))

        # Build feature matrices (all evaluated by adding to BASE zx, or standalone for HardAUC)
        dz_null = zx - z0
        df_null = fx - f0
        drt_z = np.concatenate([zx - zr, zr - z0], axis=1)  # 18d
        drt_f = np.concatenate([fx - fr, fr - f0], axis=1)  # 72d

        feat_map = {
            "BASE_CNN_9d": (zx, None),
            "BASE_CNN_FEAT_36d": (np.concatenate([zx, fx], axis=1), fx),
            "A1_NullDiff_logits_9d": (np.concatenate([zx, dz_null], axis=1), dz_null),
            "A1_NullDiff_feat_36d": (np.concatenate([zx, df_null], axis=1), df_null),
            "A2_PRPool_raw_f12": (np.concatenate([zx, pr_raw], axis=1), pr_raw),
            "A2_PRPool_null_df12": (np.concatenate([zx, pr_diff], axis=1), pr_diff),
            "B1_DRT_logits_18d": (np.concatenate([zx, drt_z], axis=1), drt_z),
            "B2_DRT_feat_72d": (np.concatenate([zx, drt_f], axis=1), drt_f),
            "C_DRT_plus_NARP": (np.concatenate([zx, drt_f, pr_diff], axis=1), np.concatenate([drt_f, pr_diff], axis=1)),
        }

        s_res = {}
        for gname in GROUPS:
            X_full, X_stand = feat_map[gname]
            l2 = 5e-2 if X_full.shape[1] > 100 else 1e-2
            oof_any = fit_binary_2fold(X_full, y_any, fold_ids, device, l2=l2)
            oof_sc = fit_binary_2fold(X_full[sc_mask], y_sc, fold_sc, device, l2=l2)
            oof_mc = fit_multiclass_2fold(X_full, eval_y, fold_ids, device, l2=l2)
            mc = multiclass_diag(eval_y, oof_mc)

            hard_auc = 0.5
            stand_auc = 0.5
            if X_stand is not None:
                l2s = 5e-2 if X_stand.shape[1] > 100 else 1e-2
                oof_st = fit_binary_2fold(X_stand, y_any, fold_ids, device, l2=l2s)
                stand_auc = auroc_np(y_any, oof_st)
                hard_auc = auroc_np(y_any[hard_mask], oof_st[hard_mask]) if hard_mask.sum() > 20 else 0.5

            s_res[gname] = {
                "any_auprc": auroc_np(y_any, oof_any) if False else auprc_np(y_any, oof_any),
                "any_fp95": fp_at_recall(y_any, oof_any, 0.95),
                "sc_auprc": auprc_np(y_sc, oof_sc),
                "sc_fp": fp_at_recall(y_sc, oof_sc, base_sc_rec),
                "stand_auc": stand_auc,
                "hard_auc": hard_auc,
                "n_hard": int(hard_mask.sum()),
                **mc,
            }
        per_seed[f"seed{s}"] = s_res
        print(f"[seed{s}] done in {time.time()-ts:.1f}s (n_hard={int(hard_mask.sum())}, PeakRSS={get_peak_rss_gb():.2f}GB)", flush=True)

    # Aggregate 3-seed means
    summary = {}
    keys = [k for k in per_seed["seed0"]["BASE_CNN_9d"].keys()]
    for gname in GROUPS:
        summary[gname] = {k: float(np.mean([per_seed[f"seed{s}"][gname][k] for s in (0, 1, 2)])) for k in keys}

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump({"elapsed_sec": round(time.time() - t0, 1), "peak_rss_gb": round(get_peak_rss_gb(), 2),
                   "summary": summary, "per_seed": per_seed}, fh, indent=2)

    print(f"\n=== TRACK B 60s PROBE (3-seed mean, 32,482 held-out train, Val/Test untouched, {time.time()-t0:.1f}s) ===")
    print(f"{'Group':22s} | {'Macro9':7s} {'dMac':7s} | {'d<->n':6s} {'d->d':5s} {'4Pair':5s} | {'AnyFP95':7s} {'dFP95':6s} | {'ScFP':5s} {'dSc':5s} | {'HardAUC':7s}")
    print("-" * 108)
    b = summary["BASE_CNN_9d"]
    for gname in GROUPS:
        r = summary[gname]
        dmac = (r["macro_f1"] - b["macro_f1"]) * 100.0
        dfp = r["any_fp95"] - b["any_fp95"]
        dsc = r["sc_fp"] - b["sc_fp"]
        hstr = f"{r['hard_auc']:.4f}" if gname != "BASE_CNN_9d" else "   ---"
        print(
            f"{gname:22s} | {r['macro_f1']:.4f}  {dmac:+6.2f}% | {r['d_n_tot']:6.1f} {r['d_to_d']:5.1f} {r['target_4pairs']:5.1f} | "
            f"{r['any_fp95']:7.1f} {dfp:+6.1f} | {r['sc_fp']:5.1f} {dsc:+5.1f} | {hstr}"
        )


if __name__ == "__main__":
    main()
