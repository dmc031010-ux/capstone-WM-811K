"""Ultra-low-RAM (<120 MB, pure numpy+scipy, mmap_mode='r') CPU feasibility audit for IsoCut-SSL v2.

STRICTLY UNTOUCHED: Val and Test splits are NEVER read or indexed.
Measures on Train split + Unlabeled SSL pool:
  1. Per-class (all 9 classes on Train): median |M|, |C_1|, iso_valid% (|M\C_1| >= |C_1|),
     exact quantiles (P25/P50/P75/P90) of percolation dominance rho(x), and AUROC(none vs class).
  2. Risk check: how much real `none` (with 18.2% rim fail rate) leaks into high rho (>=0.5, >=0.7),
     comparing plain rho(x) vs rho_pow2 vs dom_ratio = |C_1|/(|C_2|+1).
  3. Unlabeled pool (50,000 random wafers from 638K unlabeled): exact counts of empty, iso_valid,
     high-rho (>=0.3, >=0.5, >=0.7), and Same-Grid (H, W) group size coverage for Same-Grid Batching.

GATES fixed before the first run (native die grid, all must hold):
  G1 rho separates: AUC(none vs Scratch), (none vs Loc), (none vs Edge-Loc) each >= 0.80
  G2 fuel is real: iso_valid >= 50% in each of Scratch, Loc, Edge-Loc
  G3 selection is clean: at natural class ratios, >= 50% of {iso_valid & rho >= 0.5} are defects
  Control: rho should beat plain |C1| on G1's AUCs, otherwise rho adds nothing.
"""
import os
import time
import numpy as np
from scipy import ndimage

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
STRUCT8 = np.ones((3, 3), dtype=np.int32)
CACHE_DIR = r"F:\umm_export\umm_models\wafer_cache"
DIES_PATH = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"


def unpack2bit_np(p_row: np.ndarray) -> np.ndarray:
    """(H, W//4) uint8 -> (H, W) uint8 in {0, 1, 2}."""
    h, w4 = p_row.shape
    out = np.empty((h, w4, 4), dtype=np.uint8)
    out[..., 0] = p_row & 3
    out[..., 1] = (p_row >> 2) & 3
    out[..., 2] = (p_row >> 4) & 3
    out[..., 3] = (p_row >> 6) & 3
    return out.reshape(h, w4 * 4)


def compute_isocut_stats_one(fail_mask: np.ndarray) -> tuple[int, int, int, float, int]:
    """Compute (n_fail, c1, c2, rho, iso_valid) on a 2D boolean fail mask (96x96 or native)."""
    n_fail = int(fail_mask.sum())
    if n_fail == 0:
        return 0, 0, 0, 0.0, 0
    lab, n_comp = ndimage.label(fail_mask, structure=STRUCT8)
    if n_comp == 0:
        return n_fail, 0, 0, 0.0, 0
    sizes = np.bincount(lab.ravel())[1:]
    sizes.sort()  # ascending: smallest first, largest last
    c1 = int(sizes[-1])
    c2 = int(sizes[-2]) if len(sizes) >= 2 else 0
    w_all = float(np.sum(sizes.astype(np.float64) ** 2))
    rem = n_fail - c1
    iso_valid = 1 if (c1 >= 4 and rem >= c1) else 0

    # Smallest-first dust deletion matching k = min(c1, rem)
    k = min(c1, rem)
    dust_w = 0.0
    if k > 0 and len(sizes) >= 2:
        acc = 0
        for s in sizes[:-1]:
            si = int(s)
            if acc + si <= k:
                dust_w += float(si * si)
                acc += si
            else:
                take = k - acc
                # Partial split of last dust component: W drops from si^2 to (si-take)^2
                dust_w += float(si * si - (si - take) * (si - take))
                acc = k
                break
            if acc >= k:
                break
    # W(x^+) - W(x^-) = (W_all - dust_w) - (W_all - c1^2) = c1^2 - dust_w
    rho = max(0.0, (float(c1 * c1) - dust_w) / (w_all + 1.0))
    return n_fail, c1, c2, rho, iso_valid


def auroc_fast(y_neg: np.ndarray, y_pos: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC without sklearn overhead."""
    if len(y_neg) == 0 or len(y_pos) == 0:
        return 0.5
    scores = np.concatenate([y_neg, y_pos])
    labels = np.concatenate([np.zeros(len(y_neg), dtype=np.int8), np.ones(len(y_pos), dtype=np.int8)])
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    l_ord = labels[order]
    # Average ranks for ties
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_ord[j] == s_ord[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    n_pos = float(len(y_pos))
    n_neg = float(len(y_neg))
    sum_pos_ranks = ranks[l_ord == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def peak_gb() -> float:
    """Peak working set of this process (Windows)."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "e", "f")]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return pmc.PeakWorkingSetSize / 2**30


def main():
    t0 = time.time()
    packed = np.load(os.path.join(CACHE_DIR, "wm811k_96_packed.npy"), mmap_mode="r")
    labels = np.load(os.path.join(CACHE_DIR, "wm811k_labels.npy"))
    shapes = np.load(DIES_PATH)  # (N, 3): h, w, dies

    # Exact train split identical to wafer/data.py WM811K._split(seed=0) — Val/Test NEVER touched!
    rng = np.random.default_rng(0)
    train_by_cls = {}
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        train_by_cls[c] = idx[:n_tr]
    unlabeled = np.nonzero(labels < 0)[0]

    print("=== 1. TRAIN SPLIT PER-CLASS ISOCUT AUDIT (Val/Test strictly untouched, 96x96 & Native) ===", flush=True)
    eval_rng = np.random.default_rng(42)
    cls_stats_96 = {}
    cls_stats_nat = {}

    for c, name in enumerate(CLASSES):
        pool = train_by_cls[c]
        cap = 3000 if name == "none" else min(500, len(pool))
        sel = eval_rng.choice(pool, size=cap, replace=False) if len(pool) > cap else pool

        rows96 = []
        rows_nat = []
        for idx in sel:
            m96 = unpack2bit_np(packed[idx])
            f96 = (m96 == 2)
            rows96.append(compute_isocut_stats_one(f96))

            # Exact native die grid recovery when h,w <= 96 (95.7% of WM-811K)
            h, w = int(shapes[idx, 0]), int(shapes[idx, 1])
            if 1 <= h <= 96 and 1 <= w <= 96:
                ri = np.clip(((np.arange(h) + 0.5) * 96 / h).astype(np.int64), 0, 95)
                ci = np.clip(((np.arange(w) + 0.5) * 96 / w).astype(np.int64), 0, 95)
                fnat = f96[ri][:, ci]
            else:
                fnat = f96
            rows_nat.append(compute_isocut_stats_one(fnat))

        arr96 = np.array(rows96, dtype=np.float64)
        arr_nat = np.array(rows_nat, dtype=np.float64)
        cls_stats_96[c] = arr96
        cls_stats_nat[c] = arr_nat

    for tag, store in (("96x96 PIXEL GRID", cls_stats_96), ("NATIVE DIE GRID", cls_stats_nat)):
        print(f"\n--- {tag} ---", flush=True)
        print(
            f"{'Class':10s} | {'N':4s} | {'med|M|':6s} | {'med|C1|':7s} | {'iso%':5s} | "
            f"{'rho P25/P50/P75/P90':23s} | {'r>=.5':5s} {'r>=.7':5s} | {'AUC(r)':6s} {'AUC(c1/c2)':10s}"
        )
        none_r = store[8][:, 3]
        none_dom = store[8][:, 1] / (store[8][:, 2] + 1.0)
        for c, name in enumerate(CLASSES):
            a = store[c]
            r = a[:, 3]
            dom = a[:, 1] / (a[:, 2] + 1.0)
            p25, p50, p75, p90 = np.percentile(r, [25, 50, 75, 90])
            auc_r = auroc_fast(none_r, r) if c != 8 else 0.5000
            auc_d = auroc_fast(none_dom, dom) if c != 8 else 0.5000
            print(
                f"{name:10s} | {len(a):4d} | {np.median(a[:,0]):6.1f} | {np.median(a[:,1]):7.1f} | "
                f"{a[:,4].mean()*100:5.1f} | {p25:.2f}/{p50:.2f}/{p75:.2f}/{p90:.2f}       | "
                f"{(r>=0.5).mean()*100:5.1f} {(r>=0.7).mean()*100:5.1f} | {auc_r:6.4f} {auc_d:10.4f}",
                flush=True,
            )

        print("  controls, AUC vs none:   |C1|     |M|", flush=True)
        for c, name in enumerate(CLASSES[:8]):
            print(f"    {name:10s}          {auroc_fast(store[8][:, 1], store[c][:, 1]):.4f}  "
                  f"{auroc_fast(store[8][:, 0], store[c][:, 0]):.4f}", flush=True)
        for thr in (0.3, 0.5, 0.7):
            # expected train-split counts at natural class ratios
            w = np.array([((store[c][:, 4] == 1) & (store[c][:, 3] >= thr)).mean() * len(train_by_cls[c])
                          for c in range(9)])
            print(f"  iso & rho>={thr}: defect share={w[:8].sum() / max(w.sum(), 1e-9) * 100:.1f}%  counts="
                  + ", ".join(f"{n}:{v:.0f}" for n, v in zip(CLASSES, w)), flush=True)

    print("\n=== 2. UNLABELED SSL POOL AUDIT (25,000 random wafers from 638K unlabeled, 96x96 & Native) ===", flush=True)
    u_sel = eval_rng.choice(unlabeled, size=25000, replace=False)
    u96 = np.empty((len(u_sel), 5), dtype=np.float64)
    unat = np.empty((len(u_sel), 5), dtype=np.float64)
    t_u = time.time()
    for i, idx in enumerate(u_sel):
        m96 = unpack2bit_np(packed[idx])
        f96 = (m96 == 2)
        u96[i] = compute_isocut_stats_one(f96)
        h, w = int(shapes[idx, 0]), int(shapes[idx, 1])
        if 1 <= h <= 96 and 1 <= w <= 96:
            ri = np.clip(((np.arange(h) + 0.5) * 96 / h).astype(np.int64), 0, 95)
            ci = np.clip(((np.arange(w) + 0.5) * 96 / w).astype(np.int64), 0, 95)
            fnat = f96[ri][:, ci]
        else:
            fnat = f96
        unat[i] = compute_isocut_stats_one(fnat)
    dt_u = time.time() - t_u
    print(f"Scanned 25,000 unlabeled wafers (both grids) in {dt_u:.1f}s ({dt_u/25000*1000:.2f} ms/wafer)", flush=True)

    for tag, arr in (("96x96", u96), ("Native", unat)):
        empty = (arr[:, 0] == 0).mean() * 100
        iso = (arr[:, 4] == 1).mean() * 100
        r = arr[:, 3]
        iso_r3 = ((arr[:, 4] == 1) & (r >= 0.3)).mean() * 100
        iso_r5 = ((arr[:, 4] == 1) & (r >= 0.5)).mean() * 100
        iso_r7 = ((arr[:, 4] == 1) & (r >= 0.7)).mean() * 100
        all_r5 = (r >= 0.5).mean() * 100
        all_r7 = (r >= 0.7).mean() * 100
        print(
            f"  [{tag:6s}] empty={empty:5.1f}% | iso_valid={iso:5.1f}% | "
            f"all(r>=.5)={all_r5:5.1f}% all(r>=.7)={all_r7:5.1f}% | "
            f"iso&(r>=.3)={iso_r3:5.1f}% (~{int(iso_r3*1000):,}/100K) "
            f"iso&(r>=.5)={iso_r5:5.1f}% (~{int(iso_r5*1000):,}/100K) "
            f"iso&(r>=.7)={iso_r7:5.1f}% (~{int(iso_r7*1000):,}/100K)",
            flush=True,
        )

    print("\n=== 3. SAME-GRID PRODUCT GROUP COVERAGE (all 638,507 unlabeled wafers) ===", flush=True)
    u_keys = shapes[unlabeled, 0] * 100000 + shapes[unlabeled, 1]
    uniq, cnts = np.unique(u_keys, return_counts=True)
    for thr in (32, 64, 128, 256, 1000):
        cov = cnts[cnts >= thr].sum() / len(unlabeled) * 100
        n_grp = (cnts >= thr).sum()
        print(f"  groups with >= {thr:4d} wafers: {n_grp:4d} products covering {cov:5.1f}% of unlabeled pool", flush=True)
    print(f"\nTotal elapsed: {time.time() - t0:.1f}s", flush=True)
    print(f"Peak working set: {peak_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
