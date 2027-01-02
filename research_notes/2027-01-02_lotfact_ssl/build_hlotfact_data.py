"""Build strictly-unlabeled H-LotFact (LotFact-SSL v3) single-wafer dataset.

Hierarchical Product -> Lot -> Wafer factorization from intact WM-811K lots (m >= 8).
ZERO labels used during dataset build (excludes ALL lots containing any val_idx or test_idx wafer).
ZERO hand-drawn synthetic defects. Low-RAM 3-pass mmap pipeline.

Targets per wafer (4, 24, 24) uint8:
  ch0: p_lot_24     (4x4 avg-pool of leave-one-out lot mean fail map, 0..255)
  ch1: delta_lot_24 (4x4 avg-pool of clip(p_lot - p_prod, 0, 1), 0..255)
  ch2: m_spor_lot_24 (4x4 max-pool of lot-calibrated sporadic innovation mask + broken-scratch rescue, {0,1})
  ch3: m_exc_prod_24 (4x4 max-pool of out-of-lot product-calibrated excess mask, {0,1})

Aux arrays:
  {prefix}_packed.npy       (N, 96, 24) uint8
  {prefix}_targets.npy      (N, 4, 24, 24) uint8
  {prefix}_aux_flags.npy    (N, 2) uint8      [is_thin_lot, is_lot_sys]
  {prefix}_self_exc_3z.npy  (N, 3) float32    radial zone means of clip(xk - p_prod, 0, 1)
  {prefix}_stratum.npy      (N,) uint8        1..6 (G1..G6)
  {prefix}_wafer_idx.npy    (N,) int32
  {prefix}_meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as nd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
if PEAKMEM_DIR not in sys.path:
    sys.path.insert(0, PEAKMEM_DIR)

try:
    from peakmem import cap, peak
except Exception:
    def cap(_gb):
        return None
    def peak():
        return (0.0, 0.0)

CACHE = r"F:\umm_export\umm_models\wafer_cache"
DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
FAIL_RATIO = r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy"
LOT = os.path.join(ROOT, "results", "lot_recurrence", "wm811k_lot.npy")
BLOB = os.path.join(CACHE, "ver3", "largest_blob.npy")
DEFAULT_OUT = os.path.join(CACHE, "lotfact_ssl")

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
NUM_CLASSES = 9
V_LUT = np.array([[(b >> q) & 3 for q in (0, 2, 4, 6)] for b in range(256)], dtype=np.uint8)
STRUCT8 = np.ones((3, 3), dtype=np.int32)

# Precompute 96x96 radial zone masks (<0.45, [0.45, 0.78), >=0.78) and 12-ring bins
_COORDS96 = (np.arange(96, dtype=np.float32) + 0.5) / 48.0 - 1.0
_YY96, _XX96 = np.meshgrid(_COORDS96, _COORDS96, indexing="ij")
_R96 = np.sqrt(_XX96 * _XX96 + _YY96 * _YY96)
ZONES96 = np.stack([
    (_R96 < 0.45).astype(np.float32),
    ((_R96 >= 0.45) & (_R96 < 0.78)).astype(np.float32),
    (_R96 >= 0.78).astype(np.float32),
], axis=0)  # (3, 96, 96)
RING12_96 = np.clip((_R96 * 12.0).astype(np.int32), 0, 11)

STRAT_NAMES = {
    1: "G1_spor_thin",
    2: "G2_spor_other",
    3: "G3_prod_exc",
    4: "G4_high_fr",
    5: "G5_norm_nz",
    6: "G6_norm_empty",
}
DEFAULT_QUOTAS = {1: 30000, 2: 35000, 4: 20000, 3: 55000, 5: 52000, 6: 8000}


def get_splits(labels: np.ndarray, split_seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(split_seed)
    tr, va, te = [], [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        n_va = int(round(0.1 * len(idx)))
        tr.append(idx[:n_tr])
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


def cc_elongation(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return 1.0
    pts = np.stack([ys, xs], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / len(pts)
    ev = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 0.25)))


def downsample_avg_24(arr: np.ndarray) -> np.ndarray:
    a24 = arr.reshape(24, 4, 24, 4).mean(axis=(1, 3))
    return np.clip(np.round(a24 * 255.0), 0, 255).astype(np.uint8)


def downsample_max_24(mask96: np.ndarray) -> np.ndarray:
    return mask96.reshape(24, 4, 24, 4).max(axis=(1, 3)).astype(np.uint8)


def radial12_fallback(lot_mean: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.zeros((96, 96), dtype=np.float32)
    rv = RING12_96[valid]
    lv = lot_mean[valid]
    for b in range(12):
        bm = (rv == b)
        if bm.any():
            out[valid & (RING12_96 == b)] = float(lv[bm].mean())
    return out


def compute_excess_cc(
    xk: np.ndarray,
    ref_map: np.ndarray,
    ref_fr: float,
    die_scale: float,
    w_fr_k: float,
    allow_rescue: bool = False,
) -> tuple[np.ndarray, bool, bool, bool, float]:
    """Return (m96, qual_any, is_thin, rescued, max_exc_die)."""
    thr = min(0.35, ref_fr + 0.15)
    exc_raw = (xk > 0.5) & (ref_map < thr)
    m96 = np.zeros((96, 96), dtype=np.uint8)
    if not exc_raw.any():
        return m96, False, False, False, 0.0

    el, ne = nd.label(exc_raw, structure=STRUCT8)
    max_exc_die = 0.0
    max_llr = 0.0
    max_elong = 1.0
    qual_any = False
    if ne > 0:
        esz = np.bincount(el.ravel())[1:]
        max_exc_die = float(esz.max()) * die_scale
        min_px = max(2, int(np.floor(8.0 / max(die_scale, 1e-6))))
        for cid0 in np.nonzero(esz >= min_px)[0]:
            size_die = float(esz[cid0]) * die_scale
            if size_die < 10.0:
                continue
            cm = (el == (cid0 + 1))
            ref_mean_c = float(ref_map[cm].mean())
            if ref_mean_c / (ref_fr + 0.01) > 1.35:
                continue
            llr_c = float(np.sum(np.log((1.0 - ref_map[cm] + 0.02) / (ref_map[cm] + 0.02)))) * die_scale
            if llr_c < 25.0:
                continue
            m96[cm] = 1
            qual_any = True
            if llr_c > max_llr:
                max_llr = llr_c
                max_elong = cc_elongation(cm)

    if qual_any:
        return m96, True, (max_elong >= 3.0), False, max_exc_die

    # Broken-scratch rescue (only for lot-calibrated sporadic map when standard CC passed nothing)
    if allow_rescue and (0.005 < w_fr_k < 0.12) and (ref_fr < 0.08):
        dil = nd.binary_dilation(exc_raw, structure=STRUCT8)
        el_b, ne_b = nd.label(dil, structure=STRUCT8)
        if ne_b > 0:
            # Count raw exc pixels inside each bridged component
            raw_ids = el_b[exc_raw]
            raw_cnt = np.bincount(raw_ids, minlength=ne_b + 1)[1:]
            min_px_r = max(2, int(np.floor(5.5 / max(die_scale, 1e-6))))
            rescued = False
            best_llr = 0.0
            for cid0 in np.nonzero(raw_cnt >= min_px_r)[0]:
                size_die = float(raw_cnt[cid0]) * die_scale
                if size_die < 7.0:
                    continue
                cm = (el_b == (cid0 + 1)) & exc_raw
                ref_mean_c = float(ref_map[cm].mean())
                if ref_mean_c / (ref_fr + 0.01) > 1.25:
                    continue
                llr_c = float(np.sum(np.log((1.0 - ref_map[cm] + 0.02) / (ref_map[cm] + 0.02)))) * die_scale
                if llr_c < 18.0:
                    continue
                elong = cc_elongation(cm)
                if elong < 3.5:
                    continue
                m96[cm] = 1
                rescued = True
                if llr_c > best_llr:
                    best_llr = llr_c
            if rescued:
                return m96, True, True, True, max_exc_die

    return m96, False, False, False, max_exc_die


def group_lots(allowed_idx: np.ndarray, lot_work: np.ndarray, min_lot_size: int):
    order = np.argsort(lot_work, kind="mergesort")
    sorted_idx = allowed_idx[order]
    sorted_lot = lot_work[order]
    _, starts, counts = np.unique(sorted_lot, return_index=True, return_counts=True)
    good_li = np.nonzero(counts >= min_lot_size)[0]
    return sorted_idx, starts, counts, good_li


def get_majority_shape_wafers(w_idx: np.ndarray, shapes: np.ndarray, min_lot_size: int):
    sh = shapes[w_idx, 0].astype(np.int64) * 10000 + shapes[w_idx, 1].astype(np.int64)
    u_sh, sh_cnt = np.unique(sh, return_counts=True)
    main_sh = int(u_sh[np.argmax(sh_cnt)])
    w_idx = w_idx[sh == main_sh]
    if len(w_idx) < min_lot_size:
        return None, main_sh
    return w_idx, main_sh


def corr_1d(xv: np.ndarray, pv: np.ndarray) -> float:
    if xv.std() > 1e-6 and pv.std() > 1e-6:
        xc = xv - xv.mean()
        pc = pv - pv.mean()
        return float((xc * pc).sum() / (np.sqrt((xc * xc).sum() * (pc * pc).sum()) + 1e-12))
    return 0.0


def build_product_stats(
    sorted_idx: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    good_li: np.ndarray,
    shapes: np.ndarray,
    packed,
    min_lot_size: int,
    t0: float,
    tag: str = "pass1",
) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    prod_sum: dict[int, np.ndarray] = {}
    prod_cnt: dict[int, int] = {}
    for step_i, li in enumerate(good_li, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_idx, main_sh = get_majority_shape_wafers(sorted_idx[s:s + c], shapes, min_lot_size)
        if w_idx is None:
            continue
        maps = V_LUT[np.array(packed[w_idx], copy=True)].reshape(len(w_idx), 96, 96)
        fail_sum = (maps == 2).sum(axis=0, dtype=np.float32)
        if main_sh in prod_sum:
            prod_sum[main_sh] += fail_sum
            prod_cnt[main_sh] += len(w_idx)
        else:
            prod_sum[main_sh] = fail_sum.copy()
            prod_cnt[main_sh] = len(w_idx)
        if step_i % 5000 == 0 or step_i == len(good_li):
            print(f"  [{tag}] {step_i:5d}/{len(good_li)} lots, prods={len(prod_sum)} {time.time()-t0:5.1f}s peak={peak()[0]:.2f}GB", flush=True)
    return prod_sum, prod_cnt


def compute_lot_targets(
    w_idx: np.ndarray,
    main_sh: int,
    prod_sum: dict[int, np.ndarray],
    prod_cnt: dict[int, int],
    packed,
    shapes: np.ndarray,
    fr: np.ndarray,
    blob: np.ndarray,
    compute_arrays: bool,
):
    m = len(w_idx)
    maps = V_LUT[np.array(packed[w_idx], copy=True)].reshape(m, 96, 96)
    valid = maps[0] > 0
    n_valid = max(1, int(valid.sum()))
    fails = (maps == 2).astype(np.float32)
    fail_sum = fails.sum(axis=0)
    dies_val = float(shapes[w_idx[0], 2])
    die_scale = dies_val / float(n_valid)
    w_fr = fr[w_idx].astype(np.float32)
    w_blob = blob[w_idx].astype(np.float32)

    p_other_cnt = prod_cnt[main_sh] - m
    if p_other_cnt >= 8:
        p_prod = (prod_sum[main_sh] - fail_sum) / float(p_other_cnt)
        used_fallback = False
    else:
        p_prod = radial12_fallback(fail_sum / float(m), valid)
        used_fallback = True
    prod_fr = float(p_prod[valid].mean())

    zv = ZONES96 * valid[None, :, :].astype(np.float32)
    z_den = np.maximum(zv.sum(axis=(1, 2)), 1.0)

    out = []
    for k in range(m):
        xk = fails[k]
        p_lot = (fail_sum - xk) / float(m - 1)
        pv_lot = p_lot[valid]
        lot_fr = float(pv_lot.mean())
        corr_lot = corr_1d(xk[valid], pv_lot)
        delta_lot = np.clip(p_lot - p_prod, 0.0, 1.0)

        m_spor, has_spor, is_thin, rescued, max_exc_lot_die = compute_excess_cc(
            xk, p_lot, lot_fr, die_scale, float(w_fr[k]), allow_rescue=True
        )
        m_prod, has_exc_prod, _, _, _ = compute_excess_cc(
            xk, p_prod, prod_fr, die_scale, float(w_fr[k]), allow_rescue=False
        )
        d_lot_24 = downsample_avg_24(delta_lot)
        is_lot_sys = (not has_spor) and (w_fr[k] > 0.01) and (
            corr_lot >= 0.35 or int(d_lot_24.max()) >= 38 or w_blob[k] >= 20.0 or w_fr[k] >= 0.25
        )

        # Disjoint strata G1..G6
        fk = float(w_fr[k])
        bk = float(w_blob[k])
        if has_spor and is_thin and fk > 0.005:
            strat = 1
        elif has_spor and (not is_thin) and fk > 0.005:
            strat = 2
        elif (not has_spor) and fk >= 0.25:
            strat = 4
        elif (not has_spor) and (0.01 < fk < 0.25) and (has_exc_prod or is_lot_sys):
            strat = 3
        elif fk > 0.005 and max_exc_lot_die <= 6.0 and corr_lot < 0.30 and bk < 14.0:
            strat = 5
        elif fk <= 0.005 and (not has_spor):
            strat = 6
        else:
            strat = 0

        if compute_arrays:
            t4 = np.stack([
                downsample_avg_24(p_lot),
                d_lot_24,
                downsample_max_24(m_spor),
                downsample_max_24(m_prod),
            ], axis=0)
            self_exc = np.clip(xk - p_prod, 0.0, 1.0)
            se3z = ((self_exc[None, :, :] * zv).sum(axis=(1, 2)) / z_den).astype(np.float32)
            out.append((int(w_idx[k]), strat, int(is_thin), int(is_lot_sys), int(rescued), t4, se3z))
        else:
            out.append((int(w_idx[k]), strat, int(is_thin), int(is_lot_sys), int(rescued)))
    return out, used_fallback


def print_audit_table(name: str, idxs: list[int], labels: np.ndarray):
    n = len(idxs)
    if n == 0:
        print(f"  {name:18s}: N=0")
        return
    y = labels[np.array(idxs, dtype=np.int64)]
    cnt = np.bincount(y, minlength=NUM_CLASSES)
    defect_pct = 100.0 * (1.0 - cnt[8] / n)
    top = " ".join(f"{CLASSES[c]}:{100*cnt[c]/n:.1f}%" for c in range(NUM_CLASSES) if cnt[c] > 0)
    print(f"  {name:18s}: N={n:5d} defect={defect_pct:5.1f}% none={100*cnt[8]/n:5.1f}% | {top}")


def run_audit(args):
    cap(args.ram_cap_gb)
    t0 = time.time()
    labels = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
    lot = np.load(LOT)
    fr = np.load(FAIL_RATIO)
    blob = np.load(BLOB)
    shapes = np.load(DIES)
    packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")

    train_idx, val_idx, test_idx = get_splits(labels, split_seed=args.split_seed)
    vt_lots = np.unique(lot[np.concatenate([val_idx, test_idx])])
    is_train = np.zeros(len(labels), dtype=bool)
    is_train[train_idx] = True

    # Audit uses unlabeled + train_idx siblings strictly excluding val/test lots (never touches val/test)
    allowed_mask = (~np.isin(lot, vt_lots)) & ((labels < 0) | is_train)
    allowed_idx = np.nonzero(allowed_mask)[0]
    sorted_idx, starts, counts, good_li = group_lots(allowed_idx, lot[allowed_idx], args.min_lot_size)
    print(f"[audit] eligible lots (excl val/test): {len(good_li):,}, train wafers total={len(train_idx):,}", flush=True)

    prod_sum, prod_cnt = build_product_stats(sorted_idx, starts, counts, good_li, shapes, packed, args.min_lot_size, t0, "audit-p1")

    buckets: dict[int, list[int]] = {s: [] for s in range(0, 7)}
    g1_std, g1_rescued = [], []
    n_train_seen = 0
    n_fallback_lots = 0
    for step_i, li in enumerate(good_li, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_raw = sorted_idx[s:s + c]
        # Skip lots with zero labeled train wafers for fast audit
        if not is_train[w_raw].any():
            continue
        w_idx, main_sh = get_majority_shape_wafers(w_raw, shapes, args.min_lot_size)
        if w_idx is None or (not is_train[w_idx].any()):
            continue
        recs, fb = compute_lot_targets(w_idx, main_sh, prod_sum, prod_cnt, packed, shapes, fr, blob, compute_arrays=False)
        n_fallback_lots += int(fb)
        for gidx, strat, is_thin, is_lot_sys, rescued in recs:
            if not is_train[gidx]:
                continue
            n_train_seen += 1
            buckets[strat].append(gidx)
            if strat == 1:
                if rescued:
                    g1_rescued.append(gidx)
                else:
                    g1_std.append(gidx)

    print(f"\n[audit] DONE in {time.time()-t0:.1f}s | train wafers in intact lots={n_train_seen:,} fallback_lots={n_fallback_lots} peak={peak()[0]:.2f}GB")
    for st_id in (1, 2, 3, 4, 5, 6, 0):
        print_audit_table(STRAT_NAMES.get(st_id, "G0_unassigned"), buckets[st_id], labels)
    print("\n[audit] Broken-scratch rescue breakdown inside G1_spor_thin:")
    print_audit_table("G1_standard", g1_std, labels)
    print_audit_table("G1_rescued", g1_rescued, labels)

    # Check pre-registered CPU Purity Audit Gates
    def pct(idxs, cls_id=None):
        if not idxs:
            return 0.0
        y = labels[np.array(idxs, dtype=np.int64)]
        return float(100.0 * (y == cls_id).mean()) if cls_id is not None else float(100.0 * (y != 8).mean())

    g1_scr = pct(buckets[1], 6)
    g1_def = pct(buckets[1], None)
    g3_def = pct(buckets[3], None)
    g5_none = pct(buckets[5], 8)
    print(f"\n[audit] GATES:")
    print(f"  G1_spor_thin Scratch >= 20% : {g1_scr:5.1f}% {'PASS' if g1_scr >= 20.0 else 'FAIL'}")
    print(f"  G1_spor_thin defect  >= 60% : {g1_def:5.1f}% {'PASS' if g1_def >= 60.0 else 'FAIL'}")
    print(f"  G3_prod_exc  defect  >= 45% : {g3_def:5.1f}% {'PASS' if g3_def >= 45.0 else 'FAIL'}")
    print(f"  G5_norm_nz   none    >= 85% : {g5_none:5.1f}% {'PASS' if g5_none >= 85.0 else 'FAIL'}")


def build(args):
    cap(args.ram_cap_gb)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    labels = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
    lot = np.load(LOT)
    fr = np.load(FAIL_RATIO)
    blob = np.load(BLOB)
    shapes = np.load(DIES)
    packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")

    train_idx, val_idx, test_idx = get_splits(labels, split_seed=args.split_seed)
    if args.labeled_only_ctrl:
        rng_sub = np.random.default_rng(args.seed)
        lab_list = []
        for c in range(NUM_CLASSES):
            ix = rng_sub.permutation(train_idx[labels[train_idx] == c])
            lab_list.append(ix[:max(1, int(round(0.05 * len(ix))))])
        allowed_idx = np.concatenate(lab_list)
        sh_key = shapes[allowed_idx, 0].astype(np.int64) * 10000 + shapes[allowed_idx, 1].astype(np.int64)
        lot_work = np.full(len(allowed_idx), -1, dtype=np.int64)
        next_lid = 0
        for sk in np.unique(sh_key):
            pos = np.nonzero(sh_key == sk)[0]
            if len(pos) < args.min_lot_size:
                continue
            perm_p = rng.permutation(pos)
            chunks = [perm_p[i:i + 25] for i in range(0, len(perm_p), 25)]
            if len(chunks) >= 2 and len(chunks[-1]) < args.min_lot_size:
                chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
                chunks.pop()
            for ch in chunks:
                lot_work[ch] = next_lid
                next_lid += 1
        keep_m = lot_work >= 0
        allowed_idx = allowed_idx[keep_m]
        lot_work = lot_work[keep_m]
        print(f"[build] --labeled_only_ctrl ENABLED (0 unlabeled): {next_lid:,} pseudo-lots, {len(allowed_idx):,} wafers", flush=True)
    else:
        vt_lots = np.unique(lot[np.concatenate([val_idx, test_idx])])
        allowed_mask = (labels < 0) & (~np.isin(lot, vt_lots))
        allowed_idx = np.nonzero(allowed_mask)[0]
        lot_work = lot[allowed_idx]
        print(f"[build] strictly unlabeled wafers (excl val/test lots): {len(allowed_idx):,}", flush=True)

    sorted_idx, starts, counts, good_li = group_lots(allowed_idx, lot_work, args.min_lot_size)
    print(f"[build] eligible lots (m>={args.min_lot_size}): {len(good_li):,}", flush=True)

    # Pass 1: Product fail sum per (H, W)
    prod_sum, prod_cnt = build_product_stats(sorted_idx, starts, counts, good_li, shapes, packed, args.min_lot_size, t0, "pass1")

    # Pass 2: Classify all eligible wafers into disjoint G1..G6 storing ONLY integer indices (< 25 MB!)
    cand_w: dict[int, list[int]] = {s: [] for s in range(1, 7)}
    cand_li: dict[int, list[int]] = {s: [] for s in range(1, 7)}
    n_rescued_raw = 0
    n_fallback_lots = 0
    n_scanned_lots = 0
    n_scanned_wafers = 0
    for step_i, li in enumerate(good_li, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_idx, main_sh = get_majority_shape_wafers(sorted_idx[s:s + c], shapes, args.min_lot_size)
        if w_idx is None:
            continue
        recs, fb = compute_lot_targets(w_idx, main_sh, prod_sum, prod_cnt, packed, shapes, fr, blob, compute_arrays=False)
        n_scanned_lots += 1
        n_scanned_wafers += len(w_idx)
        n_fallback_lots += int(fb)
        for gidx, strat, is_thin, is_lot_sys, rescued in recs:
            n_rescued_raw += rescued
            if strat > 0:
                cand_w[strat].append(gidx)
                cand_li[strat].append(int(li))
        if step_i % 5000 == 0 or step_i == len(good_li):
            cnt_str = " ".join(f"G{k}={len(cand_w[k]):,}" for k in range(1, 7))
            print(f"  [pass2] {step_i:5d}/{len(good_li)} {time.time()-t0:5.1f}s | {cnt_str} rescued={n_rescued_raw:,} peak={peak()[0]:.2f}GB", flush=True)

    uniq_counts = {k: len(cand_w[k]) for k in range(1, 7)}
    print(f"[build] UNIQUE: {uniq_counts} rescued={n_rescued_raw:,} fallback_lots={n_fallback_lots}", flush=True)

    # Scale quotas proportionally to args.n_total / 200000; cap oversampling <= 4x in non-ctrl mode
    scale = args.n_total / 200000.0
    quotas = {k: int(round(DEFAULT_QUOTAS[k] * scale)) for k in range(1, 7)}
    # Make sum exact
    quotas[5] += args.n_total - sum(quotas.values())

    max_rep = 10**6 if args.labeled_only_ctrl else 4
    alloc = {}
    leftover = 0
    for k in (1, 2, 4, 6, 3, 5):
        u = uniq_counts[k]
        cap_k = u * max_rep
        take = min(quotas[k], cap_k)
        alloc[k] = take
        leftover += quotas[k] - take

    # Redistribute leftover into G3_prod_exc & G5_norm_nz respecting <= 4x cap
    if leftover > 0:
        for k in (3, 5):
            room = max(0, uniq_counts[k] * max_rep - alloc[k])
            if k == 3:
                add = min(room, leftover // 2)
            else:
                add = min(room, leftover)
            alloc[k] += add
            leftover -= add
        if leftover > 0:
            for k in (3, 5, 2, 4, 1, 6):
                room = max(0, uniq_counts[k] * max_rep - alloc[k])
                add = min(room, leftover)
                alloc[k] += add
                leftover -= add

    print(f"[build] ALLOCATED QUOTAS: {alloc} (total={sum(alloc.values()):,}, leftover={leftover})", flush=True)

    sel_w_list, sel_s_list, need_lots = [], [], set()
    for k in range(1, 7):
        n_want = alloc[k]
        u = uniq_counts[k]
        if n_want == 0 or u == 0:
            continue
        rep = n_want > u
        chosen = rng.choice(u, size=n_want, replace=rep)
        arr_w = np.asarray(cand_w[k], dtype=np.int32)[chosen]
        arr_li = np.asarray(cand_li[k], dtype=np.int32)[chosen]
        sel_w_list.append(arr_w)
        sel_s_list.append(np.full(n_want, k, dtype=np.uint8))
        need_lots.update(arr_li.tolist())

    sel_w = np.concatenate(sel_w_list)
    sel_s = np.concatenate(sel_s_list)
    N = len(sel_w)
    perm = rng.permutation(N)
    sel_w = sel_w[perm]
    sel_s = sel_s[perm]

    # Map wafer_idx -> output positions (handles duplicates cleanly)
    pos_map: dict[int, list[int]] = {}
    for oi, wi in enumerate(sel_w):
        pos_map.setdefault(int(wi), []).append(oi)

    # Free Pass 2 lists before allocating output arrays
    cand_w.clear()
    cand_li.clear()

    targets = np.empty((N, 4, 24, 24), dtype=np.uint8)
    aux_flags = np.empty((N, 2), dtype=np.uint8)
    self_exc_3z = np.empty((N, 3), dtype=np.float32)

    # Pass 3: Recompute targets ONLY for lots containing at least one selected wafer
    need_lots_sorted = sorted(need_lots)
    print(f"[build] Pass 3: computing targets for {len(need_lots_sorted):,} lots ({len(pos_map):,} unique wafers -> {N:,} rows)...", flush=True)
    filled = 0
    for step_i, li in enumerate(need_lots_sorted, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_idx, main_sh = get_majority_shape_wafers(sorted_idx[s:s + c], shapes, args.min_lot_size)
        if w_idx is None:
            continue
        recs, _ = compute_lot_targets(w_idx, main_sh, prod_sum, prod_cnt, packed, shapes, fr, blob, compute_arrays=True)
        for gidx, strat, is_thin, is_lot_sys, _rescued, t4, se3z in recs:
            ps = pos_map.get(gidx)
            if ps is None:
                continue
            for oi in ps:
                targets[oi] = t4
                aux_flags[oi, 0] = is_thin
                aux_flags[oi, 1] = is_lot_sys
                self_exc_3z[oi] = se3z
                filled += 1
        if step_i % 5000 == 0 or step_i == len(need_lots_sorted):
            print(f"  [pass3] {step_i:5d}/{len(need_lots_sorted)} filled={filled:,}/{N:,} {time.time()-t0:5.1f}s peak={peak()[0]:.2f}GB", flush=True)

    assert filled == N, f"Target fill mismatch: filled={filled} != N={N}"
    prod_sum.clear()
    prod_cnt.clear()
    pos_map.clear()

    # Extract packed 96x24 maps in sorted index order for fast sequential mmap reads
    packed_out = np.empty((N, 96, 24), dtype=np.uint8)
    ord_w = np.argsort(sel_w)
    for st in range(0, N, 4096):
        sl = ord_w[st:st + 4096]
        packed_out[sl] = packed[sel_w[sl]]

    os.makedirs(args.out_dir, exist_ok=True)
    pfx = os.path.join(args.out_dir, args.prefix)
    np.save(f"{pfx}_packed.npy", packed_out)
    np.save(f"{pfx}_targets.npy", targets)
    np.save(f"{pfx}_aux_flags.npy", aux_flags)
    np.save(f"{pfx}_self_exc_3z.npy", self_exc_3z)
    np.save(f"{pfx}_stratum.npy", sel_s)
    np.save(f"{pfx}_wafer_idx.npy", sel_w)

    meta = {
        "prefix": args.prefix,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "labeled_only_ctrl": bool(args.labeled_only_ctrl),
        "min_lot_size": args.min_lot_size,
        "lots_eligible": int(len(good_li)),
        "lots_scanned": int(n_scanned_lots),
        "wafers_scanned": int(n_scanned_wafers),
        "fallback_lots": int(n_fallback_lots),
        "rescued_broken_scratch_raw": int(n_rescued_raw),
        "unique_counts": {STRAT_NAMES[k]: int(uniq_counts[k]) for k in range(1, 7)},
        "sampled_counts": {STRAT_NAMES[k]: int(alloc[k]) for k in range(1, 7)},
        "N": int(N),
        "spor_lot_pos_frac": round(float((targets[:, 2].sum(axis=(1, 2)) > 0).mean()), 4),
        "exc_prod_pos_frac": round(float((targets[:, 3].sum(axis=(1, 2)) > 0).mean()), 4),
        "is_thin_frac": round(float(aux_flags[:, 0].mean()), 4),
        "is_lot_sys_frac": round(float(aux_flags[:, 1].mean()), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_ram_gb": round(peak()[0], 3),
        "peak_commit_gb": round(peak()[1], 3),
    }
    with open(f"{pfx}_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("\n[build] DONE!", json.dumps(meta, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--prefix", default="hlotfact_v3_200k_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--min_lot_size", type=int, default=8)
    p.add_argument("--n_total", type=int, default=200000)
    p.add_argument("--labeled_only_ctrl", action="store_true")
    p.add_argument("--audit_train", action="store_true")
    p.add_argument("--ram_cap_gb", type=float, default=3.0)
    args = p.parse_args()
    if args.audit_train:
        run_audit(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
