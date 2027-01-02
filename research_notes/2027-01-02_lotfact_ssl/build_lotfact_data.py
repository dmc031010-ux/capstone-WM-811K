"""Build strictly-unlabeled LotFact-SSL dataset from intact WM-811K lots (m >= 8).

Zero labels used. Excludes ALL lots containing ANY val_idx or test_idx wafer (split_seed=0).
Always memory-maps wm811k_96_packed.npy to stay well under local RAM limits.

Outputs in --out_dir:
  {prefix}_anchor_packed.npy   (N, 96, 24) uint8
  {prefix}_pair_packed.npy     (N, 96, 24) uint8
  {prefix}_anchor_psib.npy     (N, 24, 24) uint8   (4x4 avg-pool of p_sib, quantized 0..255)
  {prefix}_anchor_minnov.npy   (N, 24, 24) uint8   (4x4 max-pool of sporadic innovation mask, {0,1})
  {prefix}_pair_psib.npy       (N, 24, 24) uint8
  {prefix}_pair_minnov.npy     (N, 24, 24) uint8
  {prefix}_pair_type.npy       (N,) uint8          (1=divergent neg, 2=sys pos, 3=norm pos)
  {prefix}_anchor_idx.npy      (N,) int32
  {prefix}_pair_idx.npy        (N,) int32
  {prefix}_meta.json           summary statistics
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

NUM_CLASSES = 9
V_LUT = np.array([[(b >> q) & 3 for q in (0, 2, 4, 6)] for b in range(256)], dtype=np.uint8)
STRUCT8 = np.ones((3, 3), dtype=np.int32)


def get_split_val_test(labels: np.ndarray, split_seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(split_seed)
    va, te = [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        n_va = int(round(0.1 * len(idx)))
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return np.concatenate(va), np.concatenate(te)


def cc_elongation(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    if len(ys) < 3:
        return 1.0
    pts = np.stack([ys, xs], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / len(pts)
    ev = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 0.25)))


def downsample_psib_24(p_sib: np.ndarray) -> np.ndarray:
    p24 = p_sib.reshape(24, 4, 24, 4).mean(axis=(1, 3))
    return np.clip(np.round(p24 * 255.0), 0, 255).astype(np.uint8)


def downsample_mask_24_max(m96: np.ndarray) -> np.ndarray:
    return m96.reshape(24, 4, 24, 4).max(axis=(1, 3)).astype(np.uint8)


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

    val_idx, test_idx = get_split_val_test(labels, split_seed=args.split_seed)
    if args.labeled_only_ctrl:
        # 0-unlabeled control: ONLY 5% labeled subset from train_idx (labels NOT used during SSL).
        # Chunk each (H, W) product group into pseudo-lots of size <= 25 (merge remainder < min_lot_size into prev).
        rng_tr = np.random.default_rng(args.split_seed)
        tr_list = []
        for c in range(NUM_CLASSES):
            ix = rng_tr.permutation(np.nonzero(labels == c)[0])
            tr_list.append(ix[:int(round(0.8 * len(ix)))])
        train_idx = np.concatenate(tr_list)
        rng_sub = np.random.default_rng(args.seed)
        lab_list = []
        for c in range(NUM_CLASSES):
            ix = rng_sub.permutation(train_idx[labels[train_idx] == c])
            lab_list.append(ix[:max(1, int(round(0.05 * len(ix))))])
        allowed_idx = np.concatenate(lab_list)
        print(f"[build] --labeled_only_ctrl ENABLED (0 unlabeled wafers!): N={len(allowed_idx):,}", flush=True)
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
        print(f"[build] LF0_prod pseudo-lots (m>={args.min_lot_size}, <=25): {next_lid:,} lots, {len(allowed_idx):,} wafers", flush=True)
    else:
        vt_lots = np.unique(lot[np.concatenate([val_idx, test_idx])])
        allowed_mask = (labels < 0) & (~np.isin(lot, vt_lots))
        allowed_idx = np.nonzero(allowed_mask)[0]
        print(f"[build] strictly unlabeled wafers (excluding val/test lots): {len(allowed_idx):,}", flush=True)

        if args.shuffle_lots:
            print("[build] --shuffle_lots ENABLED: permuting lot IDs within identical (H, W) shape", flush=True)
            lot_work = lot[allowed_idx].copy()
            sh_key = shapes[allowed_idx, 0].astype(np.int64) * 10000 + shapes[allowed_idx, 1].astype(np.int64)
            for sk in np.unique(sh_key):
                pos = np.nonzero(sh_key == sk)[0]
                if len(pos) > 1:
                    lot_work[pos] = rng.permutation(lot_work[pos])
        else:
            lot_work = lot[allowed_idx]

    order = np.argsort(lot_work, kind="mergesort")
    sorted_idx = allowed_idx[order]
    sorted_lot = lot_work[order]
    uniq_lot, starts, counts = np.unique(sorted_lot, return_index=True, return_counts=True)

    good_li = np.nonzero(counts >= args.min_lot_size)[0]
    print(f"[build] eligible lots (m>={args.min_lot_size}): {len(good_li):,}", flush=True)
    if args.max_lots > 0 and len(good_li) > args.max_lots:
        sel_li = np.sort(rng.choice(good_li, size=args.max_lots, replace=False))
    else:
        sel_li = good_li
    print(f"[build] scanning {len(sel_li):,} lots (shuffle_lots={args.shuffle_lots})...", flush=True)

    # Store candidate pairs compactly in lists of indices + cache 24x24 maps keyed by global wafer idx?
    # Better: store per-scanned-wafer 24x24 uint8 arrays in growing chunk lists ONLY for wafers used in pairs.
    # First pass collects pair records (a_idx, b_idx, ptype, is_thin, dfr) AND 24x24 maps for involved wafers.
    # Actually keeping a dict idx->(psib24, minnov24) for ~200K wafers is ~230 MB uint8, super small and O(1)!
    # Even leaner: store arrays of candidate pairs per stratum, and recompute 24x24 only? No, 100K*576*4 = 230 MB total.
    stratum1_thin = []   # (a_idx, b_idx, dfr)
    stratum1_other = []  # (a_idx, b_idx, dfr)
    stratum2 = []        # (a_idx, b_idx, dfr)
    stratum3_nz = []     # (a_idx, b_idx, dfr)  fr > 0.005
    stratum3_empty = []  # (a_idx, b_idx, dfr)  fr <= 0.005
    wafer_targets: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def remember(w_gidx: int, p24: np.ndarray, m24: np.ndarray):
        if w_gidx not in wafer_targets:
            wafer_targets[w_gidx] = (p24, m24)

    n_scanned_lots = 0
    n_scanned_wafers = 0
    n_out_total = 0
    n_thin_total = 0
    n_sys_total = 0
    n_norm_total = 0

    for step_i, li in enumerate(sel_li, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_idx = sorted_idx[s:s + c]
        sh = shapes[w_idx, 0].astype(np.int64) * 10000 + shapes[w_idx, 1].astype(np.int64)
        u_sh, sh_cnt = np.unique(sh, return_counts=True)
        main_sh = u_sh[np.argmax(sh_cnt)]
        w_idx = w_idx[sh == main_sh]
        m = len(w_idx)
        if m < args.min_lot_size:
            continue

        maps = V_LUT[np.array(packed[w_idx], copy=True)].reshape(m, 96, 96)
        valid = maps[0] > 0
        n_valid = max(1, int(valid.sum()))
        fails = (maps == 2).astype(np.float32)
        fail_sum = fails.sum(axis=0)
        dies_val = float(shapes[w_idx[0], 2])
        die_scale = dies_val / float(n_valid)
        w_fr = fr[w_idx].astype(np.float32)
        w_blob = blob[w_idx].astype(np.float32)

        is_out = np.zeros(m, dtype=bool)
        is_thin = np.zeros(m, dtype=bool)
        is_norm = np.zeros(m, dtype=bool)
        is_sys = np.zeros(m, dtype=bool)
        psib_list: list[np.ndarray | None] = [None] * m
        minnov_list: list[np.ndarray | None] = [None] * m

        # Fast path: precompute mean fails
        for k in range(m):
            xk = fails[k]
            p_sib = (fail_sum - xk) / float(m - 1)
            pv = p_sib[valid]
            lot_fr = float(pv.mean())
            xv = xk[valid]

            # Spatial correlation
            if xv.std() > 1e-6 and pv.std() > 1e-6:
                xc = xv - xv.mean()
                pc = pv - pv.mean()
                corr_sib = float((xc * pc).sum() / (np.sqrt((xc * xc).sum() * (pc * pc).sum()) + 1e-12))
            else:
                corr_sib = 0.0

            thr = min(0.35, lot_fr + 0.15)
            exc_raw = (xk > 0.5) & (p_sib < thr)
            max_exc_die = 0.0
            max_llr = 0.0
            max_elong = 1.0
            m_innov = np.zeros((96, 96), dtype=np.uint8)
            qual_any = False

            if exc_raw.any():
                el, ne = nd.label(exc_raw, structure=STRUCT8)
                if ne > 0:
                    esz = np.bincount(el.ravel())[1:]
                    max_exc_die = float(esz.max()) * die_scale
                    # Only inspect components with size_die >= 8.0 (fast skip!)
                    min_px = max(2, int(np.floor(8.0 / max(die_scale, 1e-6))))
                    big_ids = np.nonzero(esz >= min_px)[0]
                    for cid0 in big_ids:
                        size_die = float(esz[cid0]) * die_scale
                        if size_die < 10.0:
                            continue
                        cm = (el == (cid0 + 1))
                        sib_mean_c = float(p_sib[cm].mean())
                        sib_ratio_c = sib_mean_c / (lot_fr + 0.01)
                        if sib_ratio_c > 1.35:
                            continue
                        llr_c = float(np.sum(np.log((1.0 - p_sib[cm] + 0.02) / (p_sib[cm] + 0.02)))) * die_scale
                        if llr_c < 25.0:
                            continue
                        m_innov[cm] = 1
                        qual_any = True
                        if llr_c > max_llr:
                            max_llr = llr_c
                            max_elong = cc_elongation(cm)
                        elif size_die > max_exc_die:
                            pass

            p24 = downsample_psib_24(p_sib)
            m24 = downsample_mask_24_max(m_innov)
            psib_list[k] = p24
            minnov_list[k] = m24

            if qual_any and w_fr[k] > 0.01:
                is_out[k] = True
                if max_elong >= 3.0:
                    is_thin[k] = True
            elif max_exc_die <= 6.0 and int(m24.sum()) == 0 and corr_sib < 0.30 and w_blob[k] < 14.0:
                is_norm[k] = True

            if (not is_out[k]) and (w_fr[k] > 0.01) and (corr_sib >= 0.35 or w_blob[k] >= 20.0 or w_fr[k] >= 0.25):
                is_sys[k] = True

        n_scanned_lots += 1
        n_scanned_wafers += m
        n_out_total += int(is_out.sum())
        n_thin_total += int(is_thin.sum())
        n_sys_total += int(is_sys.sum())
        n_norm_total += int(is_norm.sum())

        # Stratum 1: Divergent hard-negative pair (min |fr[k] - fr[j]| within same lot)
        out_pos = np.nonzero(is_out)[0]
        norm_pos = np.nonzero(is_norm)[0]
        if len(out_pos) > 0 and len(norm_pos) > 0:
            norm_frs = w_fr[norm_pos]
            for kp in out_pos:
                diffs = np.abs(norm_frs - w_fr[kp])
                jp = int(norm_pos[int(np.argmin(diffs))])
                dfr = float(diffs.min())
                ai, bi = int(w_idx[kp]), int(w_idx[jp])
                rec = (ai, bi, dfr)
                if is_thin[kp]:
                    stratum1_thin.append(rec)
                else:
                    stratum1_other.append(rec)
                remember(ai, psib_list[kp], minnov_list[kp])
                remember(bi, psib_list[jp], minnov_list[jp])

        # Stratum 2: Systematic-coherent positive pairs (cap 4 per lot to diversify lots)
        sys_pos = np.nonzero(is_sys)[0]
        if len(sys_pos) >= 2:
            pick_s = sys_pos if len(sys_pos) <= 4 else rng.choice(sys_pos, size=4, replace=False)
            for kp in pick_s:
                others = sys_pos[sys_pos != kp]
                jp = int(rng.choice(others))
                ai, bi = int(w_idx[kp]), int(w_idx[jp])
                stratum2.append((ai, bi, float(abs(w_fr[kp] - w_fr[jp]))))
                remember(ai, psib_list[kp], minnov_list[kp])
                remember(bi, psib_list[jp], minnov_list[jp])

        # Stratum 3: Normal-coherent positive pairs (prefer distinct fr when possible; cap 3 per lot)
        if len(norm_pos) >= 2:
            norm_nz = norm_pos[w_fr[norm_pos] > 0.005]
            norm_em = norm_pos[w_fr[norm_pos] <= 0.005]
            if len(norm_nz) >= 2:
                pick_n = norm_nz if len(norm_nz) <= 2 else rng.choice(norm_nz, size=2, replace=False)
                for kp in pick_n:
                    others = norm_nz[norm_nz != kp]
                    # Pick sibling with larger |fr| diff among up to 5 random others to discourage fr-only pulling
                    cand = others if len(others) <= 5 else rng.choice(others, size=5, replace=False)
                    jp = int(cand[int(np.argmax(np.abs(w_fr[cand] - w_fr[kp])))])
                    ai, bi = int(w_idx[kp]), int(w_idx[jp])
                    stratum3_nz.append((ai, bi, float(abs(w_fr[kp] - w_fr[jp]))))
                    remember(ai, psib_list[kp], minnov_list[kp])
                    remember(bi, psib_list[jp], minnov_list[jp])
            if len(norm_em) >= 2 and rng.random() < 0.25:
                epair = rng.choice(norm_em, size=2, replace=False)
                ai, bi = int(w_idx[epair[0]]), int(w_idx[epair[1]])
                stratum3_empty.append((ai, bi, float(abs(w_fr[epair[0]] - w_fr[epair[1]]))))
                remember(ai, psib_list[epair[0]], minnov_list[epair[0]])
                remember(bi, psib_list[epair[1]], minnov_list[epair[1]])

        if step_i % 500 == 0 or step_i == len(sel_li):
            el_s = time.time() - t0
            eta = el_s * (len(sel_li) - step_i) / max(1, step_i)
            print(
                f"  [{step_i:5d}/{len(sel_li)}] {el_s:5.1f}s ETA {eta:5.1f}s | "
                f"S1_thin={len(stratum1_thin):,} S1_oth={len(stratum1_other):,} "
                f"S2={len(stratum2):,} S3_nz={len(stratum3_nz):,} S3_em={len(stratum3_empty):,} "
                f"peakRAM={peak()[0]:.2f}GB",
                flush=True,
            )
            # Early stop if memory gets tight
            if len(wafer_targets) > 450000:
                print("[build] target cache cap reached (450K wafers), stopping scan early", flush=True)
                break

    print(
        f"\n[build] RAW COUNTS: lots={n_scanned_lots:,} wafers={n_scanned_wafers:,} "
        f"out={n_out_total:,} (thin={n_thin_total:,}) sys={n_sys_total:,} norm={n_norm_total:,}",
        flush=True,
    )
    print(
        f"[build] UNIQUE PAIRS: S1_thin={len(stratum1_thin):,} S1_other={len(stratum1_other):,} "
        f"S1_total={len(stratum1_thin)+len(stratum1_other):,} S2={len(stratum2):,} "
        f"S3_nz={len(stratum3_nz):,} S3_empty={len(stratum3_empty):,}",
        flush=True,
    )

    min_s1_req = 20 if args.labeled_only_ctrl else 1000
    if len(stratum1_thin) + len(stratum1_other) < min_s1_req:
        raise RuntimeError(f"Too few Stratum 1 pairs: {len(stratum1_thin) + len(stratum1_other)} < {min_s1_req}")

    def sample_recs(recs: list, n_want: int) -> list:
        if len(recs) == 0 or n_want <= 0:
            return []
        rep = len(recs) < n_want
        chosen = rng.choice(len(recs), size=n_want, replace=rep)
        return [recs[int(i)] for i in chosen]

    n_s1_total = args.n_s1
    n_s1_thin = min(args.n_s1_thin, n_s1_total)
    if len(stratum1_thin) == 0:
        n_s1_thin = 0
    n_s1_other = n_s1_total - n_s1_thin
    if len(stratum1_other) == 0:
        n_s1_thin = n_s1_total
        n_s1_other = 0

    n_s2 = args.n_s2
    n_s3_total = args.n_s3
    n_s3_empty = min(args.n_s3_empty, len(stratum3_empty) if len(stratum3_empty) > 0 else 0, n_s3_total)
    n_s3_nz = n_s3_total - n_s3_empty

    sel_s1_thin = sample_recs(stratum1_thin, n_s1_thin)
    sel_s1_other = sample_recs(stratum1_other, n_s1_other)
    sel_s2 = sample_recs(stratum2, n_s2)
    sel_s3_nz = sample_recs(stratum3_nz, n_s3_nz)
    sel_s3_em = sample_recs(stratum3_empty, n_s3_empty)

    all_recs = (
        [(r[0], r[1], 1, r[2], 1) for r in sel_s1_thin]
        + [(r[0], r[1], 1, r[2], 0) for r in sel_s1_other]
        + [(r[0], r[1], 2, r[2], 0) for r in sel_s2]
        + [(r[0], r[1], 3, r[2], 0) for r in sel_s3_nz]
        + [(r[0], r[1], 3, r[2], 0) for r in sel_s3_em]
    )
    perm = rng.permutation(len(all_recs))
    N = len(all_recs)
    anchor_idx = np.empty(N, dtype=np.int32)
    pair_idx = np.empty(N, dtype=np.int32)
    pair_type = np.empty(N, dtype=np.uint8)
    anchor_is_thin = np.empty(N, dtype=np.uint8)
    anchor_psib = np.empty((N, 24, 24), dtype=np.uint8)
    anchor_minnov = np.empty((N, 24, 24), dtype=np.uint8)
    pair_psib = np.empty((N, 24, 24), dtype=np.uint8)
    pair_minnov = np.empty((N, 24, 24), dtype=np.uint8)
    dfr_all = np.empty(N, dtype=np.float32)

    for oi, ri in enumerate(perm):
        ai, bi, pt, dfr, is_th = all_recs[int(ri)]
        anchor_idx[oi] = ai
        pair_idx[oi] = bi
        pair_type[oi] = pt
        anchor_is_thin[oi] = is_th
        dfr_all[oi] = dfr
        ap, am = wafer_targets[ai]
        bp, bm = wafer_targets[bi]
        anchor_psib[oi] = ap
        anchor_minnov[oi] = am
        pair_psib[oi] = bp
        pair_minnov[oi] = bm

    wafer_targets.clear()
    # Extract packed 96x24 maps in sorted index order for fast sequential mmap reads
    anchor_packed = np.empty((N, 96, 24), dtype=np.uint8)
    pair_packed = np.empty((N, 96, 24), dtype=np.uint8)
    ord_a = np.argsort(anchor_idx)
    for st in range(0, N, 4096):
        sl = ord_a[st:st + 4096]
        anchor_packed[sl] = packed[anchor_idx[sl]]
    ord_b = np.argsort(pair_idx)
    for st in range(0, N, 4096):
        sl = ord_b[st:st + 4096]
        pair_packed[sl] = packed[pair_idx[sl]]

    os.makedirs(args.out_dir, exist_ok=True)
    pfx = os.path.join(args.out_dir, args.prefix)
    np.save(f"{pfx}_anchor_packed.npy", anchor_packed)
    np.save(f"{pfx}_pair_packed.npy", pair_packed)
    np.save(f"{pfx}_anchor_psib.npy", anchor_psib)
    np.save(f"{pfx}_anchor_minnov.npy", anchor_minnov)
    np.save(f"{pfx}_pair_psib.npy", pair_psib)
    np.save(f"{pfx}_pair_minnov.npy", pair_minnov)
    np.save(f"{pfx}_pair_type.npy", pair_type)
    np.save(f"{pfx}_anchor_is_thin.npy", anchor_is_thin)
    np.save(f"{pfx}_anchor_idx.npy", anchor_idx)
    np.save(f"{pfx}_pair_idx.npy", pair_idx)

    s1_dfr = dfr_all[pair_type == 1]
    s2_dfr = dfr_all[pair_type == 2]
    s3_dfr = dfr_all[pair_type == 3]
    meta = {
        "prefix": args.prefix,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "shuffle_lots": bool(args.shuffle_lots),
        "labeled_only_ctrl": bool(args.labeled_only_ctrl),
        "min_lot_size": args.min_lot_size,
        "lots_eligible": int(len(good_li)),
        "lots_scanned": int(n_scanned_lots),
        "wafers_scanned": int(n_scanned_wafers),
        "unique_pairs": {
            "S1_thin": len(stratum1_thin),
            "S1_other": len(stratum1_other),
            "S2": len(stratum2),
            "S3_nz": len(stratum3_nz),
            "S3_empty": len(stratum3_empty),
        },
        "sampled_pairs": {
            "N": int(N),
            "S1_thin": len(sel_s1_thin),
            "S1_other": len(sel_s1_other),
            "S2": len(sel_s2),
            "S3_nz": len(sel_s3_nz),
            "S3_empty": len(sel_s3_em),
        },
        "mean_abs_dfr": {
            "S1_divergent": round(float(s1_dfr.mean()), 5) if len(s1_dfr) else None,
            "S1_median": round(float(np.median(s1_dfr)), 5) if len(s1_dfr) else None,
            "S2_sys_pos": round(float(s2_dfr.mean()), 5) if len(s2_dfr) else None,
            "S3_norm_pos": round(float(s3_dfr.mean()), 5) if len(s3_dfr) else None,
        },
        "anchor_minnov_pos_frac": round(float((anchor_minnov.sum(axis=(1, 2)) > 0).mean()), 4),
        "pair_minnov_pos_frac": round(float((pair_minnov.sum(axis=(1, 2)) > 0).mean()), 4),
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
    p.add_argument("--prefix", default="lotfact_100k_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--min_lot_size", type=int, default=8)
    p.add_argument("--max_lots", type=int, default=15000)
    p.add_argument("--n_s1", type=int, default=45000)
    p.add_argument("--n_s1_thin", type=int, default=20000)
    p.add_argument("--n_s2", type=int, default=35000)
    p.add_argument("--n_s3", type=int, default=20000)
    p.add_argument("--n_s3_empty", type=int, default=3000)
    p.add_argument("--shuffle_lots", action="store_true")
    p.add_argument("--labeled_only_ctrl", action="store_true")
    p.add_argument("--ram_cap_gb", type=float, default=3.5)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
