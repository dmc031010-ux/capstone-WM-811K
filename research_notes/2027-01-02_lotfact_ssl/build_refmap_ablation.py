"""Build unbiased 100K single-wafer dataset for Step 1: Self vs Prod vs Lot ablation.

Strictly unlabeled intact lots (m >= 8), excluding ALL lots containing any val_idx or test_idx wafer (split_seed=0),
with an explicit 0% lot-overlap assertion.
Uniformly random 100,000 wafers -> ZERO Prod/Lot sample-selection bias leaked into Self!

Outputs in --out_dir:
  {prefix}_packed.npy     (N, 96, 24) uint8
  {prefix}_masks.npy      (N, 3, 24, 24) uint8   [0=Self, 1=Prod, 2=Lot]
  {prefix}_thin.npy       (N, 3) uint8           [0=Self, 1=Prod, 2=Lot]
  {prefix}_wafer_idx.npy  (N,) int32
  {prefix}_meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
for _p in (HERE, PEAKMEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_hlotfact_data import (
    BLOB,
    CACHE,
    DEFAULT_OUT,
    DIES,
    FAIL_RATIO,
    LOT,
    V_LUT,
    build_product_stats,
    compute_excess_cc,
    downsample_max_24,
    get_majority_shape_wafers,
    get_splits,
    group_lots,
    radial12_fallback,
)

try:
    from peakmem import cap, peak
except Exception:
    def cap(_gb):
        return None
    def peak():
        return (0.0, 0.0)


def build(args):
    cap(args.ram_cap_gb)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)

    labels = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
    lot = np.load(LOT)
    fr = np.load(FAIL_RATIO)
    shapes = np.load(DIES)
    packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")

    train_idx, val_idx, test_idx = get_splits(labels, split_seed=args.split_seed)
    if args.labeled_only_ctrl:
        rng_sub = np.random.default_rng(args.seed)
        lab_list = []
        for c in range(9):
            ix = rng_sub.permutation(train_idx[labels[train_idx] == c])
            lab_list.append(ix[:max(1, int(round(0.05 * len(ix))))])
        lab_idx = np.concatenate(lab_list)
        print(f"[refmap] --labeled_only_ctrl ENABLED (0 unlabeled wafers, Self-only): N_unique={len(lab_idx):,}", flush=True)
        # Compute Self mask once per unique labeled wafer, then sample args.n_total rows with replacement
        u_len = len(lab_idx)
        u_masks = np.zeros((u_len, 3, 24, 24), dtype=np.uint8)
        u_thin = np.zeros((u_len, 3), dtype=np.uint8)
        ord_u = np.argsort(lab_idx)
        u_packed = np.empty((u_len, 96, 24), dtype=np.uint8)
        for st in range(0, u_len, 2048):
            sl = ord_u[st:st + 2048]
            u_packed[sl] = packed[lab_idx[sl]]
        for ui in range(u_len):
            gidx = int(lab_idx[ui])
            wmap = V_LUT[u_packed[ui]].reshape(96, 96)
            n_valid = max(1, int((wmap > 0).sum()))
            xk = (wmap == 2).astype(np.float32)
            fk = float(fr[gidx])
            die_scale = float(shapes[gidx, 2]) / float(n_valid)
            p_self = np.full((96, 96), fk, dtype=np.float32)
            m_self, _, th_self, _, _ = compute_excess_cc(xk, p_self, fk, die_scale, fk, allow_rescue=False)
            u_masks[ui, 0] = downsample_max_24(m_self)
            u_thin[ui, 0] = int(th_self)
        chosen = rng.choice(u_len, size=args.n_total, replace=True)
        perm = rng.permutation(args.n_total)
        chosen = chosen[perm]
        packed_out = u_packed[chosen]
        masks = u_masks[chosen]
        thin = u_thin[chosen]
        sel_w = lab_idx[chosen].astype(np.int32)
        os.makedirs(args.out_dir, exist_ok=True)
        pfx = os.path.join(args.out_dir, args.prefix)
        np.save(f"{pfx}_packed.npy", packed_out)
        np.save(f"{pfx}_masks.npy", masks)
        np.save(f"{pfx}_thin.npy", thin)
        np.save(f"{pfx}_wafer_idx.npy", sel_w)
        pos = (u_masks[:, 0].sum(axis=(1, 2)) > 0)
        meta = {
            "prefix": args.prefix, "seed": args.seed, "split_seed": args.split_seed,
            "labeled_only_ctrl": True, "N_unique": int(u_len), "N": int(args.n_total),
            "unique_self_pos_count": int(pos.sum()), "unique_self_pos_frac": round(float(pos.mean()), 4),
            "unique_self_thin_count": int(u_thin[:, 0].sum()), "unique_self_thin_frac": round(float(u_thin[:, 0].mean()), 4),
            "elapsed_sec": round(time.time() - t0, 1), "peak_ram_gb": round(peak()[0], 3),
        }
        with open(f"{pfx}_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        print("\n[refmap LF0] DONE!", json.dumps(meta, indent=2), flush=True)
        return

    vt_lots = np.unique(lot[np.concatenate([val_idx, test_idx])])
    allowed_mask = (labels < 0) & (~np.isin(lot, vt_lots))
    allowed_idx = np.nonzero(allowed_mask)[0]
    lot_work = lot[allowed_idx]

    sorted_idx, starts, counts, good_li = group_lots(allowed_idx, lot_work, args.min_lot_size)
    print(f"[refmap] eligible strictly-unlabeled lots (m>={args.min_lot_size}): {len(good_li):,}", flush=True)

    # Pass 1: Product baseline stats + collect all eligible (wafer_idx, li) for unbiased uniform random sampling
    prod_sum, prod_cnt = build_product_stats(sorted_idx, starts, counts, good_li, shapes, packed, args.min_lot_size, t0, "pass1")

    all_w, all_li = [], []
    for li in good_li:
        s, c = int(starts[li]), int(counts[li])
        w_idx, _ = get_majority_shape_wafers(sorted_idx[s:s + c], shapes, args.min_lot_size)
        if w_idx is None:
            continue
        all_w.append(w_idx.astype(np.int32))
        all_li.append(np.full(len(w_idx), int(li), dtype=np.int32))
    all_w = np.concatenate(all_w)
    all_li = np.concatenate(all_li)
    print(f"[refmap] total eligible wafers={len(all_w):,}", flush=True)

    # Explicit 0% Val/Test lot-overlap assertion!
    overlap = int(np.isin(lot[all_w], vt_lots).sum())
    assert overlap == 0, f"Val/Test lot leakage detected: {overlap}"
    assert int((labels[all_w] >= 0).sum()) == 0, "Labeled wafer leaked into unlabeled pool!"
    print("[refmap] ASSERT PASS: 0% overlap with Val/Test lots and 0 labeled wafers.", flush=True)

    N = min(args.n_total, len(all_w))
    chosen = rng.choice(len(all_w), size=N, replace=False)
    sel_w = all_w[chosen]
    sel_li = all_li[chosen]
    perm = rng.permutation(N)
    sel_w = sel_w[perm]
    sel_li = sel_li[perm]

    pos_map = {int(wi): oi for oi, wi in enumerate(sel_w)}
    need_lots = sorted(set(sel_li.tolist()))
    print(f"[refmap] sampled N={N:,} uniform random wafers across {len(need_lots):,} lots", flush=True)

    masks = np.empty((N, 3, 24, 24), dtype=np.uint8)
    thin = np.empty((N, 3), dtype=np.uint8)
    filled = 0

    for step_i, li in enumerate(need_lots, start=1):
        s, c = int(starts[li]), int(counts[li])
        w_idx, main_sh = get_majority_shape_wafers(sorted_idx[s:s + c], shapes, args.min_lot_size)
        if w_idx is None:
            continue
        m = len(w_idx)
        maps = V_LUT[np.array(packed[w_idx], copy=True)].reshape(m, 96, 96)
        valid = maps[0] > 0
        n_valid = max(1, int(valid.sum()))
        fails = (maps == 2).astype(np.float32)
        fail_sum = fails.sum(axis=0)
        dies_val = float(shapes[w_idx[0], 2])
        die_scale = dies_val / float(n_valid)
        w_fr = fr[w_idx].astype(np.float32)

        p_other_cnt = prod_cnt[main_sh] - m
        if p_other_cnt >= 8:
            p_prod = (prod_sum[main_sh] - fail_sum) / float(p_other_cnt)
        else:
            p_prod = radial12_fallback(fail_sum / float(m), valid)
        prod_fr = float(p_prod[valid].mean())

        for k in range(m):
            gidx = int(w_idx[k])
            oi = pos_map.get(gidx)
            if oi is None:
                continue
            xk = fails[k]
            fk = float(w_fr[k])

            # 0: Self (constant wafer fail_ratio, ZERO group info)
            p_self = np.full((96, 96), fk, dtype=np.float32)
            m_self, _, th_self, _, _ = compute_excess_cc(xk, p_self, fk, die_scale, fk, allow_rescue=False)

            # 1: Prod (out-of-lot product baseline)
            m_prod, _, th_prod, _, _ = compute_excess_cc(xk, p_prod, prod_fr, die_scale, fk, allow_rescue=False)

            # 2: Lot (leave-one-out sibling baseline)
            p_lot = (fail_sum - xk) / float(m - 1)
            lot_fr = float(p_lot[valid].mean())
            m_lot, _, th_lot, _, _ = compute_excess_cc(xk, p_lot, lot_fr, die_scale, fk, allow_rescue=False)

            masks[oi, 0] = downsample_max_24(m_self)
            masks[oi, 1] = downsample_max_24(m_prod)
            masks[oi, 2] = downsample_max_24(m_lot)
            thin[oi, 0] = int(th_self)
            thin[oi, 1] = int(th_prod)
            thin[oi, 2] = int(th_lot)
            filled += 1

        if step_i % 5000 == 0 or step_i == len(need_lots):
            print(f"  [pass2] {step_i:5d}/{len(need_lots)} filled={filled:,}/{N:,} {time.time()-t0:5.1f}s peak={peak()[0]:.2f}GB", flush=True)

    assert filled == N, f"Fill mismatch: {filled} != {N}"
    prod_sum.clear()
    prod_cnt.clear()
    pos_map.clear()

    packed_out = np.empty((N, 96, 24), dtype=np.uint8)
    ord_w = np.argsort(sel_w)
    for st in range(0, N, 4096):
        sl = ord_w[st:st + 4096]
        packed_out[sl] = packed[sel_w[sl]]

    os.makedirs(args.out_dir, exist_ok=True)
    pfx = os.path.join(args.out_dir, args.prefix)
    np.save(f"{pfx}_packed.npy", packed_out)
    np.save(f"{pfx}_masks.npy", masks)
    np.save(f"{pfx}_thin.npy", thin)
    np.save(f"{pfx}_wafer_idx.npy", sel_w)

    arm_stats = {}
    for i, name in enumerate(("self", "prod", "lot")):
        pos = (masks[:, i].sum(axis=(1, 2)) > 0)
        arm_stats[name] = {
            "pos_count": int(pos.sum()),
            "pos_frac": round(float(pos.mean()), 4),
            "thin_count": int(thin[:, i].sum()),
            "thin_frac": round(float(thin[:, i].mean()), 4),
            "mean_pos_cells_when_pos": round(float(masks[pos, i].sum(axis=(1, 2)).mean()), 2) if pos.any() else 0.0,
        }

    meta = {
        "prefix": args.prefix,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "N": int(N),
        "lots_covered": int(len(need_lots)),
        "vt_lot_overlap": 0,
        "arm_stats": arm_stats,
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_ram_gb": round(peak()[0], 3),
        "peak_commit_gb": round(peak()[1], 3),
    }
    with open(f"{pfx}_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("\n[refmap] DONE!", json.dumps(meta, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--prefix", default="refmap_100k_s0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=0)
    p.add_argument("--min_lot_size", type=int, default=8)
    p.add_argument("--n_total", type=int, default=100000)
    p.add_argument("--labeled_only_ctrl", action="store_true")
    p.add_argument("--ram_cap_gb", type=float, default=3.0)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
