"""Track A CPU-only 5-Axis Boundary Autopsy on Held-Out Train Wafers (Val/Test 100% untouched).

Dissects WHY ctrl_geom achieved HardAUC=0.6135 on wmr131k_rzp_diegrid_best.pt boundary wafers
(p_defect in [0.1, 0.9], ~1,621 wafers x 3 seeds) and measures which topological failure mode
actually lifts HardAUC:
  0. ctrl_geom decomposition: fail_rate, log_max_comp, aspect_ratio individually & combined
  a. 1-die gap bridging (2-hop / 5x5 connectivity merge gain)
  b. Edge-rim noise suppression (connected components with r <= 0.82 interior mask)
  c. Component dominance spectrum (|C1|/(|C2|+1), |C1|/total_fail, n_comp)
  d. 1D filament thinness (2x2 core fraction) + TopoSpan-ST (4-axis forward-DAG pointer jumping)
  e. CC-DIAL local-global tensor contraction A = tr(Sigma * J) / (tr(Sigma)*tr(J) + eps)
  f. Combined topological ceiling (a+b+c+d+e+ctrl)

Strictly CPU-only (zero GPU contention with Track B). Run ONLY when FreeRAM_GB >= 4.0 GB
(per AGENTS.md Section 5).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)

from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
STRUCT_8 = np.ones((3, 3), dtype=np.int32)
STRUCT_5X5 = np.ones((5, 5), dtype=np.int32)


def auroc_np(y_true, scores):
    order = np.argsort(scores)
    y = y_true[order]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc_np(y_true, scores):
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = y.sum()
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * y).sum() / n_pos)


def fp_at_recall(y_true, scores, target_recall):
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0
    need_tp = max(1, int(math.ceil(target_recall * n_pos)))
    tp = np.cumsum(y)
    idx = min(int(np.searchsorted(tp, need_tp)), len(y) - 1)
    return int((1 - y[: idx + 1]).sum())


def fit_eval_logreg_2fold_cpu(X, y, fold_ids):
    oof = np.zeros(len(y), dtype=np.float64)
    for f in (0, 1):
        tr = fold_ids != f
        va = fold_ids == f
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32))
        ytr = torch.from_numpy(y[tr].astype(np.float32))
        Xva = torch.from_numpy(((X[va] - mu) / sd).astype(np.float32))
        w = torch.zeros(Xtr.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(Xtr @ w + b, ytr) + 1e-3 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            oof[va] = (Xva @ w + b).numpy()
    return oof


def _topospan_st_48(fail_bool):
    """Exact discrete forward-DAG pointer jumping (K=6 -> 64 hops) on 48x48 bool mask."""
    H, W = fail_bool.shape
    N = H * W
    ys, xs = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    coords = np.stack([ys.ravel(), xs.ravel()], axis=1)  # (N, 2)
    flat_f = fail_bool.ravel()
    if flat_f.sum() < 2:
        return 0.0, 0.0, 0.0

    # 4 D4-closed axes -> 8 strictly forward half-space cones in 3x3
    cones = [
        # (dy, dx) strictly forward neighbors for +axis and -axis
        ([(0, 1), (-1, 1), (1, 1)], [(0, -1), (-1, -1), (1, -1)]),       # 0 deg (E/W)
        ([(1, 0), (1, -1), (1, 1)], [(-1, 0), (-1, -1), (-1, 1)]),       # 90 deg (S/N)
        ([(1, 1), (1, 0), (0, 1)], [(-1, -1), (-1, 0), (0, -1)]),        # 45 deg (SE/NW)
        ([(1, -1), (1, 0), (0, -1)], [(-1, 1), (-1, 0), (0, 1)]),        # 135 deg (SW/NE)
    ]
    idx_grid = np.arange(N, dtype=np.int32).reshape(H, W)

    def run_dir(nbrs):
        ptr = np.arange(N, dtype=np.int32)
        # Prefer center-aligned neighbor first (deterministic ST argmax tie-break)
        for dy, dx in reversed(nbrs):
            y0, y1 = max(0, -dy), min(H, H - dy)
            x0, x1 = max(0, -dx), min(W, W - dx)
            src = fail_bool[y0:y1, x0:x1] & fail_bool[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            dst_idx = idx_grid[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
            src_idx = idx_grid[y0:y1, x0:x1]
            ptr[src_idx[src]] = dst_idx[src]
        for _ in range(6):
            ptr = ptr[ptr]
        return coords[ptr]  # (N, 2)

    spans = []
    for pos_n, neg_n in cones:
        c_pos = run_dir(pos_n)
        c_neg = run_dir(neg_n)
        d = np.linalg.norm(c_pos - c_neg, axis=1)
        spans.append(d[flat_f])
    S = np.stack(spans, axis=1)  # (n_fail, 4)
    S_sorted = np.sort(S, axis=1)[:, ::-1]
    l_max = float(S_sorted[:, 0].max())
    best_i = int(np.argmax(S_sorted[:, 0]))
    l_min = float(S_sorted[best_i, 3])
    elong = float(l_max / (l_min + 0.04))
    return l_max, l_min, math.log1p(elong)


def extract_5axis_features_one(x96_u8, yy48, xx48, rr48):
    """Extract all 5 diagnostic axes on one 96x96 wafer map (values in {0,1,2})."""
    fail96 = (x96_u8 == 2).astype(np.float32)
    valid96 = (x96_u8 > 0).astype(np.float32)
    fail_rate = float(fail96.sum() / (valid96.sum() + 1e-6))

    # 48x48 max-pooled fail mask (exact match with probe_novel_10_gpu.py)
    fail48 = fail96.reshape(48, 2, 48, 2).max(axis=(1, 3)) > 0.5
    tot_f48 = int(fail48.sum())

    # Exact 8-CC
    lab, n_comp = ndimage.label(fail48, structure=STRUCT_8)
    if n_comp == 0:
        return np.zeros(17, dtype=np.float64)

    counts = np.bincount(lab.ravel())[1:]
    order = np.argsort(-counts)
    c1 = int(counts[order[0]])
    c2 = int(counts[order[1]]) if len(order) > 1 else 0
    k1 = int(order[0]) + 1
    mask1 = (lab == k1)

    # PCA covariance of largest component
    ys = yy48[mask1]
    xs = xx48[mask1]
    if c1 >= 3:
        yc = ys - ys.mean()
        xc = xs - xs.mean()
        syy = float((yc * yc).mean())
        sxx = float((xc * xc).mean())
        syx = float((yc * xc).mean())
        tr = syy + sxx
        disc = math.sqrt(max(0.0, (syy - sxx) ** 2 + 4.0 * syx * syx))
        l1 = max(1e-6, 0.5 * (tr + disc))
        l2 = max(1e-6, 0.5 * (tr - disc))
        aspect = min(30.0, math.sqrt(l1 / l2))
        # Radial alignment
        my, mx = float(ys.mean()), float(xs.mean())
        r2 = my * my + mx * mx
        rad_align = (my * my * syy + 2.0 * my * mx * syx + mx * mx * sxx) / (r2 * tr + 1e-6)
    else:
        syy = sxx = syx = tr = 0.0
        aspect = 1.0
        rad_align = 0.5

    # (a) 1-die gap bridging (1-step 3x3 dilation merges 1-die gaps, then count original fails per merged comp)
    dil = ndimage.binary_dilation(fail48, structure=STRUCT_8)
    lab_g, n_g = ndimage.label(dil, structure=STRUCT_8)
    if n_g > 0:
        g_counts = np.bincount(lab_g[fail48])
        c1_gap = int(g_counts[1:].max()) if len(g_counts) > 1 else c1
    else:
        c1_gap = c1
    gap_gain = math.log1p(c1_gap) - math.log1p(c1)

    # (b) Rim suppression (r <= 0.82)
    fail_norim = fail48 & (rr48 <= 0.82)
    lab_nr, n_nr = ndimage.label(fail_norim, structure=STRUCT_8)
    if n_nr > 0:
        nr_counts = np.bincount(lab_nr.ravel())[1:]
        c1_nr = int(nr_counts.max())
        k1_nr = int(np.argmax(nr_counts)) + 1
        m_nr = (lab_nr == k1_nr)
        if c1_nr >= 3:
            yc2 = yy48[m_nr] - yy48[m_nr].mean()
            xc2 = xx48[m_nr] - xx48[m_nr].mean()
            syy2, sxx2, syx2 = float((yc2 * yc2).mean()), float((xc2 * xc2).mean()), float((yc2 * xc2).mean())
            tr2 = syy2 + sxx2
            d2 = math.sqrt(max(0.0, (syy2 - sxx2) ** 2 + 4.0 * syx2 * syx2))
            asp_nr = min(30.0, math.sqrt(max(1e-6, 0.5 * (tr2 + d2)) / max(1e-6, 0.5 * (tr2 - d2))))
        else:
            asp_nr = 1.0
    else:
        c1_nr = 0
        asp_nr = 1.0
    rim_drop = float(c1 - c1_nr) / float(c1 + 1)

    # (c) Component dominance spectrum
    dom_gap = math.log((c1 + 1.0) / (c2 + 1.0))
    dom_frac = float(c1) / float(tot_f48 + 1e-6)
    log_ncomp = math.log1p(n_comp)

    # (d) 1D thinness (2x2 core fraction inside C1) + TopoSpan-ST
    f_m1 = mask1.astype(np.int32)
    core2 = (f_m1[:-1, :-1] & f_m1[:-1, 1:] & f_m1[1:, :-1] & f_m1[1:, 1:]).sum()
    core_frac = float(core2) / float(c1 + 1e-6)
    ts_lmax, ts_lmin, ts_elong = _topospan_st_48(fail48)

    # (e) CC-DIAL local-global gradient-inertia contraction A = tr(Sigma * J) / (tr(Sigma)*tr(J)+eps)
    f_flt = fail48.astype(np.float64)
    gy = np.zeros_like(f_flt)
    gx = np.zeros_like(f_flt)
    gy[1:-1, :] = 0.5 * (f_flt[2:, :] - f_flt[:-2, :])
    gx[:, 1:-1] = 0.5 * (f_flt[:, 2:] - f_flt[:, :-2])
    jyy = float((gy[mask1] ** 2).mean())
    jxx = float((gx[mask1] ** 2).mean())
    jyx = float((gy[mask1] * gx[mask1]).mean())
    tr_j = jyy + jxx
    align_a = (syy * jyy + sxx * jxx + 2.0 * syx * jyx) / (tr * tr_j + 1e-6)

    return np.array([
        fail_rate,                # 0: ctrl_fail_rate
        math.log1p(c1),           # 1: ctrl_log_max_comp
        math.log1p(aspect),       # 2: ctrl_aspect
        math.log1p(c1_gap),       # 3: a_log_c1_gap
        gap_gain,                 # 4: a_gap_gain
        math.log1p(c1_nr),        # 5: b_log_c1_norim
        math.log1p(asp_nr),       # 6: b_asp_norim
        rim_drop,                 # 7: b_rim_drop
        dom_gap,                  # 8: c_dom_gap
        dom_frac,                 # 9: c_dom_frac
        log_ncomp,                # 10: c_log_ncomp
        core_frac,                # 11: d_core_frac
        ts_lmax,                  # 12: d_topospan_lmax
        ts_lmin,                  # 13: d_topospan_lmin
        ts_elong,                 # 14: d_topospan_elong
        align_a,                  # 15: e_ccdial_align
        rad_align,                # 16: e_rad_align
    ], dtype=np.float64)


GROUPS = {
    "0a_fail_rate_only": [0],
    "0b_max_comp_only": [1],
    "0c_aspect_only": [2],
    "0_ctrl_geom": [0, 1, 2],
    "a_gap_bridge": [0, 1, 2, 3, 4],
    "b_rim_suppress": [0, 1, 2, 5, 6, 7],
    "c_dom_spectrum": [0, 1, 2, 8, 9, 10],
    "d1_thinness_core": [0, 1, 2, 11],
    "d2_topospan_st_only": [12, 13, 14],
    "d3_ctrl_plus_topospan": [0, 1, 2, 12, 13, 14],
    "e_ccdial_align": [0, 1, 2, 15, 16],
    "f_ALL_5AXES_CEILING": list(range(17)),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--ckpt_root", default=r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid")
    p.add_argument("--out_dir", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--n_none", type=int, default=15000)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cpu")
    ds = WM811K(args.cache, size=96, split_seed=0)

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
    eval_y = ds.labels[eval_idx]
    fold_ids = np.array([hashlib.md5(ds.packed[i].tobytes()).digest()[0] & 1 for i in eval_idx], dtype=np.int64)
    print(f"[autopsy-cpu] pool={len(eval_idx)} (defects={len(defect_idx)}, none={len(none_sub)})", flush=True)

    # Step 1: Extract 17 features once on CPU
    t1 = time.time()
    y48 = np.linspace(-1.0, 1.0, 48)
    yy48, xx48 = np.meshgrid(y48, y48, indexing="ij")
    rr48 = np.sqrt(yy48 * yy48 + xx48 * xx48)
    F_all = np.zeros((len(eval_idx), 17), dtype=np.float64)
    for k, idx in enumerate(eval_idx):
        x96 = ds.fetch(np.array([idx]), device)[0, 0].numpy().astype(np.uint8)
        F_all[k] = extract_5axis_features_one(x96, yy48, xx48, rr48)
    F_all = np.nan_to_num(F_all, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"[autopsy-cpu] extracted 17 features in {time.time()-t1:.1f}s", flush=True)

    # Step 2: Evaluate on 3 seeds of wmr131k_rzp_diegrid_best.pt (CPU inference)
    per_seed = {}
    for s in (0, 1, 2):
        ckpt = os.path.join(args.ckpt_root, f"seed{s}", "wmr131k_rzp_diegrid_best.pt")
        model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert len(missing) == 0 and len(unexpected) == 0
        model.eval()

        lg_list = []
        with torch.no_grad():
            for i in range(0, len(eval_idx), 256):
                x_in = wm.to_input(ds.fetch(eval_idx[i : i + 256], device))
                lg_list.append(model(x_in).numpy())
        cnn_logits = np.concatenate(lg_list, axis=0).astype(np.float64)

        y_any = (eval_y != NONE_IDX).astype(np.int64)
        sc_mask = (eval_y == NONE_IDX) | (eval_y == SCRATCH_IDX)
        y_sc = (eval_y[sc_mask] == SCRATCH_IDX).astype(np.int64)
        fold_sc = fold_ids[sc_mask]
        cnn_sc = cnn_logits[sc_mask]
        base_sc_rec = float(((cnn_logits.argmax(axis=1)[sc_mask] == SCRATCH_IDX) & (y_sc == 1)).sum() / max(1, y_sc.sum()))

        probs = np.exp(cnn_logits - cnn_logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        p_def = 1.0 - probs[:, NONE_IDX]
        hard_mask = (p_def >= 0.10) & (p_def <= 0.90)

        oof_any_b = fit_eval_logreg_2fold_cpu(cnn_logits, y_any, fold_ids)
        oof_sc_b = fit_eval_logreg_2fold_cpu(cnn_sc, y_sc, fold_sc)
        res = {
            "BASE_CNN_ONLY": {
                "any_auprc": auprc_np(y_any, oof_any_b),
                "any_fp_r95": fp_at_recall(y_any, oof_any_b, 0.95),
                "sc_auprc": auprc_np(y_sc, oof_sc_b),
                "sc_fp_matched": fp_at_recall(y_sc, oof_sc_b, base_sc_rec),
                "n_hard": int(hard_mask.sum()),
            }
        }
        for gname, cols in GROUPS.items():
            Fg = F_all[:, cols]
            oof_any = fit_eval_logreg_2fold_cpu(np.concatenate([cnn_logits, Fg], axis=1), y_any, fold_ids)
            oof_sc = fit_eval_logreg_2fold_cpu(np.concatenate([cnn_sc, Fg[sc_mask]], axis=1), y_sc, fold_sc)
            oof_st = fit_eval_logreg_2fold_cpu(Fg, y_any, fold_ids)
            res[gname] = {
                "any_auprc": auprc_np(y_any, oof_any),
                "any_fp_r95": fp_at_recall(y_any, oof_any, 0.95),
                "sc_auprc": auprc_np(y_sc, oof_sc),
                "sc_fp_matched": fp_at_recall(y_sc, oof_sc, base_sc_rec),
                "stand_auc": auroc_np(y_any, oof_st),
                "hard_auc": auroc_np(y_any[hard_mask], oof_st[hard_mask]),
            }
        per_seed[f"seed{s}"] = res
        print(f"[seed{s}] done (n_hard={int(hard_mask.sum())})", flush=True)

    summary = {}
    for gname in ["BASE_CNN_ONLY"] + list(GROUPS.keys()):
        summary[gname] = {}
        for k in per_seed["seed0"][gname]:
            vals = [per_seed[f"seed{s}"][gname][k] for s in (0, 1, 2)]
            summary[gname][k + "_mean"] = float(np.mean(vals))
            if gname != "BASE_CNN_ONLY" and k in per_seed["seed0"]["BASE_CNN_ONLY"]:
                bvals = [per_seed[f"seed{s}"]["BASE_CNN_ONLY"][k] for s in (0, 1, 2)]
                summary[gname][k + "_delta"] = float(np.mean([v - bv for v, bv in zip(vals, bvals)]))

    out_path = os.path.join(args.out_dir, "autopsy_boundary_5axis_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": time.time() - t0, "summary": summary, "per_seed": per_seed}, f, indent=2)

    print(f"\n=== 5-AXIS BOUNDARY AUTOPSY (3-seed mean, elapsed={time.time()-t0:.1f}s) ===")
    print(f"{'Group':24s} | {'HardAUC':7s} | {'StandAUC':8s} | {'AnyFP95':7s} {'dFP95':7s} | {'ScFP':6s} {'dScFP':7s}")
    b = summary["BASE_CNN_ONLY"]
    print(f"{'BASE_CNN_ONLY':24s} | {'---':>7s} | {'---':>8s} | {b['any_fp_r95_mean']:7.1f} {'---':>7s} | {b['sc_fp_matched_mean']:6.1f} {'---':>7s}")
    for gname in GROUPS:
        r = summary[gname]
        print(f"{gname:24s} | {r['hard_auc_mean']:7.4f} | {r['stand_auc_mean']:8.4f} | "
              f"{r['any_fp_r95_mean']:7.1f} {r['any_fp_r95_delta']:+7.1f} | "
              f"{r['sc_fp_matched_mean']:6.1f} {r['sc_fp_matched_delta']:+7.1f}")


if __name__ == "__main__":
    main()
