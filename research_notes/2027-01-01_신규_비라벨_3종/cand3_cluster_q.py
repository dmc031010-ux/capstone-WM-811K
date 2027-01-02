"""Candidate 3 Gate 1: K6 Cluster Survivor Validator (CPU only, 0 CU).

Tests whether aggregating unlabeled 2nd-stage survivor ratio q(C_m) over
100 unsupervised KMeans clusters (fit on y5_s0 top-20% blob pool) covers
enough clusters/Scratches and physically separates defect clusters from
none-majority clusters without using any labels to compute q.
"""
import json
import os
import sys
import time
import warnings

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
from scipy import ndimage as nd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
sys.path[:0] = [ROOT, PEAKMEM_DIR]

from peakmem import cap, peak
from wafer.data import CLASSES, unpack2bit
from wafer.models import build_model, to_input

CACHE = r"F:\umm_export\umm_models\wafer_cache"
DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
FAIL_RATIO = r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy"
LOT = os.path.join(ROOT, "results", "lot_recurrence", "wm811k_lot.npy")
BLOB = os.path.join(CACHE, "ver3", "largest_blob.npy")
UNL_SCRATCH = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\a199de6b93e9ff9ec5f0b0b7a8aa726b\unl"
R1_CKPT = os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", "seed0", "diegrid_similar_die_wmr131k_rzp_e50.pt")
OUT_JSON = os.path.join(ROOT, "results", "novel_unlabeled_v1", "cand3_cluster_q.json")

F_SCALE = 0.885
N_CLUSTERS = 100
N_SPLITS = 5
V = np.array([[(b >> q) & 3 for q in (0, 2, 4, 6)] for b in range(256)], np.uint8)
GAUSS_K = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2).astype(np.float32)
GAUSS_K /= GAUSS_K.sum()


def smooth_batch(x, h, w):
    """Exact equivalent of k6d.py Gaussian smooth (sd=1.5, constant mode)."""
    z = x.reshape(-1, h, w).astype(np.float32, copy=False)
    z = nd.convolve1d(z, GAUSS_K, axis=1, mode="constant", cval=0.0)
    z = nd.convolve1d(z, GAUSS_K, axis=2, mode="constant", cval=0.0)
    return z.reshape(len(x), -1)


def est_q(c):
    """Return (R1, R2, q) from 16-entry K6d accumulator vector."""
    if c is None or len(c) != 16:
        return np.nan, np.nan, np.nan
    eps = 1e-9
    num_a = (c[0] + eps) / (c[1] + eps)
    den_a = (c[2] + eps) / (c[3] + eps)
    sb_num_a = (c[4] + eps) / (c[5] + eps)
    sb_den_a = (c[6] + eps) / (c[7] + eps)
    num_b = (c[8] + eps) / (c[9] + eps)
    den_b = (c[10] + eps) / (c[11] + eps)
    sb_num_b = (c[12] + eps) / (c[13] + eps)
    sb_den_b = (c[14] + eps) / (c[15] + eps)
    a_log = np.log(num_a / den_a) - np.log(sb_num_a / sb_den_a)
    b_log = np.log(num_b / den_b) - np.log(sb_num_b / sb_den_b)
    if not np.isfinite(a_log) or not np.isfinite(b_log) or abs(a_log) < 1e-6:
        return float(np.exp(a_log)) if np.isfinite(a_log) else np.nan, float(np.exp(b_log)) if np.isfinite(b_log) else np.nan, np.nan
    return float(np.exp(a_log)), float(np.exp(b_log)), float(b_log / (F_SCALE * a_log))


def run_u9_downstream(Us, u_lab, E_s, e_lab, i_top, km_labels, q_arr, estimable_mask):
    """Downstream U9 cold-start check (only executed if Gate 1 conditions 1 & 2 pass)."""
    w_eval = np.where(e_lab == 8, (u_lab == 8).sum() / (u_lab != 8).sum() * (e_lab != 8).sum() / (e_lab == 8).sum(), 1.0)

    def f1_macro(pred):
        cm = np.zeros((9, 9))
        np.add.at(cm, (e_lab, pred), w_eval)
        f = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1) + 1e-9)
        return float(100.0 * f.mean()), float(100.0 * f[6])

    est_q_vals = q_arr[estimable_mask]
    q_med = float(np.nanmedian(est_q_vals))
    # Filter out bottom half of estimable clusters by q (keep non-estimable & top-half estimable)
    drop_clusters = set(np.flatnonzero(estimable_mask & np.isfinite(q_arr) & (q_arr < q_med)).tolist())
    keep_top_mask = ~np.isin(km_labels, list(drop_clusters))
    i_keep = i_top[keep_top_mask]

    res = {"q_cutoff_median": q_med, "dropped_clusters": len(drop_clusters), "kept_wafers": int(len(i_keep)), "total_top20": int(len(i_top))}
    for K in (10, 20, 30):
        base_v, filt_v = [], []
        for r in range(6):
            for name, idx_pool, store in (("base", i_top, base_v), ("q_filt", i_keep, filt_v)):
                km_k = KMeans(K, n_init=1, random_state=r, max_iter=40).fit(Us[idx_pool])
                med = km_k.transform(Us[idx_pool]).argmin(0)
                t = np.full(len(u_lab), 8)
                t[idx_pool] = u_lab[idx_pool[med]][km_k.labels_]
                pred = LogisticRegression(C=1.0, max_iter=100).fit(Us, t).predict(E_s)
                store.append(f1_macro(pred))
        res[str(K)] = {
            "base_macro": float(np.mean([x[0] for x in base_v])),
            "base_scr": float(np.mean([x[1] for x in base_v])),
            "filt_macro": float(np.mean([x[0] for x in filt_v])),
            "filt_scr": float(np.mean([x[1] for x in filt_v])),
            "diff_macro": float(np.mean([x[0] for x in filt_v]) - np.mean([x[0] for x in base_v])),
        }
    return res


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    cap(4.0)
    rng = np.random.default_rng(0)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    y = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
    shapes = np.load(DIES)
    fr = np.load(FAIL_RATIO)
    lot = np.load(LOT)
    blob = np.load(BLOB)
    packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")

    # 1. Reconstruct unique 1st -> 2nd stage pairs exactly as s10_gate.py
    O = np.concatenate([np.load(os.path.join(UNL_SCRATCH, f"s10_{i}.npy")) for i in range(12)])
    a_all, b_all = O[:, 0].astype(int), O[:, 1].astype(int)
    gap = lot[b_all] - lot[a_all]
    k = (O[:, 4] / np.maximum(O[:, 2], 1) >= 0.98) & (gap > 0)
    O, a_all, b_all, gap = O[k], a_all[k], b_all[k], gap[k]
    o = np.lexsort((gap, a_all))
    O, a_all, b_all = O[o], a_all[o], b_all[o]
    u = np.r_[True, a_all[1:] != a_all[:-1]]
    O, a_all, b_all = O[u], a_all[u], b_all[u]
    nw = O[:, 3] - O[:, 4]
    k = (nw >= 1) & (fr[b_all] < 0.5) & (shapes[a_all, 0] <= 96) & (shapes[a_all, 1] <= 96)
    a_all, b_all = a_all[k], b_all[k]

    is_unl = y[a_all] < 0
    a_u, b_u = a_all[is_unl], b_all[is_unl]
    a_l, b_l = a_all[~is_unl], b_all[~is_unl]
    print(f"2-stage pairs: total={len(a_all)} unlabeled={len(a_u)} labeled={len(a_l)} "
          f"unl_blob14={int((blob[a_u] >= 14).sum())} ({time.time() - t0:.1f}s)", flush=True)
    lab_counts = {CLASSES[c]: int((y[a_l] == c).sum()) for c in range(9)}
    print(f"labeled 2-stage sanity counts: {lab_counts}", flush=True)

    # 2. Load y5_s0 pool & fit 100 KMeans clusters on top-20% blob pool
    z = np.load(os.path.join(UNL_SCRATCH, "y5_s0.npz"))
    U_feat, Ui, E_feat, Ei = z["U"], z["Ui"], z["E"], z["Ei"]
    yb = np.load(os.path.join(UNL_SCRATCH, "y5_blob.npy"))
    N = len(Ui)
    i_top = np.flatnonzero((yb + np.random.default_rng(0).random(N) * 0.5).argsort().argsort() / N >= 0.8)
    mu, sd = U_feat.mean(0), U_feat.std(0) + 1e-6
    Us = ((U_feat - mu) / sd).astype(np.float32)
    Es = ((E_feat - mu) / sd).astype(np.float32)
    u_lab, e_lab = y[Ui], y[Ei]
    print(f"y5_s0 loaded: top20={len(i_top)}, defect_frac_top20={(u_lab[i_top] != 8).mean():.3f}, "
          f"scratch_top20={(u_lab[i_top] == 6).sum()}", flush=True)

    km = KMeans(n_clusters=N_CLUSTERS, n_init=3, random_state=0, max_iter=60).fit(Us[i_top])
    top_labels = km.labels_

    # 3. Extract R1 features for unlabeled 2-stage wafers with blob >= 14
    t_ext = time.time()
    target_mask = blob[a_u] >= 14
    target_pos = np.flatnonzero(target_mask)
    target_idx = a_u[target_pos]

    model = build_model("wmr131k_rzp", 9)
    model.fc = torch.nn.Identity()
    ckpt = torch.load(R1_CKPT, map_location="cpu", weights_only=True)
    res_ld = model.load_state_dict(ckpt, strict=False)
    print(f"R1 loaded: missing={res_ld.missing_keys} unexpected={res_ld.unexpected_keys} "
          f"peakRAM/commit={peak()[0]:.2f}/{peak()[1]:.2f}GB", flush=True)
    assert not res_ld.missing_keys, f"Missing keys: {res_ld.missing_keys}"
    model.eval()

    feats = np.empty((len(target_idx), 36), dtype=np.float32)
    with torch.inference_mode():
        for st in range(0, len(target_idx), 64):
            batch_i = target_idx[st:st + 64]
            x = to_input(unpack2bit(torch.from_numpy(np.array(packed[batch_i], copy=True))))
            feats[st:st + 64] = model(x).numpy()
    feats_s = ((feats - mu) / sd).astype(np.float32)
    target_cluster = km.predict(feats_s)
    del model, feats, feats_s
    print(f"Extracted & assigned {len(target_idx)} unlabeled blob>=14 2-stage wafers in {time.time() - t_ext:.1f}s "
          f"(peak RAM {peak()[0]:.2f} GB)", flush=True)

    # Map local unlabeled pair index -> assigned cluster (-1 if not blob>=14)
    pair_cluster = np.full(len(a_u), -1, dtype=np.int32)
    pair_cluster[target_pos] = target_cluster

    # 4. Group ALL unlabeled 2-stage pairs by (lot[a], lot[b], h, w) so siblings match k6d.py
    t_q = time.time()
    la, lb = lot[a_u].astype(np.int64), lot[b_u].astype(np.int64)
    hh, ww = shapes[a_u, 0].astype(np.int64), shapes[a_u, 1].astype(np.int64)
    keys = (((la * 100000) + lb) * 100 + hh) * 100 + ww
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    a_s, b_s, cl_s = a_u[order], b_u[order], pair_cluster[order]
    h_s, w_s = hh[order], ww[order]
    uniq_k, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)

    acc_c = np.zeros((N_CLUSTERS, 16), dtype=np.float64)
    n_2stage = np.zeros(N_CLUSTERS, dtype=np.int64)
    lots_per_c = [set() for _ in range(N_CLUSTERS)]
    n_lots_used = 0
    n_wafers_scored = 0

    for g_idx in range(len(uniq_k)):
        cnt = counts[g_idx]
        if cnt < 5:  # need at least 1 target + 4 siblings
            continue
        st = starts[g_idx]
        cl_g = cl_s[st:st + cnt]
        tgt_local = np.flatnonzero(cl_g >= 0)
        if len(tgt_local) == 0:
            continue
        h, w = int(h_s[st]), int(w_s[st])
        ra = a_s[st:st + cnt]
        rb = b_s[st:st + cnt]
        ri = ((np.arange(h) + 0.5) * 96 / h).astype(int)
        ci = ((np.arange(w) + 0.5) * 96 / w).astype(int)
        raw_a = V[np.asarray(packed[ra])].reshape(-1, 96, 96)[:, ri][:, :, ci]
        raw_b = V[np.asarray(packed[rb])].reshape(-1, 96, 96)[:, ri][:, :, ci]
        die = (raw_a[0] > 0).reshape(-1)
        A = (raw_a == 2).reshape(cnt, -1).astype(np.float32)
        B = (raw_b == 2).reshape(cnt, -1).astype(np.float32)
        new = ((B > 0.5) & (A < 0.5)).astype(np.float32)
        al = 1.0 - A

        # Sum across all lot siblings; subtract self per target wafer (exact & O(cnt))
        sum_A = A.sum(0)
        sum_new = new.sum(0)
        sum_al = al.sum(0)
        bl = (np.arange(h)[:, None] // 2 * 1000 + np.arange(w)[None] // 2).reshape(-1)
        u_bl = np.unique(bl)
        n_sb = cnt - 1
        lot_key_val = int(uniq_k[g_idx] // 10000)

        # Precompute split masks for this lot
        split_masks = []
        for _ in range(N_SPLITS):
            pick = np.isin(bl, u_bl[rng.random(len(u_bl)) < 0.5])
            e = pick & die
            q = (~pick) & die
            n_q = int(q.sum())
            if n_q < 2:
                continue
            split_masks.append((e, q, max(6, n_q // 10), n_q))
        if not split_masks:
            continue

        n_lots_used += 1
        for i in tgt_local:
            cm_id = int(cl_g[i])
            Ai = A[i]
            newi = new[i]
            ali = al[i]
            sb_A = sum_A - Ai
            sb_new = sum_new - newi
            sb_al = sum_al - ali

            c_vec = np.zeros(16, dtype=np.float64)
            for e, q, n_top, n_q in split_masks:
                den = smooth_batch(np.stack([Ai * e, e.astype(np.float32)]), h, w)
                m = np.where(q, den[0] / np.maximum(den[1], 1e-3), -1.0) + rng.random(h * w) * 1e-6
                o_idx = np.argsort(-m)[:n_q]
                t_idx, z_idx = o_idx[:n_top], o_idx[n_top:]
                n_z = len(z_idx)
                c_vec[0] += Ai[t_idx].sum()
                c_vec[1] += n_top
                c_vec[2] += Ai[z_idx].sum()
                c_vec[3] += n_z
                c_vec[4] += sb_A[t_idx].sum()
                c_vec[5] += n_top * n_sb
                c_vec[6] += sb_A[z_idx].sum()
                c_vec[7] += n_z * n_sb
                c_vec[8] += newi[t_idx].sum()
                c_vec[9] += ali[t_idx].sum()
                c_vec[10] += newi[z_idx].sum()
                c_vec[11] += ali[z_idx].sum()
                c_vec[12] += sb_new[t_idx].sum()
                c_vec[13] += sb_al[t_idx].sum()
                c_vec[14] += sb_new[z_idx].sum()
                c_vec[15] += sb_al[z_idx].sum()
            acc_c[cm_id] += c_vec / len(split_masks)
            n_2stage[cm_id] += 1
            lots_per_c[cm_id].add(lot_key_val)
            n_wafers_scored += 1

    print(f"Survivor scoring done: lots_used={n_lots_used} wafers_scored={n_wafers_scored} "
          f"elapsed={time.time() - t_q:.1f}s peakRAM={peak()[0]:.2f}GB", flush=True)

    # 5. Aggregate per-cluster stats (reveal y5_s0 labels ONLY here for evaluation)
    rows = []
    q_arr = np.full(N_CLUSTERS, np.nan)
    new_pat = np.zeros(N_CLUSTERS)
    def_frac = np.full(N_CLUSTERS, np.nan)
    scr_cnt = np.zeros(N_CLUSTERS, dtype=np.int64)
    mean_blob_ev = np.full(N_CLUSTERS, np.nan)
    mean_fr_ev = np.full(N_CLUSTERS, np.nan)
    n_eval = np.zeros(N_CLUSTERS, dtype=np.int64)

    for m in range(N_CLUSTERS):
        ev_m = np.flatnonzero(top_labels == m)
        n_eval[m] = len(ev_m)
        if len(ev_m) > 0:
            ev_y = u_lab[i_top[ev_m]]
            def_frac[m] = float((ev_y != 8).mean())
            scr_cnt[m] = int((ev_y == 6).sum())
            mean_blob_ev[m] = float(yb[i_top[ev_m]].mean())
            mean_fr_ev[m] = float(fr[Ui[i_top[ev_m]]].mean())
        r1, r2, qv = est_q(acc_c[m]) if n_2stage[m] > 0 else (np.nan, np.nan, np.nan)
        q_arr[m] = qv
        new_pat[m] = float(acc_c[m, 8])
        rows.append({
            "cluster": m,
            "n_eval": int(n_eval[m]),
            "defect_frac": None if np.isnan(def_frac[m]) else round(float(def_frac[m]), 4),
            "scratch_cnt": int(scr_cnt[m]),
            "mean_blob": None if np.isnan(mean_blob_ev[m]) else round(float(mean_blob_ev[m]), 2),
            "mean_fr": None if np.isnan(mean_fr_ev[m]) else round(float(mean_fr_ev[m]), 4),
            "n_2stage": int(n_2stage[m]),
            "n_lots": int(len(lots_per_c[m])),
            "new_pat_fails": round(float(new_pat[m]), 2),
            "R1": None if np.isnan(r1) else round(float(r1), 4),
            "R2": None if np.isnan(r2) else round(float(r2), 4),
            "q": None if np.isnan(qv) else round(float(qv), 4),
        })

    estimable = (n_2stage >= 10) & (new_pat >= 30.0) & np.isfinite(q_arr) & (n_eval > 0)
    scr_mask = scr_cnt >= 3
    cov_all = float(estimable.sum() / N_CLUSTERS)
    cov_scr = float((estimable & scr_mask).sum() / max(int(scr_mask.sum()), 1))

    est_idx = np.flatnonzero(estimable)
    y_bin = (def_frac[est_idx] >= 0.5).astype(int)
    q_est = q_arr[est_idx]
    df_est = def_frac[est_idx]
    mb_est = mean_blob_ev[est_idx]
    mfr_est = mean_fr_ev[est_idx]

    stats = {
        "n_estimable": int(estimable.sum()),
        "cov_all": cov_all,
        "n_scratch_clusters": int(scr_mask.sum()),
        "n_scratch_estimable": int((estimable & scr_mask).sum()),
        "cov_scratch": cov_scr,
        "n_defect_est": int(y_bin.sum()),
        "n_none_est": int((y_bin == 0).sum()),
    }
    if len(np.unique(y_bin)) == 2:
        auc_q = float(roc_auc_score(y_bin, q_est))
        boot = []
        for _ in range(1000):
            bi = rng.integers(0, len(est_idx), len(est_idx))
            if len(np.unique(y_bin[bi])) == 2:
                boot.append(roc_auc_score(y_bin[bi], q_est[bi]))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        sp_q = float(spearmanr(q_est, df_est).statistic)
        stats.update({
            "auroc_q": auc_q,
            "auroc_q_ci95": [float(lo), float(hi)],
            "spearman_q": sp_q,
            "auroc_blob": float(roc_auc_score(y_bin, mb_est)),
            "spearman_blob": float(spearmanr(mb_est, df_est).statistic),
            "auroc_fr": float(roc_auc_score(y_bin, mfr_est)),
            "spearman_fr": float(spearmanr(mfr_est, df_est).statistic),
        })
    else:
        lo = hi = sp_q = auc_q = np.nan
        stats.update({"auroc_q": None, "auroc_q_ci95": None, "spearman_q": None})

    # Bonus diagnostic: Scratch-rich vs none-majority clusters
    scr_rich = estimable & (scr_cnt >= 3) & (def_frac >= 0.5)
    none_maj = estimable & (def_frac < 0.5)
    _, _, q_scr_agg = est_q(acc_c[scr_rich].sum(0)) if scr_rich.any() else (np.nan, np.nan, np.nan)
    _, _, q_none_agg = est_q(acc_c[none_maj].sum(0)) if none_maj.any() else (np.nan, np.nan, np.nan)
    stats["bonus_scratch_rich"] = {
        "n_clusters": int(scr_rich.sum()),
        "median_q": None if not scr_rich.any() else float(np.nanmedian(q_arr[scr_rich])),
        "agg_q": None if np.isnan(q_scr_agg) else float(q_scr_agg),
    }
    stats["bonus_none_majority"] = {
        "n_clusters": int(none_maj.sum()),
        "median_q": None if not none_maj.any() else float(np.nanmedian(q_arr[none_maj])),
        "agg_q": None if np.isnan(q_none_agg) else float(q_none_agg),
    }

    cond1 = (cov_all >= 0.50) and (cov_scr >= 0.50)
    cond2 = (
        stats.get("auroc_q") is not None
        and stats["auroc_q"] >= 0.70
        and stats["auroc_q_ci95"][0] > 0.55
        and stats["spearman_q"] >= 0.35
    )
    stats["cond1_coverage_pass"] = bool(cond1)
    stats["cond2_separation_pass"] = bool(cond2)

    downstream = None
    cond3 = None
    if cond1 and cond2:
        print("Conditions 1 & 2 PASSED -> running downstream U9 check...", flush=True)
        downstream = run_u9_downstream(Us, u_lab, Es, e_lab, i_top, top_labels, q_arr, estimable)
        cond3 = (downstream["10"]["diff_macro"] >= 2.0) and (downstream["20"]["diff_macro"] >= 2.0)
        stats["cond3_downstream_pass"] = bool(cond3)
    else:
        stats["cond3_downstream_pass"] = False

    verdict = "PASS" if (cond1 and cond2 and bool(cond3)) else "FAIL"
    out = {
        "verdict": verdict,
        "runtime_sec": round(time.time() - t0, 1),
        "peak_ram_gb": round(peak()[0], 3),
        "peak_commit_gb": round(peak()[1], 3),
        "lots_used": n_lots_used,
        "wafers_scored": n_wafers_scored,
        "labeled_2stage_sanity": lab_counts,
        "stats": stats,
        "downstream": downstream,
        "clusters": rows,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    print("\n=== CANDIDATE 3 GATE 1 SUMMARY ===", flush=True)
    print(f"Coverage: all={stats['n_estimable']}/100 ({cov_all:.1%}), "
          f"scratch={stats['n_scratch_estimable']}/{stats['n_scratch_clusters']} ({cov_scr:.1%}) "
          f"-> cond1={cond1}", flush=True)
    print(f"Estimable split: defect={stats['n_defect_est']} none={stats['n_none_est']}", flush=True)
    if stats.get("auroc_q") is not None:
        print(f"q:    AUROC={stats['auroc_q']:.4f} CI95={np.round(stats['auroc_q_ci95'], 4).tolist()} "
              f"Spearman={stats['spearman_q']:.4f} -> cond2={cond2}", flush=True)
        print(f"blob: AUROC={stats['auroc_blob']:.4f} Spearman={stats['spearman_blob']:.4f}", flush=True)
        print(f"fr:   AUROC={stats['auroc_fr']:.4f} Spearman={stats['spearman_fr']:.4f}", flush=True)
    print(f"Bonus Scratch-rich: {stats['bonus_scratch_rich']}", flush=True)
    print(f"Bonus none-majority: {stats['bonus_none_majority']}", flush=True)
    if downstream is not None:
        print(f"Downstream U9: {downstream}", flush=True)
    print(f"VERDICT: {verdict} | time={out['runtime_sec']}s | peakRAM={out['peak_ram_gb']}GB | saved={OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
