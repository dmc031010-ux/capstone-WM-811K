"""Zero-Training Forensic Autopsy of the Official WM-811K (-23.6%p) Drop.

Decomposes WHY models achieving ~0.955 Macro F1 on Official Val (8,153) collapse to
~0.718 on Official Test (118,595) across 7 orthogonal axes using ONLY saved checkpoints
and cached data (ZERO new training):

  Axis 0: Per-class Recall/Precision/F1/AUROC/AUPRC, Bayes Prior-Shift Correction,
          Oracle 9-Bias Ceiling, Supervised-vs-KD comparison, Cross-Arch Error Agreement.
  Axis 1: Exact Duplicates & GPU C4-Invariant Near-Duplicate Twins (OffTrain <-> OffTest
          vs OffTrain_sub <-> OffVal) -> direct label-standard disagreement test.
  Axis 2: Seen vs Unseen Product Decomposition + Exact Product-Matched OffVal vs OffTest
          + Top-20 largest OffTest products.
  Axis 3: Full 172,950-wafer GPU Morphology + CC Morphology + Morphology-Matched Recall +
          Joint (Exact Product, Morphology Bin) Label-Boundary Shift P(defect | prod, bin).
  Axis 4: Product-Prior Shortcut Reversal (P_train(c | prod) vs P_test(c | prod)
          correlated with FAR, Recall, and low-FR none logit shift).
  Axis 5: Row-Index / Temporal Era & Contiguous Block Structure (idx < 639,663 vs
          [639,663..791,476] vs > 791,476).
  Axis 6: Held-Out Random-Split Ceiling (R_test ∩ OffTrain vs R_test ∩ OffTest, strictly
          held-out from BOTH random and official models -> separates intrinsic OffTest
          difficulty/noise from Train->Test shift).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_dp_kd_resnet18 import build_resnet18_1ch
from scripts.run_dp_kd_v2 import OFFICIAL_SPLIT_PATH, make_official_split
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, cache_paths, unpack2bit

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NONE_IDX = CLASSES.index("none")
SCRATCH_IDX = CLASSES.index("Scratch")


def make_random_split(labels: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        n_va = int(round(0.1 * len(idx)))
        tr.append(idx[:n_tr])
        va.append(idx[n_tr : n_tr + n_va])
        te.append(idx[n_tr + n_va :])
    return np.concatenate(tr), np.concatenate(va), np.concatenate(te)


@torch.no_grad()
def predict_logits_probs(model, packed_sub: np.ndarray, device: torch.device, bs: int = 512):
    model.eval()
    n = len(packed_sub)
    logits = np.empty((n, NUM_CLASSES), dtype=np.float32)
    probs = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        p = torch.from_numpy(np.array(packed_sub[i : i + bs], copy=True)).to(device, non_blocking=True)
        x = wm.to_input(unpack2bit(p))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x).float()
        logits[i : i + bs] = lg.cpu().numpy()
        probs[i : i + bs] = F.softmax(lg, dim=1).cpu().numpy()
    return logits, probs


def load_wmr131k(ckpt_path: str, device: torch.device):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def load_r18(ckpt_path: str, device: torch.device):
    m = build_resnet18_1ch("scratch").to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    m.load_state_dict(sd, strict=True)
    m.eval()
    return m


def per_class_detailed(y_true: np.ndarray, probs: np.ndarray, preds: np.ndarray = None, compute_auc: bool = True) -> dict:
    if preds is None:
        preds = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, preds, labels=list(range(NUM_CLASSES)))
    f1s = f1_score(y_true, preds, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    present = [c for c in range(NUM_CLASSES) if cm[c].sum() > 0]
    per_cls = {}
    aurocs, auprcs = [], []
    for c, name in enumerate(CLASSES):
        sup = int(cm[c].sum())
        pred_cnt = int(cm[:, c].sum())
        tp = int(cm[c, c])
        rec = tp / sup if sup > 0 else float("nan")
        prec = tp / pred_cnt if pred_cnt > 0 else float("nan")
        d_to_n = int(cm[c, NONE_IDX]) if c != NONE_IDX else 0
        n_to_d = int(cm[NONE_IDX, c]) if c != NONE_IDX else 0
        entry = {
            "support": sup,
            "pred_cnt": pred_cnt,
            "tp": tp,
            "recall": round(float(rec), 4) if sup > 0 else None,
            "precision": round(float(prec), 4) if pred_cnt > 0 else None,
            "f1": round(float(f1s[c]), 4),
            "to_none": d_to_n,
            "from_none": n_to_d,
        }
        if compute_auc and sup > 0 and sup < len(y_true):
            yb = (y_true == c).astype(np.int32)
            auc = float(roc_auc_score(yb, probs[:, c]))
            ap = float(average_precision_score(yb, probs[:, c]))
            entry["auroc"] = round(auc, 4)
            entry["auprc"] = round(ap, 4)
            aurocs.append(auc)
            auprcs.append(ap)
        per_cls[name] = entry

    def_mask = y_true != NONE_IDX
    pred_def = preds != NONE_IDX
    d_to_n_tot = int((def_mask & (~pred_def)).sum())
    n_to_d_tot = int(((~def_mask) & pred_def).sum())
    d_to_d_tot = int((def_mask & pred_def & (y_true != preds)).sum())
    d_correct = int((def_mask & (y_true == preds)).sum())
    macro_9 = float(np.mean(f1s))
    macro_present = float(np.mean([f1s[c] for c in present])) if present else 0.0
    macro_def8 = float(np.mean(f1s[:8]))
    return {
        "n": int(len(y_true)),
        "n_defects": int(def_mask.sum()),
        "defect_rate": round(float(def_mask.mean()), 5),
        "macro_f1": round(macro_9, 4),
        "macro_f1_present": round(macro_present, 4),
        "macro_f1_def8": round(macro_def8, 4),
        "mean_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "mean_auprc": round(float(np.mean(auprcs)), 4) if auprcs else None,
        "d_correct": d_correct,
        "d_to_n": d_to_n_tot,
        "d_to_d": d_to_d_tot,
        "n_to_d": n_to_d_tot,
        "per_class": per_cls,
        "confusion": cm.tolist(),
    }


def reweight_confusion_macro_f1(cm_src: np.ndarray, target_counts: np.ndarray) -> dict:
    """Reweight rows of cm_src so each true class has exact support target_counts."""
    cm = np.asarray(cm_src, dtype=np.float64)
    src_sup = cm.sum(axis=1)
    row_norm = np.divide(cm, np.maximum(src_sup[:, None], 1.0))
    cm_rw = row_norm * np.asarray(target_counts, dtype=np.float64)[:, None]
    f1s = {}
    for c, name in enumerate(CLASSES):
        tp = cm_rw[c, c]
        p_sum = cm_rw[:, c].sum()
        t_sum = cm_rw[c, :].sum()
        denom = p_sum + t_sum
        f1s[name] = round(float(2.0 * tp / denom) if denom > 0 else 0.0, 4)
    return {"macro_f1": round(float(np.mean(list(f1s.values()))), 4), "per_class_f1": f1s}


def fast_macro_f1(y_true: np.ndarray, preds: np.ndarray) -> float:
    cm = np.bincount(y_true * NUM_CLASSES + preds, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
    return float(f1.mean())


def optimize_logit_biases_oracle(logits: np.ndarray, y_true: np.ndarray, init_bias: np.ndarray = None) -> tuple:
    """Coordinate ascent on 9 scalar logit biases directly on target split (tight calibration ceiling)."""
    b = np.zeros(NUM_CLASSES, dtype=np.float64) if init_bias is None else np.array(init_bias, dtype=np.float64)
    y_i = y_true.astype(np.int64)
    best_f1 = fast_macro_f1(y_i, (logits + b).argmax(axis=1))
    for grid in [np.linspace(-3.5, 3.5, 29), np.linspace(-0.8, 0.8, 17), np.linspace(-0.2, 0.2, 9)]:
        for _ in range(2):
            improved = False
            for c in range(NUM_CLASSES):
                base_c = b[c]
                best_c = base_c
                cur_z = logits + b
                others = np.delete(cur_z, c, axis=1)
                other_max = others.max(axis=1)
                other_arg = others.argmax(axis=1)
                other_arg = np.where(other_arg >= c, other_arg + 1, other_arg)
                zc = logits[:, c]
                for delta in grid:
                    cand_c = base_c + delta if len(grid) < 25 else delta
                    preds = np.where(zc + cand_c > other_max, c, other_arg)
                    f1 = fast_macro_f1(y_i, preds)
                    if f1 > best_f1 + 1e-6:
                        best_f1 = f1
                        best_c = cand_c
                        improved = True
                b[c] = best_c
            b -= b[NONE_IDX]
            if not improved:
                break
    return b, best_f1


@torch.no_grad()
def compute_gpu_morphology(packed_all: np.ndarray, dies_all: np.ndarray, device: torch.device, bs: int = 1024) -> dict:
    """Compute exact spatial clustering & radial morphology for ALL labeled wafers on GPU in <1s."""
    n = len(packed_all)
    k3 = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
    k3[0, 0, 1, 1] = 0.0
    k5 = torch.ones((1, 1, 5, 5), device=device, dtype=torch.float32)
    k5[0, 0, 2, 2] = 0.0

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, 96, device=device),
        torch.linspace(-1.0, 1.0, 96, device=device),
        indexing="ij",
    )
    rr = torch.sqrt(xx * xx + yy * yy)[None, None]  # (1,1,96,96)
    m_center = (rr <= 0.35).float()
    m_mid = ((rr > 0.35) & (rr < 0.80)).float()
    m_edge = (rr >= 0.80).float()

    n_valid = np.empty(n, dtype=np.int32)
    n_fail = np.empty(n, dtype=np.int32)
    fr_96 = np.empty(n, dtype=np.float32)
    dens3_mean = np.empty(n, dtype=np.float32)
    dens5_mean = np.empty(n, dtype=np.float32)
    dens5_max = np.empty(n, dtype=np.float32)
    dens5_p90 = np.empty(n, dtype=np.float32)
    edge_fr = np.empty(n, dtype=np.float32)
    center_fr = np.empty(n, dtype=np.float32)
    mid_fr = np.empty(n, dtype=np.float32)

    for i in range(0, n, bs):
        p = torch.from_numpy(np.array(packed_all[i : i + bs], copy=True)).to(device, non_blocking=True)
        raw = unpack2bit(p)  # (B, 1, 96, 96) in {0, 1, 2}
        valid = (raw > 0.5).float()
        fail = (raw > 1.5).float()
        nv = valid.sum(dim=(1, 2, 3))
        nf = fail.sum(dim=(1, 2, 3))

        c3 = F.conv2d(fail, k3, padding=1) * fail
        c5 = F.conv2d(fail, k5, padding=2) * fail

        nf_safe = nf.clamp_min(1.0)
        d3_m = c3.sum(dim=(1, 2, 3)) / nf_safe
        d5_m = c5.sum(dim=(1, 2, 3)) / nf_safe
        d5_mx = c5.amax(dim=(1, 2, 3))

        # Approximate p90 among fail pixels cleanly via top-k or sorting per batch? Just compute p90 on CPU only if needed;
        # actually exact high-cluster fraction: frac of fail pixels having >= 6 neighbors in 5x5!
        d5_hi = ((c5 >= 6.0) & (fail > 0.5)).float().sum(dim=(1, 2, 3)) / nf_safe

        e_v = (valid * m_edge).sum(dim=(1, 2, 3)).clamp_min(1.0)
        c_v = (valid * m_center).sum(dim=(1, 2, 3)).clamp_min(1.0)
        m_v = (valid * m_mid).sum(dim=(1, 2, 3)).clamp_min(1.0)
        e_f = (fail * m_edge).sum(dim=(1, 2, 3)) / e_v
        c_f = (fail * m_center).sum(dim=(1, 2, 3)) / c_v
        m_f = (fail * m_mid).sum(dim=(1, 2, 3)) / m_v

        sl = slice(i, i + len(p))
        n_valid[sl] = nv.cpu().numpy().astype(np.int32)
        n_fail[sl] = nf.cpu().numpy().astype(np.int32)
        fr_96[sl] = (nf / nv.clamp_min(1.0)).cpu().numpy()
        dens3_mean[sl] = d3_m.cpu().numpy()
        dens5_mean[sl] = d5_m.cpu().numpy()
        dens5_max[sl] = d5_mx.cpu().numpy()
        dens5_p90[sl] = d5_hi.cpu().numpy()
        edge_fr[sl] = e_f.cpu().numpy()
        center_fr[sl] = c_f.cpu().numpy()
        mid_fr[sl] = m_f.cpu().numpy()

    return {
        "n_valid_px": n_valid,
        "n_fail_px": n_fail,
        "fr_96": fr_96,
        "n_fail_native_est": np.round(fr_96 * dies_all.astype(np.float32)).astype(np.int32),
        "dens3_mean": dens3_mean,
        "dens5_mean": dens5_mean,
        "dens5_max": dens5_max,
        "dens5_hi6_frac": dens5_p90,
        "edge_fr": edge_fr,
        "center_fr": center_fr,
        "mid_fr": mid_fr,
    }


def compute_cc_features(packed_sub: np.ndarray) -> dict:
    """Extract 8-connected component features on 96x96 fail maps for a subset of wafers."""
    n = len(packed_sub)
    max_cc_area = np.zeros(n, dtype=np.int32)
    max_cc_frac = np.zeros(n, dtype=np.float32)
    n_cc_ge4 = np.zeros(n, dtype=np.int32)
    max_cc_elong = np.ones(n, dtype=np.float32)
    max_cc_mean_r = np.zeros(n, dtype=np.float32)

    struct = np.ones((3, 3), dtype=np.int32)
    yy_g, xx_g = np.meshgrid(np.linspace(-1.0, 1.0, 96), np.linspace(-1.0, 1.0, 96), indexing="ij")
    rr_g = np.sqrt(xx_g * xx_g + yy_g * yy_g)

    # Unpack in chunks on CPU
    for i in range(0, n, 1024):
        p = packed_sub[i : i + 1024]
        parts = [(p >> s) & 3 for s in (0, 2, 4, 6)]
        raw = np.stack(parts, axis=-1).reshape(len(p), 96, 96)
        fails = raw == 2
        for j in range(len(p)):
            idx = i + j
            fm = fails[j]
            nf = int(fm.sum())
            if nf == 0:
                continue
            lbl, ncc = cc_label(fm, structure=struct)
            if ncc == 0:
                continue
            counts = np.bincount(lbl.ravel())[1:]
            best_id = int(np.argmax(counts)) + 1
            best_area = int(counts[best_id - 1])
            max_cc_area[idx] = best_area
            max_cc_frac[idx] = best_area / float(nf)
            n_cc_ge4[idx] = int((counts >= 4).sum())
            ys, xs = np.nonzero(lbl == best_id)
            max_cc_mean_r[idx] = float(rr_g[ys, xs].mean())
            if best_area >= 3:
                pts = np.stack([ys.astype(np.float64), xs.astype(np.float64)], axis=1)
                pts -= pts.mean(axis=0, keepdims=True)
                cov = (pts.T @ pts) / best_area
                ev = np.linalg.eigvalsh(cov)
                max_cc_elong[idx] = float(np.sqrt((max(ev[1], 0.0) + 0.5) / (max(ev[0], 0.0) + 0.5)))
    return {
        "max_cc_area": max_cc_area,
        "max_cc_frac": max_cc_frac,
        "n_cc_ge4": n_cc_ge4,
        "max_cc_elong": max_cc_elong,
        "max_cc_mean_r": max_cc_mean_r,
    }


@torch.no_grad()
def find_c4_twins_gpu(
    packed_lab: np.ndarray,
    hwd_lab: np.ndarray,
    labels_lab: np.ndarray,
    n_fail_lab: np.ndarray,
    ref_local_idx: np.ndarray,
    qry_local_idx: np.ndarray,
    device: torch.device,
    min_fail: int = 10,
    max_qry_none_per_prod: int = 250,
    seed: int = 0,
) -> dict:
    """For every query wafer (n_fail >= min_fail), find its exact max C4-invariant 96x96 fail-IoU
    nearest neighbor inside ref_local_idx sharing the EXACT SAME (h, w, dies) product."""
    rng = np.random.default_rng(seed)

    # Group ref & qry by (h, w, dies) tuple
    ref_by_p = defaultdict(list)
    for li in ref_local_idx:
        if n_fail_lab[li] >= min_fail:
            ref_by_p[tuple(hwd_lab[li])].append(int(li))

    qry_by_p = defaultdict(list)
    for li in qry_local_idx:
        if n_fail_lab[li] >= min_fail:
            p = tuple(hwd_lab[li])
            if p in ref_by_p:
                qry_by_p[p].append(int(li))

    q_indices = []
    twin_indices = []
    twin_ious = []

    for prod, q_list in qry_by_p.items():
        r_list = ref_by_p[prod]
        q_arr = np.array(q_list, dtype=np.int32)
        # Keep ALL defects in q_arr, subsample none per product if huge
        q_def = q_arr[labels_lab[q_arr] != NONE_IDX]
        q_non = q_arr[labels_lab[q_arr] == NONE_IDX]
        if len(q_non) > max_qry_none_per_prod:
            q_non = rng.choice(q_non, size=max_qry_none_per_prod, replace=False)
        q_use = np.concatenate([q_def, q_non])
        if len(q_use) == 0:
            continue
        r_arr = np.array(r_list, dtype=np.int32)

        # Unpack ref fail masks -> (Nr, 9216) float16 on GPU in chunks
        best_iou = np.full(len(q_use), -1.0, dtype=np.float32)
        best_r = np.full(len(q_use), -1, dtype=np.int32)

        # Pre-unpack query masks & 4 C4 rotations in chunks of 512
        for qi0 in range(0, len(q_use), 512):
            q_sl = q_use[qi0 : qi0 + 512]
            qp = torch.from_numpy(np.array(packed_lab[q_sl], copy=True)).to(device)
            qf = (unpack2bit(qp) > 1.5).half()  # (Bq, 1, 96, 96)
            qf_rots = [torch.rot90(qf, k, dims=(-2, -1)).reshape(len(q_sl), -1) for k in range(4)]
            q_sum = qf_rots[0].float().sum(dim=1, keepdim=True)  # (Bq, 1)

            bi = torch.full((len(q_sl),), -1.0, device=device, dtype=torch.float32)
            br = torch.full((len(q_sl),), -1, device=device, dtype=torch.int64)

            for ri0 in range(0, len(r_arr), 1024):
                r_sl = r_arr[ri0 : ri0 + 1024]
                rp = torch.from_numpy(np.array(packed_lab[r_sl], copy=True)).to(device)
                rf = (unpack2bit(rp) > 1.5).half().reshape(len(r_sl), -1)  # (Br, 9216)
                r_sum = rf.float().sum(dim=1, keepdim=True).T  # (1, Br)
                rf_T = rf.T  # (9216, Br)

                max_rot_iou = None
                for qrot in qf_rots:
                    inter = torch.matmul(qrot, rf_T).float()
                    union = (q_sum + r_sum - inter).clamp_min(1.0)
                    iou = inter / union
                    max_rot_iou = iou if max_rot_iou is None else torch.maximum(max_rot_iou, iou)

                vals, arg = max_rot_iou.max(dim=1)
                upd = vals > bi
                bi = torch.where(upd, vals, bi)
                r_ids = torch.from_numpy(r_sl).to(device=device, dtype=torch.int64)[arg]
                br = torch.where(upd, r_ids, br)

            best_iou[qi0 : qi0 + len(q_sl)] = bi.cpu().numpy()
            best_r[qi0 : qi0 + len(q_sl)] = br.cpu().numpy().astype(np.int32)

        q_indices.append(q_use)
        twin_indices.append(best_r)
        twin_ious.append(best_iou)

    if not q_indices:
        return {"q": np.array([], dtype=np.int32), "r": np.array([], dtype=np.int32), "iou": np.array([], dtype=np.float32)}
    return {
        "q": np.concatenate(q_indices),
        "r": np.concatenate(twin_indices),
        "iou": np.concatenate(twin_ious),
    }


def summarize_twins(twins: dict, labels_lab: np.ndarray, pred_map_131k: dict = None, pred_map_r18: dict = None) -> dict:
    q = twins["q"]
    r = twins["r"]
    iou = twins["iou"]
    yq = labels_lab[q]
    yr = labels_lab[r]
    bins = [(0.95, 1.01, "0.95_1.00"), (0.80, 0.95, "0.80_0.95"), (0.65, 0.80, "0.65_0.80"), (0.50, 0.65, "0.50_0.65"), (0.35, 0.50, "0.35_0.50")]
    out = {"total_queried": int(len(q)), "bins": {}}
    for lo, hi, bname in bins:
        m = (iou >= lo) & (iou < hi)
        n = int(m.sum())
        if n == 0:
            out["bins"][bname] = {"n": 0}
            continue
        yq_b, yr_b = yq[m], yr[m]
        q_b = q[m]
        agree_all = float((yq_b == yr_b).mean())
        m_qdef = yq_b != NONE_IDX
        m_qnon = yq_b == NONE_IDX
        m_rdef = yr_b != NONE_IDX
        entry = {
            "n": n,
            "n_q_defect": int(m_qdef.sum()),
            "n_q_none": int(m_qnon.sum()),
            "exact_agree_all": round(agree_all, 4),
            "exact_agree_q_defect": round(float((yq_b[m_qdef] == yr_b[m_qdef]).mean()), 4) if m_qdef.any() else None,
            "q_def_twin_none_rate": round(float((yr_b[m_qdef] == NONE_IDX).mean()), 4) if m_qdef.any() else None,
            "q_def_twin_diff_def_rate": round(float(((yr_b[m_qdef] != NONE_IDX) & (yr_b[m_qdef] != yq_b[m_qdef])).mean()), 4) if m_qdef.any() else None,
            "exact_agree_q_none": round(float((yq_b[m_qnon] == yr_b[m_qnon]).mean()), 4) if m_qnon.any() else None,
            "q_none_twin_def_rate": round(float((yr_b[m_qnon] != NONE_IDX).mean()), 4) if m_qnon.any() else None,
            "n_disagree": int((yq_b != yr_b).sum()),
        }
        # When query disagrees with its ref twin, which label do the models predict?
        dis = yq_b != yr_b
        if dis.any() and pred_map_131k is not None:
            p131 = np.array([pred_map_131k[int(li)] for li in q_b[dis]])
            entry["disagree_131k_follows_ref"] = round(float((p131 == yr_b[dis]).mean()), 4)
            entry["disagree_131k_follows_qry"] = round(float((p131 == yq_b[dis]).mean()), 4)
        if dis.any() and pred_map_r18 is not None:
            pr18 = np.array([pred_map_r18[int(li)] for li in q_b[dis]])
            entry["disagree_r18_follows_ref"] = round(float((pr18 == yr_b[dis]).mean()), 4)
            entry["disagree_r18_follows_qry"] = round(float((pr18 == yq_b[dis]).mean()), 4)
        out["bins"][bname] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    ap.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    ap.add_argument("--official_split", default=OFFICIAL_SPLIT_PATH)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "official_drop_autopsy"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[Autopsy] device={device}", flush=True)

    # ------------------------------------------------------------------
    # Load ONLY the 172,950 labeled wafers into RAM (~398 MB, via mmap)
    # ------------------------------------------------------------------
    packed_path, label_path = cache_paths(args.cache, 96)
    labels_full = np.load(label_path)
    hwd_full = np.load(args.dies)  # (811457, 3) int64: h, w, dies
    off_codes = np.load(args.official_split)

    lab_global = np.nonzero(labels_full >= 0)[0]
    assert len(lab_global) == 172950
    g2l = np.full(len(labels_full), -1, dtype=np.int32)
    g2l[lab_global] = np.arange(len(lab_global), dtype=np.int32)

    packed_mmap = np.load(packed_path, mmap_mode="r")
    packed_lab = np.array(packed_mmap[lab_global], copy=True)  # (172950, 96, 24) uint8 = 398 MB
    del packed_mmap
    labels_lab = labels_full[lab_global]
    hwd_lab = hwd_full[lab_global]
    off_lab = off_codes[lab_global]

    off_tr_all_g = np.nonzero((off_codes == 1) & (labels_full >= 0))[0]
    off_te_g = np.nonzero((off_codes == 2) & (labels_full >= 0))[0]
    off_tr_all_l = g2l[off_tr_all_g]
    off_te_l = g2l[off_te_g]

    # Exact splits per seed (seed 0, 1, 2)
    splits_by_seed = {}
    for s in (0, 1, 2):
        tr_g, va_g, te_g = make_official_split(labels_full, off_codes, seed=s)
        assert np.array_equal(te_g, off_te_g)
        splits_by_seed[s] = (g2l[tr_g], g2l[va_g], g2l[te_g], tr_g, va_g, te_g)

    tr0_l, va0_l, te0_l, tr0_g, va0_g, te0_g = splits_by_seed[0]
    print(f"[Data] labeled={len(lab_global):,} | OffTrain_all={len(off_tr_all_l):,} (sub={len(tr0_l):,}, val={len(va0_l):,}) | OffTest={len(off_te_l):,} | {time.time()-t0:.1f}s", flush=True)

    results = {"meta": {"n_labeled": int(len(lab_global)), "n_off_train_all": int(len(off_tr_all_l)), "n_off_val": int(len(va0_l)), "n_off_test": int(len(off_te_l)), "classes": CLASSES}}

    # ------------------------------------------------------------------
    # AXIS 0: Model Inference, Verification, Ranking vs Calibration
    # ------------------------------------------------------------------
    print("\n=== AXIS 0: Model Inference, Verification, AUROC/AUPRC & Prior-Shift Ceiling ===", flush=True)
    model_specs = [
        ("wmr131k_dp_kd", "wmr", [os.path.join(REPO, "results", "dp_kd_v2", "official", "p0.1", f"seed{s}", "official_dp_kd_phys_best.pt") for s in (0, 1, 2)]),
        ("wmr131k_sup_raw", "wmr", [os.path.join(REPO, "results", "dp_kd_v2", "official", "p0.1", f"seed{s}", "teachers", "official_raw_1ch_best.pt") for s in (0, 1, 2)]),
        ("r18_raw2_kd", "r18", [os.path.join(REPO, "results", "dp_kd_resnet18", "official_imagenet", "p0.1", f"seed{s}", "official_r18_imagenet_raw2_kd_best.pt") for s in (0, 1, 2)]),
        ("r18_dp_kd", "r18", [os.path.join(REPO, "results", "dp_kd_resnet18", "official_imagenet", "p0.1", f"seed{s}", "official_r18_imagenet_dp_kd_phys_best.pt") for s in (0, 1, 2)]),
        ("r18_sup_base", "r18", [os.path.join(REPO, "results", "dp_kd_resnet18", "official_imagenet", "p0.1", f"seed{s}", "teachers", "official_r18_imagenet_base_best.pt") for s in (0, 1, 2)]),
    ]

    axis0 = {"models": {}}
    saved_s0 = {}  # Keep seed 0 logits/probs for deep axes + 3-seed mean probs on OffTest
    mean_te_probs = {}

    for mname, arch, paths in model_specs:
        seed_res = []
        te_prob_acc = np.zeros((len(off_te_l), NUM_CLASSES), dtype=np.float64)
        for s, ckpt in enumerate(paths):
            _, vas_l, tes_l, _, _, _ = splits_by_seed[s]
            m = load_wmr131k(ckpt, device) if arch == "wmr" else load_r18(ckpt, device)
            va_lg, va_pr = predict_logits_probs(m, packed_lab[vas_l], device)
            te_lg, te_pr = predict_logits_probs(m, packed_lab[tes_l], device)
            del m
            torch.cuda.empty_cache()

            # Verify against saved metrics.json
            mjson = ckpt.replace("_best.pt", "_metrics.json")
            ref_va = ref_te = None
            if os.path.exists(mjson):
                with open(mjson, "r", encoding="utf-8") as fh:
                    mj = json.load(fh)
                ref_va = mj["val"]["all"]["macro_f1"] if "all" in mj["val"] else mj["val"]["macro_f1"]
                tkey = "test_argmax" if "test_argmax" in mj else "test"
                ref_te = mj[tkey]["all"]["macro_f1"] if "all" in mj[tkey] else mj[tkey]["macro_f1"]

            va_det = per_class_detailed(labels_lab[vas_l], va_pr, compute_auc=True)
            te_det = per_class_detailed(labels_lab[tes_l], te_pr, compute_auc=True)
            diff_va = abs(va_det["macro_f1"] - ref_va) if ref_va is not None else 0.0
            diff_te = abs(te_det["macro_f1"] - ref_te) if ref_te is not None else 0.0
            print(
                f"  [{mname} s{s}] Val={va_det['macro_f1']:.4f} (ref={ref_va:.4f}, d={diff_va:.4f}, AUC={va_det['mean_auroc']:.4f}, AP={va_det['mean_auprc']:.4f}) | "
                f"Test={te_det['macro_f1']:.4f} (ref={ref_te:.4f}, d={diff_te:.4f}, AUC={te_det['mean_auroc']:.4f}, AP={te_det['mean_auprc']:.4f})",
                flush=True,
            )
            seed_res.append({"seed": s, "val": va_det, "test": te_det, "ref_val": round(ref_va, 4) if ref_va else None, "ref_test": round(ref_te, 4) if ref_te else None})
            te_prob_acc += te_pr / len(paths)
            if s == 0:
                saved_s0[mname] = {"val_lg": va_lg, "val_pr": va_pr, "te_lg": te_lg, "te_pr": te_pr}

        mean_te_probs[mname] = te_prob_acc.astype(np.float32)
        ens_te = per_class_detailed(labels_lab[off_te_l], mean_te_probs[mname], compute_auc=True)
        axis0["models"][mname] = {
            "val_macro_mean": round(float(np.mean([r["val"]["macro_f1"] for r in seed_res])), 4),
            "val_macro_std": round(float(np.std([r["val"]["macro_f1"] for r in seed_res])), 4),
            "test_macro_mean": round(float(np.mean([r["test"]["macro_f1"] for r in seed_res])), 4),
            "test_macro_std": round(float(np.std([r["test"]["macro_f1"] for r in seed_res])), 4),
            "val_auroc_mean": round(float(np.mean([r["val"]["mean_auroc"] for r in seed_res])), 4),
            "test_auroc_mean": round(float(np.mean([r["test"]["mean_auroc"] for r in seed_res])), 4),
            "val_auprc_mean": round(float(np.mean([r["val"]["mean_auprc"] for r in seed_res])), 4),
            "test_auprc_mean": round(float(np.mean([r["test"]["mean_auprc"] for r in seed_res])), 4),
            "test_3seed_ens": ens_te,
            "seeds": seed_res,
        }

    # Exact Bayes Prior-Shift Correction + Oracle 9-Bias Ceiling on Seed 0 of 131K & R18
    pi_tr = np.bincount(labels_lab[off_tr_all_l], minlength=NUM_CLASSES).astype(np.float64)
    pi_tr /= pi_tr.sum()
    pi_eff = (pi_tr ** 0.35)
    pi_eff /= pi_eff.sum()
    pi_te = np.bincount(labels_lab[off_te_l], minlength=NUM_CLASSES).astype(np.float64)
    pi_te /= pi_te.sum()

    axis0["class_priors"] = {
        CLASSES[c]: {"off_train": round(float(pi_tr[c]), 5), "eff_pow035": round(float(pi_eff[c]), 5), "off_test": round(float(pi_te[c]), 5)}
        for c in range(NUM_CLASSES)
    }

    y_te = labels_lab[off_te_l]
    y_va0 = labels_lab[va0_l]
    te_counts = np.bincount(y_te, minlength=NUM_CLASSES)
    va_counts = np.bincount(y_va0, minlength=NUM_CLASSES)

    axis0["prior_and_oracle_calibration"] = {}
    for mname in ("wmr131k_dp_kd", "wmr131k_sup_raw", "r18_raw2_kd", "r18_sup_base"):
        lg_te = saved_s0[mname]["te_lg"]
        pr_te = saved_s0[mname]["te_pr"]
        cm_va = np.array(axis0["models"][mname]["seeds"][0]["val"]["confusion"])
        cm_te = np.array(axis0["models"][mname]["seeds"][0]["test"]["confusion"])

        bayes_raw = {}
        bayes_eff = {}
        for alpha in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
            b_raw = -alpha * np.log((pi_tr + 1e-12) / (pi_te + 1e-12))
            b_eff = -alpha * np.log((pi_eff + 1e-12) / (pi_te + 1e-12))
            f_raw = float(f1_score(y_te, (lg_te + b_raw).argmax(axis=1), average="macro", zero_division=0))
            f_eff = float(f1_score(y_te, (lg_te + b_eff).argmax(axis=1), average="macro", zero_division=0))
            bayes_raw[str(alpha)] = round(f_raw, 4)
            bayes_eff[str(alpha)] = round(f_eff, 4)

        b_opt, f1_opt = optimize_logit_biases_oracle(lg_te, y_te, init_bias=-np.log((pi_eff + 1e-12) / (pi_te + 1e-12)))
        opt_det = per_class_detailed(y_te, pr_te, preds=(lg_te + b_opt).argmax(axis=1), compute_auc=False)

        axis0["prior_and_oracle_calibration"][mname] = {
            "val_to_test_cm_reweight": reweight_confusion_macro_f1(cm_va, te_counts),
            "test_to_val_cm_reweight": reweight_confusion_macro_f1(cm_te, va_counts),
            "bayes_prior_raw_train": bayes_raw,
            "bayes_prior_eff_pow035": bayes_eff,
            "oracle_9bias_macro_f1": round(f1_opt, 4),
            "oracle_9bias_vec": [round(float(x), 3) for x in b_opt],
            "oracle_9bias_per_class_f1": {k: v["f1"] for k, v in opt_det["per_class"].items()},
            "oracle_9bias_per_class_recall": {k: v["recall"] for k, v in opt_det["per_class"].items()},
        }
        print(
            f"  [Calib {mname}] raw={bayes_raw['0.0']:.4f} | bayes_eff(a=1)={bayes_eff['1.0']:.4f} | "
            f"ORACLE_9bias={f1_opt:.4f} | Val->Te_reweight={axis0['prior_and_oracle_calibration'][mname]['val_to_test_cm_reweight']['macro_f1']:.4f}",
            flush=True,
        )

    # Cross-Architecture Error Agreement (131K DP-KD s0 vs ResNet-18 Raw2-KD s0) on OffTest
    p131 = saved_s0["wmr131k_dp_kd"]["te_pr"].argmax(axis=1)
    pr18 = saved_s0["r18_raw2_kd"]["te_pr"].argmax(axis=1)
    conf131 = saved_s0["wmr131k_dp_kd"]["te_pr"].max(axis=1)
    confr18 = saved_s0["r18_raw2_kd"]["te_pr"].max(axis=1)

    m_def = y_te != NONE_IDX
    m_non = y_te == NONE_IDX
    m_131_d2n = m_def & (p131 == NONE_IDX)
    m_131_n2d = m_non & (p131 != NONE_IDX)
    m_both_n2d_same = m_non & (p131 != NONE_IDX) & (p131 == pr18)
    m_both_d2n = m_def & (p131 == NONE_IDX) & (pr18 == NONE_IDX)
    m_131_d2d = m_def & (p131 != NONE_IDX) & (p131 != y_te)
    m_both_d2d_same = m_131_d2d & (p131 == pr18)

    # Per-class agreement on d->n and n->d
    xarch_per_cls = {}
    for c in range(8):
        mc_d2n = (y_te == c) & (p131 == NONE_IDX)
        mc_n2d = m_non & (p131 == c)
        xarch_per_cls[CLASSES[c]] = {
            "n_131_d2n": int(mc_d2n.sum()),
            "r18_also_none_rate": round(float((pr18[mc_d2n] == NONE_IDX).mean()), 4) if mc_d2n.any() else None,
            "r18_correct_rate": round(float((pr18[mc_d2n] == c).mean()), 4) if mc_d2n.any() else None,
            "n_131_n2d": int(mc_n2d.sum()),
            "r18_also_same_cls_rate": round(float((pr18[mc_n2d] == c).mean()), 4) if mc_n2d.any() else None,
            "r18_also_any_def_rate": round(float((pr18[mc_n2d] != NONE_IDX).mean()), 4) if mc_n2d.any() else None,
        }

    axis0["cross_arch_agreement"] = {
        "overall_pred_agree": round(float((p131 == pr18).mean()), 4),
        "n_131_d2n": int(m_131_d2n.sum()),
        "both_d2n_count": int(m_both_d2n.sum()),
        "r18_also_none_given_131_d2n": round(float((pr18[m_131_d2n] == NONE_IDX).mean()), 4),
        "r18_correct_given_131_d2n": round(float((pr18[m_131_d2n] == y_te[m_131_d2n]).mean()), 4),
        "both_d2n_mean_p_none_131": round(float(saved_s0["wmr131k_dp_kd"]["te_pr"][m_both_d2n, NONE_IDX].mean()), 4),
        "both_d2n_mean_p_none_r18": round(float(saved_s0["r18_raw2_kd"]["te_pr"][m_both_d2n, NONE_IDX].mean()), 4),
        "n_131_n2d": int(m_131_n2d.sum()),
        "both_n2d_any_def_rate": round(float((pr18[m_131_n2d] != NONE_IDX).mean()), 4),
        "both_n2d_same_cls_count": int(m_both_n2d_same.sum()),
        "both_n2d_same_cls_rate": round(float((pr18[m_131_n2d] == p131[m_131_n2d]).mean()), 4),
        "both_n2d_same_mean_conf_131": round(float(conf131[m_both_n2d_same].mean()), 4) if m_both_n2d_same.any() else None,
        "both_n2d_same_mean_conf_r18": round(float(confr18[m_both_n2d_same].mean()), 4) if m_both_n2d_same.any() else None,
        "n_131_d2d": int(m_131_d2d.sum()),
        "both_d2d_same_wrong_rate": round(float(m_both_d2d_same.sum() / max(1, m_131_d2d.sum())), 4),
        "per_class": xarch_per_cls,
    }
    print(
        f"  [Cross-Arch Agree] d->n: {axis0['cross_arch_agreement']['r18_also_none_given_131_d2n']*100:.1f}% BOTH say none "
        f"(p_none={axis0['cross_arch_agreement']['both_d2n_mean_p_none_131']:.3f}/{axis0['cross_arch_agreement']['both_d2n_mean_p_none_r18']:.3f}) | "
        f"n->d: {axis0['cross_arch_agreement']['both_n2d_same_cls_rate']*100:.1f}% BOTH say EXACT SAME defect class "
        f"(conf={axis0['cross_arch_agreement']['both_n2d_same_mean_conf_131']:.3f}/{axis0['cross_arch_agreement']['both_n2d_same_mean_conf_r18']:.3f})",
        flush=True,
    )
    results["axis0"] = axis0

    # ------------------------------------------------------------------
    # GPU MORPHOLOGY FOR ALL 172,950 WAFERS (needed by Axis 1, 3, 4)
    # ------------------------------------------------------------------
    t_m = time.time()
    morph = compute_gpu_morphology(packed_lab, hwd_lab[:, 2], device)
    print(f"\n[Morphology GPU] 172,950 wafers computed in {time.time()-t_m:.2f}s", flush=True)

    # ------------------------------------------------------------------
    # AXIS 1: Exact Duplicates & C4-Invariant Near-Duplicate Twins
    # ------------------------------------------------------------------
    print("\n=== AXIS 1: Exact Duplicates & C4 Near-Duplicate Twins (Label-Standard Test) ===", flush=True)
    # 1A. Exact hash of (h, w, dies, packed)
    hash_groups = defaultdict(list)
    for li in range(len(lab_global)):
        key = hashlib.blake2b(
            hwd_lab[li].tobytes() + packed_lab[li].tobytes(), digest_size=12
        ).digest()
        hash_groups[key].append(li)

    exact_stats = {}
    for bname, fn in [
        ("all", lambda nf: True),
        ("non_empty_ge1", lambda nf: nf >= 1),
        ("n_fail_ge5", lambda nf: nf >= 5),
        ("n_fail_ge15", lambda nf: nf >= 15),
    ]:
        within_tr_grp = within_tr_dis = 0
        within_te_grp = within_te_dis = 0
        cross_grp = cross_dis = 0
        cross_tr_def_te_non = cross_tr_non_te_def = cross_def_diff = 0
        cross_te_wafers = 0
        for g_list in hash_groups.values():
            if len(g_list) < 2:
                continue
            if not fn(int(morph["n_fail_px"][g_list[0]])):
                continue
            tr_in = [li for li in g_list if off_lab[li] == 1]
            te_in = [li for li in g_list if off_lab[li] == 2]
            if len(tr_in) >= 2:
                within_tr_grp += 1
                if len(set(int(labels_lab[x]) for x in tr_in)) > 1:
                    within_tr_dis += 1
            if len(te_in) >= 2:
                within_te_grp += 1
                if len(set(int(labels_lab[x]) for x in te_in)) > 1:
                    within_te_dis += 1
            if tr_in and te_in:
                cross_grp += 1
                cross_te_wafers += len(te_in)
                # Majority label in tr_in vs te_in
                y_tr_maj = int(np.bincount(labels_lab[tr_in]).argmax())
                y_te_maj = int(np.bincount(labels_lab[te_in]).argmax())
                if y_tr_maj != y_te_maj:
                    cross_dis += 1
                    if y_tr_maj != NONE_IDX and y_te_maj == NONE_IDX:
                        cross_tr_def_te_non += 1
                    elif y_tr_maj == NONE_IDX and y_te_maj != NONE_IDX:
                        cross_tr_non_te_def += 1
                    else:
                        cross_def_diff += 1
        exact_stats[bname] = {
            "within_tr_groups": within_tr_grp,
            "within_tr_disagree_rate": round(within_tr_dis / max(1, within_tr_grp), 4),
            "within_te_groups": within_te_grp,
            "within_te_disagree_rate": round(within_te_dis / max(1, within_te_grp), 4),
            "cross_groups": cross_grp,
            "cross_te_wafers": cross_te_wafers,
            "cross_disagree_groups": cross_dis,
            "cross_disagree_rate": round(cross_dis / max(1, cross_grp), 4) if cross_grp else None,
            "cross_trDef_teNone": cross_tr_def_te_non,
            "cross_trNone_teDef": cross_tr_non_te_def,
            "cross_diffDef": cross_def_diff,
        }
        print(
            f"  [Exact Dup {bname:13s}] within_tr={within_tr_dis}/{within_tr_grp} | within_te={within_te_dis}/{within_te_grp} | "
            f"CROSS={cross_dis}/{cross_grp} (trDef/teNone={cross_tr_def_te_non}, trNone/teDef={cross_tr_non_te_def}, diffDef={cross_def_diff})",
            flush=True,
        )

    # 1B. C4-Invariant Near-Duplicate Twins on GPU (min_fail=10)
    t_tw = time.time()
    pred_map_131_te = {int(off_te_l[i]): int(p131[i]) for i in range(len(off_te_l))}
    pred_map_r18_te = {int(off_te_l[i]): int(pr18[i]) for i in range(len(off_te_l))}
    pred_map_131_va = {int(va0_l[i]): int(saved_s0["wmr131k_dp_kd"]["val_pr"][i].argmax()) for i in range(len(va0_l))}
    pred_map_r18_va = {int(va0_l[i]): int(saved_s0["r18_raw2_kd"]["val_pr"][i].argmax()) for i in range(len(va0_l))}

    tw_val = find_c4_twins_gpu(packed_lab, hwd_lab, labels_lab, morph["n_fail_px"], tr0_l, va0_l, device, min_fail=10)
    tw_test = find_c4_twins_gpu(packed_lab, hwd_lab, labels_lab, morph["n_fail_px"], off_tr_all_l, off_te_l, device, min_fail=10)
    sum_tw_val = summarize_twins(tw_val, labels_lab, pred_map_131_va, pred_map_r18_va)
    sum_tw_test = summarize_twins(tw_test, labels_lab, pred_map_131_te, pred_map_r18_te)
    print(f"  [C4 Twins computed in {time.time()-t_tw:.1f}s]", flush=True)
    for bname in ("0.95_1.00", "0.80_0.95", "0.65_0.80", "0.50_0.65"):
        bv = sum_tw_val["bins"].get(bname, {})
        bt = sum_tw_test["bins"].get(bname, {})
        print(
            f"    IoU {bname}: Val->Tr agree={bv.get('exact_agree_all')} (n={bv.get('n')}, qDef_agree={bv.get('exact_agree_q_defect')}) | "
            f"Test->Tr agree={bt.get('exact_agree_all')} (n={bt.get('n')}, qDef_agree={bt.get('exact_agree_q_defect')}, "
            f"qDef_twinNone={bt.get('q_def_twin_none_rate')}, dis_131k_follows_Tr={bt.get('disagree_131k_follows_ref')})",
            flush=True,
        )
    results["axis1"] = {"exact_duplicates": exact_stats, "c4_twins_val_vs_trsub": sum_tw_val, "c4_twins_test_vs_trall": sum_tw_test}

    # ------------------------------------------------------------------
    # AXIS 2: Seen vs Unseen Product Decomposition + Product-Matched Val vs Test
    # ------------------------------------------------------------------
    print("\n=== AXIS 2: Seen vs Unseen Product & Exact Product-Matched OffVal vs OffTest ===", flush=True)
    tr_hwd_set = set(map(tuple, hwd_lab[off_tr_all_l]))
    tr_hw_set = set((int(x[0]), int(x[1])) for x in hwd_lab[off_tr_all_l])
    tr_def_hwd_set = set(map(tuple, hwd_lab[off_tr_all_l[labels_lab[off_tr_all_l] != NONE_IDX]]))

    te_prod_cat = np.empty(len(off_te_l), dtype=np.int32)
    # 0=exact_seen_with_tr_def, 1=exact_seen_tr_none_only, 2=same_hw_diff_dies, 3=unseen_hw
    for i, li in enumerate(off_te_l):
        hwd = tuple(hwd_lab[li])
        if hwd in tr_hwd_set:
            te_prod_cat[i] = 0 if hwd in tr_def_hwd_set else 1
        elif (int(hwd[0]), int(hwd[1])) in tr_hw_set:
            te_prod_cat[i] = 2
        else:
            te_prod_cat[i] = 3

    cat_names = {
        "exact_seen_hwd_all": (te_prod_cat == 0) | (te_prod_cat == 1),
        "exact_seen_has_tr_def": te_prod_cat == 0,
        "exact_seen_tr_none_only": te_prod_cat == 1,
        "same_hw_diff_dies": te_prod_cat == 2,
        "unseen_hw": te_prod_cat == 3,
        "all_unseen_hwd": te_prod_cat >= 2,
    }
    axis2 = {"offtest_partitions": {}}
    for cname, mask in cat_names.items():
        if not mask.any():
            continue
        d131 = per_class_detailed(y_te[mask], saved_s0["wmr131k_dp_kd"]["te_pr"][mask], compute_auc=True)
        dr18 = per_class_detailed(y_te[mask], saved_s0["r18_raw2_kd"]["te_pr"][mask], compute_auc=True)
        dsup = per_class_detailed(y_te[mask], saved_s0["wmr131k_sup_raw"]["te_pr"][mask], compute_auc=False)
        axis2["offtest_partitions"][cname] = {"wmr131k_dp_kd": d131, "r18_raw2_kd": dr18, "wmr131k_sup_raw": dsup}
        print(
            f"  [Prod {cname:24s}] n={int(mask.sum()):7,d} (def={d131['n_defects']:5,d}, fr={d131['defect_rate']*100:5.2f}%) | "
            f"131K F1={d131['macro_f1']:.4f} (pres={d131['macro_f1_present']:.4f}, AUC={d131['mean_auroc']}) | "
            f"R18 F1={dr18['macro_f1']:.4f} (pres={dr18['macro_f1_present']:.4f}, AUC={dr18['mean_auroc']})",
            flush=True,
        )

    # Exact Product-Matched OffVal vs OffTest (shared products)
    va_hwd_set = set(map(tuple, hwd_lab[va0_l]))
    te_hwd_set = set(map(tuple, hwd_lab[off_te_l]))
    shared_hwd = va_hwd_set & te_hwd_set

    va_shared_mask = np.array([tuple(hwd_lab[li]) in shared_hwd for li in va0_l])
    te_shared_mask = np.array([tuple(hwd_lab[li]) in shared_hwd for li in off_te_l])

    va_sh_131 = per_class_detailed(y_va0[va_shared_mask], saved_s0["wmr131k_dp_kd"]["val_pr"][va_shared_mask], compute_auc=True)
    te_sh_131 = per_class_detailed(y_te[te_shared_mask], saved_s0["wmr131k_dp_kd"]["te_pr"][te_shared_mask], compute_auc=True)
    va_sh_r18 = per_class_detailed(y_va0[va_shared_mask], saved_s0["r18_raw2_kd"]["val_pr"][va_shared_mask], compute_auc=True)
    te_sh_r18 = per_class_detailed(y_te[te_shared_mask], saved_s0["r18_raw2_kd"]["te_pr"][te_shared_mask], compute_auc=True)

    # Strict per-product reweighted per-class recall on shared products (same product AND same class!)
    prod_va_map = defaultdict(list)
    for i, li in enumerate(va0_l):
        p = tuple(hwd_lab[li])
        if p in shared_hwd:
            prod_va_map[p].append(i)
    prod_te_map = defaultdict(list)
    for i, li in enumerate(off_te_l):
        p = tuple(hwd_lab[li])
        if p in shared_hwd:
            prod_te_map[p].append(i)

    p131_va = saved_s0["wmr131k_dp_kd"]["val_pr"].argmax(axis=1)
    pr18_va = saved_s0["r18_raw2_kd"]["val_pr"].argmax(axis=1)

    matched_cls_recall = {}
    for c in range(NUM_CLASSES):
        w_va_list, r_va_131, r_te_131, r_va_r18, r_te_r18 = [], [], [], [], []
        w_te_list = []
        n_prods = 0
        for p in shared_hwd:
            vi = [i for i in prod_va_map[p] if y_va0[i] == c]
            ti = [i for i in prod_te_map[p] if y_te[i] == c]
            if len(vi) >= 1 and len(ti) >= 1:
                n_prods += 1
                w_va_list.append(len(vi))
                w_te_list.append(len(ti))
                r_va_131.append(float((p131_va[vi] == c).mean()))
                r_te_131.append(float((p131[ti] == c).mean()))
                r_va_r18.append(float((pr18_va[vi] == c).mean()))
                r_te_r18.append(float((pr18[ti] == c).mean()))
        if n_prods > 0:
            wv = np.array(w_va_list, dtype=np.float64)
            wt = np.array(w_te_list, dtype=np.float64)
            matched_cls_recall[CLASSES[c]] = {
                "n_shared_prods": n_prods,
                "n_va": int(wv.sum()),
                "n_te": int(wt.sum()),
                "val_w_131k_val_rec": round(float(np.average(r_va_131, weights=wv)), 4),
                "val_w_131k_te_rec": round(float(np.average(r_te_131, weights=wv)), 4),
                "te_w_131k_val_rec": round(float(np.average(r_va_131, weights=wt)), 4),
                "te_w_131k_te_rec": round(float(np.average(r_te_131, weights=wt)), 4),
                "val_w_r18_val_rec": round(float(np.average(r_va_r18, weights=wv)), 4),
                "val_w_r18_te_rec": round(float(np.average(r_te_r18, weights=wv)), 4),
                "te_w_r18_val_rec": round(float(np.average(r_va_r18, weights=wt)), 4),
                "te_w_r18_te_rec": round(float(np.average(r_te_r18, weights=wt)), 4),
            }
    axis2["shared_products_val_vs_test"] = {
        "n_shared_products": len(shared_hwd),
        "n_val_in_shared": int(va_shared_mask.sum()),
        "n_test_in_shared": int(te_shared_mask.sum()),
        "val_131k": va_sh_131,
        "test_131k": te_sh_131,
        "val_r18": va_sh_r18,
        "test_r18": te_sh_r18,
        "strict_product_matched_recall": matched_cls_recall,
    }
    print(
        f"  [Shared {len(shared_hwd)} Products] Val(n={int(va_shared_mask.sum())}): 131K={va_sh_131['macro_f1']:.4f} R18={va_sh_r18['macro_f1']:.4f} | "
        f"Test(n={int(te_shared_mask.sum())}): 131K={te_sh_131['macro_f1']:.4f} R18={te_sh_r18['macro_f1']:.4f}",
        flush=True,
    )
    for cname, d in matched_cls_recall.items():
        if cname != "none":
            print(
                f"    Prod-Matched {cname:10s} ({d['n_shared_prods']:2d} prods, va={d['n_va']:4d}, te={d['n_te']:4d}): "
                f"131K Val={d['te_w_131k_val_rec']:.3f} -> Te={d['te_w_131k_te_rec']:.3f} | "
                f"R18 Val={d['te_w_r18_val_rec']:.3f} -> Te={d['te_w_r18_te_rec']:.3f}",
                flush=True,
            )

    # Top-20 largest OffTest products
    tr_by_prod = defaultdict(list)
    for li in off_tr_all_l:
        tr_by_prod[tuple(hwd_lab[li])].append(int(li))
    te_by_prod = defaultdict(list)
    for i, li in enumerate(off_te_l):
        te_by_prod[tuple(hwd_lab[li])].append(i)

    top_prods = []
    for p, te_idxs in sorted(te_by_prod.items(), key=lambda kv: -len(kv[1]))[:20]:
        te_i = np.array(te_idxs, dtype=np.int32)
        tr_li = np.array(tr_by_prod.get(p, []), dtype=np.int32)
        yt_p = y_te[te_i]
        p131_p = p131[te_i]
        pr18_p = pr18[te_i]
        def_m = yt_p != NONE_IDX
        non_m = yt_p == NONE_IDX
        top_prods.append({
            "hwd": [int(p[0]), int(p[1]), int(p[2])],
            "n_off_test": int(len(te_i)),
            "n_off_test_def": int(def_m.sum()),
            "te_def_rate": round(float(def_m.mean()), 4),
            "n_off_train": int(len(tr_li)),
            "tr_def_rate": round(float((labels_lab[tr_li] != NONE_IDX).mean()), 4) if len(tr_li) > 0 else None,
            "seen_hwd": p in tr_hwd_set,
            "seen_hw": (int(p[0]), int(p[1])) in tr_hw_set,
            "131k_def_recall_any": round(float((p131_p[def_m] != NONE_IDX).mean()), 4) if def_m.any() else None,
            "131k_def_acc_exact": round(float((p131_p[def_m] == yt_p[def_m]).mean()), 4) if def_m.any() else None,
            "131k_none_far": round(float((p131_p[non_m] != NONE_IDX).mean()), 4) if non_m.any() else None,
            "131k_d2n": int((def_m & (p131_p == NONE_IDX)).sum()),
            "131k_n2d": int((non_m & (p131_p != NONE_IDX)).sum()),
            "r18_def_acc_exact": round(float((pr18_p[def_m] == yt_p[def_m]).mean()), 4) if def_m.any() else None,
            "r18_none_far": round(float((pr18_p[non_m] != NONE_IDX).mean()), 4) if non_m.any() else None,
        })
    axis2["top20_offtest_products"] = top_prods
    results["axis2"] = axis2

    # ------------------------------------------------------------------
    # AXIS 3: Morphology Shift + Morphology-Matched Recall + Joint (Prod, Morph) Label Boundary
    # ------------------------------------------------------------------
    print("\n=== AXIS 3: Morphology Shift & Joint (Product, Morphology) Label-Boundary Shift ===", flush=True)
    # 3A. Connected-component features for ALL 25,519 defects + ALL OffVal none + ALL OffTest FP + 8,000 OffTest TN
    rng_cc = np.random.default_rng(0)
    cc_def_l = np.nonzero(labels_lab != NONE_IDX)[0]
    cc_va_non_l = va0_l[y_va0 == NONE_IDX]
    te_fp_mask = (y_te == NONE_IDX) & ((p131 != NONE_IDX) | (pr18 != NONE_IDX))
    cc_te_fp_l = off_te_l[te_fp_mask]
    cc_te_tn_pool = off_te_l[(y_te == NONE_IDX) & (~te_fp_mask)]
    cc_te_tn_l = rng_cc.choice(cc_te_tn_pool, size=min(8000, len(cc_te_tn_pool)), replace=False)
    cc_union_l = np.unique(np.concatenate([cc_def_l, cc_va_non_l, cc_te_fp_l, cc_te_tn_l]))
    t_cc = time.time()
    cc_raw = compute_cc_features(packed_lab[cc_union_l])
    print(f"  [CC Features] {len(cc_union_l):,} wafers computed in {time.time()-t_cc:.1f}s", flush=True)
    cc_pos = np.full(len(lab_global), -1, dtype=np.int32)
    cc_pos[cc_union_l] = np.arange(len(cc_union_l), dtype=np.int32)

    def summarize_morph_subset(l_idxs):
        if len(l_idxs) == 0:
            return {"n": 0}
        cp = cc_pos[l_idxs]
        has_cc = cp >= 0
        res = {
            "n": int(len(l_idxs)),
            "fr_96_med": round(float(np.median(morph["fr_96"][l_idxs])), 4),
            "fr_96_p25": round(float(np.percentile(morph["fr_96"][l_idxs], 25)), 4),
            "fr_96_p75": round(float(np.percentile(morph["fr_96"][l_idxs], 75)), 4),
            "n_fail_nat_med": round(float(np.median(morph["n_fail_native_est"][l_idxs])), 1),
            "dens3_med": round(float(np.median(morph["dens3_mean"][l_idxs])), 3),
            "dens5_max_med": round(float(np.median(morph["dens5_max"][l_idxs])), 2),
            "dens5_hi6_med": round(float(np.median(morph["dens5_hi6_frac"][l_idxs])), 3),
            "edge_fr_med": round(float(np.median(morph["edge_fr"][l_idxs])), 4),
            "center_fr_med": round(float(np.median(morph["center_fr"][l_idxs])), 4),
        }
        if has_cc.all():
            res["max_cc_area_med"] = round(float(np.median(cc_raw["max_cc_area"][cp])), 1)
            res["max_cc_frac_med"] = round(float(np.median(cc_raw["max_cc_frac"][cp])), 3)
            res["max_cc_elong_med"] = round(float(np.median(cc_raw["max_cc_elong"][cp])), 2)
            res["max_cc_r_med"] = round(float(np.median(cc_raw["max_cc_mean_r"][cp])), 3)
        return res

    axis3 = {"per_class_morph_val_vs_test": {}, "offtest_tp_vs_fn_vs_fp": {}}
    for c, cname in enumerate(CLASSES):
        va_c = va0_l[y_va0 == c]
        te_c = off_te_l[y_te == c]
        sv = summarize_morph_subset(va_c)
        st = summarize_morph_subset(te_c)
        axis3["per_class_morph_val_vs_test"][cname] = {"val": sv, "test": st}
        if c < 8:
            te_tp_c = off_te_l[(y_te == c) & (p131 == c)]
            te_fn_c = off_te_l[(y_te == c) & (p131 == NONE_IDX)]
            te_fp_c = off_te_l[(y_te == NONE_IDX) & (p131 == c)]
            axis3["offtest_tp_vs_fn_vs_fp"][cname] = {
                "tp": summarize_morph_subset(te_tp_c),
                "fn_to_none": summarize_morph_subset(te_fn_c),
                "fp_from_none": summarize_morph_subset(te_fp_c),
            }
            print(
                f"  [Morph {cname:10s}] Val fr={sv['fr_96_med']:.3f} d5mx={sv['dens5_max_med']:4.1f} ccA={sv.get('max_cc_area_med')} | "
                f"Te fr={st['fr_96_med']:.3f} d5mx={st['dens5_max_med']:4.1f} ccA={st.get('max_cc_area_med')} | "
                f"Te_TP ccA={axis3['offtest_tp_vs_fn_vs_fp'][cname]['tp'].get('max_cc_area_med')} vs "
                f"Te_FN ccA={axis3['offtest_tp_vs_fn_vs_fp'][cname]['fn_to_none'].get('max_cc_area_med')} vs "
                f"Te_FP ccA={axis3['offtest_tp_vs_fn_vs_fp'][cname]['fp_from_none'].get('max_cc_area_med')}",
                flush=True,
            )

    # 3B. Morphology-Matched Recall (binning fr_96 x max_cc_area x dens5_max)
    fr_edges = np.array([0.0, 0.02, 0.05, 0.12, 0.25, 1.01])
    d5_edges = np.array([0.0, 4.0, 8.0, 13.0, 18.0, 25.0])
    cc_edges = np.array([0, 15, 50, 150, 500, 100000])

    fr_bin_all = np.digitize(morph["fr_96"], fr_edges) - 1
    d5_bin_all = np.digitize(morph["dens5_max"], d5_edges) - 1

    morph_matched_recall = {}
    for c in range(8):
        va_i = np.nonzero(y_va0 == c)[0]
        te_i = np.nonzero(y_te == c)[0]
        va_l_c = va0_l[va_i]
        te_l_c = off_te_l[te_i]
        va_cc_b = np.digitize(cc_raw["max_cc_area"][cc_pos[va_l_c]], cc_edges) - 1
        te_cc_b = np.digitize(cc_raw["max_cc_area"][cc_pos[te_l_c]], cc_edges) - 1
        va_cell = fr_bin_all[va_l_c] * 25 + d5_bin_all[va_l_c] * 5 + va_cc_b
        te_cell = fr_bin_all[te_l_c] * 25 + d5_bin_all[te_l_c] * 5 + te_cc_b

        common = set(va_cell.tolist()) & set(te_cell.tolist())
        wv, wt, rv131, rt131, rvr18, rtr18 = [], [], [], [], [], []
        for cell in common:
            mv = va_cell == cell
            mt = te_cell == cell
            wv.append(int(mv.sum()))
            wt.append(int(mt.sum()))
            rv131.append(float((p131_va[va_i[mv]] == c).mean()))
            rt131.append(float((p131[te_i[mt]] == c).mean()))
            rvr18.append(float((pr18_va[va_i[mv]] == c).mean()))
            rtr18.append(float((pr18[te_i[mt]] == c).mean()))
        wv_a, wt_a = np.array(wv, dtype=np.float64), np.array(wt, dtype=np.float64)
        morph_matched_recall[CLASSES[c]] = {
            "cov_val": round(float(wv_a.sum() / max(1, len(va_i))), 4),
            "cov_test": round(float(wt_a.sum() / max(1, len(te_i))), 4),
            "raw_val_rec_131k": round(float((p131_va[va_i] == c).mean()), 4),
            "raw_te_rec_131k": round(float((p131[te_i] == c).mean()), 4),
            "morph_valW_te_rec_131k": round(float(np.average(rt131, weights=wv_a)), 4) if wv_a.sum() > 0 else None,
            "morph_teW_val_rec_131k": round(float(np.average(rv131, weights=wt_a)), 4) if wt_a.sum() > 0 else None,
            "morph_teW_te_rec_131k": round(float(np.average(rt131, weights=wt_a)), 4) if wt_a.sum() > 0 else None,
            "morph_teW_val_rec_r18": round(float(np.average(rvr18, weights=wt_a)), 4) if wt_a.sum() > 0 else None,
            "morph_teW_te_rec_r18": round(float(np.average(rtr18, weights=wt_a)), 4) if wt_a.sum() > 0 else None,
        }
        d = morph_matched_recall[CLASSES[c]]
        print(
            f"  [Morph-Matched {CLASSES[c]:10s}] Raw Val={d['raw_val_rec_131k']:.3f}->Te={d['raw_te_rec_131k']:.3f} | "
            f"Te-Morph-Weighted: Val={d['morph_teW_val_rec_131k']:.3f} -> Te={d['morph_teW_te_rec_131k']:.3f} (cov={d['cov_test']*100:.1f}%) | "
            f"Val-Morph-Weighted Te={d['morph_valW_te_rec_131k']:.3f}",
            flush=True,
        )
    axis3["morphology_matched_recall"] = morph_matched_recall

    # 3C. DIRECT LABEL-BOUNDARY SHIFT TEST: P_train(defect | prod, fr_bin, d5_bin) vs P_test(defect | prod, fr_bin, d5_bin)
    cell_tr = defaultdict(list)
    for li in off_tr_all_l:
        key = (tuple(hwd_lab[li]), int(fr_bin_all[li]), int(d5_bin_all[li]))
        cell_tr[key].append(int(labels_lab[li] != NONE_IDX))
    cell_te_y = defaultdict(list)
    cell_te_p131 = defaultdict(list)
    cell_te_pr18 = defaultdict(list)
    for i, li in enumerate(off_te_l):
        key = (tuple(hwd_lab[li]), int(fr_bin_all[li]), int(d5_bin_all[li]))
        cell_te_y[key].append(int(y_te[i] != NONE_IDX))
        cell_te_p131[key].append(int(p131[i] != NONE_IDX))
        cell_te_pr18[key].append(int(pr18[i] != NONE_IDX))

    common_cells = [k for k in cell_tr if k in cell_te_y and len(cell_tr[k]) >= 10 and len(cell_te_y[k]) >= 10]
    w_te_c, p_tr_c, p_te_c, pp131_c, ppr18_c = [], [], [], [], []
    # Also restrict to non-trivial cells (d5_bin >= 2 i.e. dens5_max >= 8, real clusters!)
    hi_w, hi_tr, hi_te, hi_p131, hi_pr18 = [], [], [], [], []
    for k in common_cells:
        wt = len(cell_te_y[k])
        ptr = float(np.mean(cell_tr[k]))
        pte = float(np.mean(cell_te_y[k]))
        p1 = float(np.mean(cell_te_p131[k]))
        p2 = float(np.mean(cell_te_pr18[k]))
        w_te_c.append(wt); p_tr_c.append(ptr); p_te_c.append(pte); pp131_c.append(p1); ppr18_c.append(p2)
        if k[2] >= 2:  # dens5_max >= 8
            hi_w.append(wt); hi_tr.append(ptr); hi_te.append(pte); hi_p131.append(p1); hi_pr18.append(p2)

    w_te_c = np.array(w_te_c, dtype=np.float64)
    hi_w = np.array(hi_w, dtype=np.float64)
    boundary_test = {
        "n_common_cells_ge10": len(common_cells),
        "n_offtest_wafers_covered": int(w_te_c.sum()) if len(w_te_c) else 0,
        "all_cells_P_train_defect": round(float(np.average(p_tr_c, weights=w_te_c)), 4) if len(w_te_c) else None,
        "all_cells_P_test_defect": round(float(np.average(p_te_c, weights=w_te_c)), 4) if len(w_te_c) else None,
        "all_cells_P_pred131_defect": round(float(np.average(pp131_c, weights=w_te_c)), 4) if len(w_te_c) else None,
        "all_cells_P_predR18_defect": round(float(np.average(ppr18_c, weights=w_te_c)), 4) if len(w_te_c) else None,
        "all_cells_mean_abs_gap": round(float(np.average(np.abs(np.array(p_tr_c) - np.array(p_te_c)), weights=w_te_c)), 4) if len(w_te_c) else None,
        "clustered_d5ge8_n_cells": len(hi_w),
        "clustered_d5ge8_n_wafers": int(hi_w.sum()) if len(hi_w) else 0,
        "clustered_d5ge8_P_train_defect": round(float(np.average(hi_tr, weights=hi_w)), 4) if len(hi_w) else None,
        "clustered_d5ge8_P_test_defect": round(float(np.average(hi_te, weights=hi_w)), 4) if len(hi_w) else None,
        "clustered_d5ge8_P_pred131_defect": round(float(np.average(hi_p131, weights=hi_w)), 4) if len(hi_w) else None,
        "clustered_d5ge8_P_predR18_defect": round(float(np.average(hi_pr18, weights=hi_w)), 4) if len(hi_w) else None,
    }
    axis3["joint_prod_morph_boundary_shift"] = boundary_test
    print(
        f"  [Joint (Prod,FR,Dens5) Boundary] {boundary_test['n_common_cells_ge10']} cells ({boundary_test['n_offtest_wafers_covered']:,} Te wafers): "
        f"P_train(def)={boundary_test['all_cells_P_train_defect']} vs P_test(def)={boundary_test['all_cells_P_test_defect']} | "
        f"Pred131={boundary_test['all_cells_P_pred131_defect']} PredR18={boundary_test['all_cells_P_predR18_defect']} || "
        f"Clustered(d5>=8): P_tr={boundary_test['clustered_d5ge8_P_train_defect']} vs P_te={boundary_test['clustered_d5ge8_P_test_defect']} "
        f"(Pred131={boundary_test['clustered_d5ge8_P_pred131_defect']})",
        flush=True,
    )
    results["axis3"] = axis3

    # ------------------------------------------------------------------
    # AXIS 4: Product-Prior Shortcut Reversal
    # ------------------------------------------------------------------
    print("\n=== AXIS 4: Product-Prior Shortcut Reversal ===", flush=True)
    lg131_te = saved_s0["wmr131k_dp_kd"]["te_lg"]
    def_logit_gap_131 = lg131_te[:, :8].max(axis=1) - lg131_te[:, NONE_IDX]
    lgr18_te = saved_s0["r18_raw2_kd"]["te_lg"]
    def_logit_gap_r18 = lgr18_te[:, :8].max(axis=1) - lgr18_te[:, NONE_IDX]

    prod_rows = []
    for p in shared_hwd:
        tr_li = np.array(tr_by_prod.get(p, []), dtype=np.int32)
        te_i = np.array(te_by_prod.get(p, []), dtype=np.int32)
        if len(tr_li) < 20 or len(te_i) < 20:
            continue
        p_tr_def = float((labels_lab[tr_li] != NONE_IDX).mean())
        p_te_def = float((y_te[te_i] != NONE_IDX).mean())
        non_m = y_te[te_i] == NONE_IDX
        def_m = y_te[te_i] != NONE_IDX
        lowfr_non = non_m & (morph["fr_96"][off_te_l[te_i]] < 0.02)
        prod_rows.append({
            "hwd": [int(p[0]), int(p[1]), int(p[2])],
            "n_tr": int(len(tr_li)),
            "n_te": int(len(te_i)),
            "p_tr_def": p_tr_def,
            "p_te_def": p_te_def,
            "far_131": float((p131[te_i[non_m]] != NONE_IDX).mean()) if non_m.any() else np.nan,
            "far_r18": float((pr18[te_i[non_m]] != NONE_IDX).mean()) if non_m.any() else np.nan,
            "rec_131": float((p131[te_i[def_m]] != NONE_IDX).mean()) if def_m.sum() >= 5 else np.nan,
            "rec_r18": float((pr18[te_i[def_m]] != NONE_IDX).mean()) if def_m.sum() >= 5 else np.nan,
            "lowfr_none_logit_131": float(def_logit_gap_131[te_i[lowfr_non]].mean()) if lowfr_non.sum() >= 5 else np.nan,
            "lowfr_none_logit_r18": float(def_logit_gap_r18[te_i[lowfr_non]].mean()) if lowfr_non.sum() >= 5 else np.nan,
            "n_n2d_131": int((non_m & (p131[te_i] != NONE_IDX)).sum()),
            "n_d2n_131": int((def_m & (p131[te_i] == NONE_IDX)).sum()),
        })

    def safe_corr(xs, ys):
        xs, ys = np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64)
        m = np.isfinite(xs) & np.isfinite(ys)
        if m.sum() < 5:
            return {"n": int(m.sum()), "spearman_r": None, "spearman_p": None, "pearson_r": None}
        sr, sp = spearmanr(xs[m], ys[m])
        pr, _ = pearsonr(xs[m], ys[m])
        return {"n": int(m.sum()), "spearman_r": round(float(sr), 4), "spearman_p": round(float(sp), 5), "pearson_r": round(float(pr), 4)}

    ptr_v = [r["p_tr_def"] for r in prod_rows]
    dptr_v = [r["p_tr_def"] - r["p_te_def"] for r in prod_rows]
    axis4 = {
        "n_shared_prods_ge20": len(prod_rows),
        "corr_ptr_vs_far131": safe_corr(ptr_v, [r["far_131"] for r in prod_rows]),
        "corr_ptr_vs_farR18": safe_corr(ptr_v, [r["far_r18"] for r in prod_rows]),
        "corr_dptr_vs_far131": safe_corr(dptr_v, [r["far_131"] for r in prod_rows]),
        "corr_ptr_vs_rec131": safe_corr(ptr_v, [r["rec_131"] for r in prod_rows]),
        "corr_ptr_vs_recR18": safe_corr(ptr_v, [r["rec_r18"] for r in prod_rows]),
        "corr_ptr_vs_lowfr_none_logit131": safe_corr(ptr_v, [r["lowfr_none_logit_131"] for r in prod_rows]),
        "corr_ptr_vs_lowfr_none_logitR18": safe_corr(ptr_v, [r["lowfr_none_logit_r18"] for r in prod_rows]),
        "high_reversal_prods_ptr_ge05_pte_le015": [
            {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()}
            for r in sorted(prod_rows, key=lambda x: -x["n_n2d_131"])
            if r["p_tr_def"] >= 0.50 and r["p_te_def"] <= 0.15
        ][:15],
        "low_tr_prior_prods_ptr_le005_with_te_def": [
            {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()}
            for r in sorted(prod_rows, key=lambda x: -x["n_d2n_131"])
            if r["p_tr_def"] <= 0.05 and r["n_d2n_131"] > 0
        ][:15],
    }
    print(
        f"  [Prod-Prior n={len(prod_rows)}] corr(P_tr, FAR131)={axis4['corr_ptr_vs_far131']['spearman_r']} (p={axis4['corr_ptr_vs_far131']['spearman_p']}) | "
        f"corr(P_tr, Rec131)={axis4['corr_ptr_vs_rec131']['spearman_r']} (p={axis4['corr_ptr_vs_rec131']['spearman_p']}) | "
        f"corr(P_tr, lowFR_none_logit131)={axis4['corr_ptr_vs_lowfr_none_logit131']['spearman_r']} (p={axis4['corr_ptr_vs_lowfr_none_logit131']['spearman_p']})",
        flush=True,
    )
    results["axis4"] = axis4

    # ------------------------------------------------------------------
    # AXIS 5: Row-Index / Temporal Era & Contiguous Lot-Block Decomposition
    # ------------------------------------------------------------------
    print("\n=== AXIS 5: Row-Index / Temporal Era Decomposition ===", flush=True)
    cut_lo = int(off_te_g.min())  # 639,663
    cut_hi = int(off_tr_all_g.max())  # 791,476

    # Contiguous switches between code==1 and code==2 inside [cut_lo, cut_hi]
    in_ov = off_codes[cut_lo : cut_hi + 1]
    in_ov_nz = in_ov[in_ov > 0]
    switches = int(np.sum(in_ov_nz[1:] != in_ov_nz[:-1]))

    eras = {}
    era_defs = [
        ("OffTrain_Early_lt639663", off_tr_all_g < cut_lo, off_tr_all_l),
        ("OffTrain_Overlap_ge639663", off_tr_all_g >= cut_lo, off_tr_all_l),
        ("OffTest_Overlap_le791476", off_te_g <= cut_hi, off_te_l),
        ("OffTest_Tail_gt791476", off_te_g > cut_hi, off_te_l),
    ]
    for ename, mask, l_base in era_defs:
        l_sub = l_base[mask]
        ys = labels_lab[l_sub]
        cnts = np.bincount(ys, minlength=NUM_CLASSES)
        eras[ename] = {
            "n": int(len(l_sub)),
            "n_defects": int((ys != NONE_IDX).sum()),
            "defect_rate": round(float((ys != NONE_IDX).mean()), 5),
            "n_unique_products": len(set(map(tuple, hwd_lab[l_sub]))),
            "class_counts": {CLASSES[c]: int(cnts[c]) for c in range(NUM_CLASSES)},
        }
        print(f"  [Era {ename:26s}] n={len(l_sub):7,d} | def={eras[ename]['n_defects']:6,d} ({eras[ename]['defect_rate']*100:5.2f}%) | prods={eras[ename]['n_unique_products']}", flush=True)

    # Model performance stratified by Era on OffVal and OffTest
    va_early = va0_g < cut_lo
    va_over = va0_g >= cut_lo
    te_over = off_te_g <= cut_hi
    te_tail = off_te_g > cut_hi

    era_perf = {}
    for pname, y_sub, p131_sub, pr18_sub in [
        ("OffVal_Early_lt639663", y_va0[va_early], saved_s0["wmr131k_dp_kd"]["val_pr"][va_early], saved_s0["r18_raw2_kd"]["val_pr"][va_early]),
        ("OffVal_Overlap_ge639663", y_va0[va_over], saved_s0["wmr131k_dp_kd"]["val_pr"][va_over], saved_s0["r18_raw2_kd"]["val_pr"][va_over]),
        ("OffTest_Overlap_le791476", y_te[te_over], saved_s0["wmr131k_dp_kd"]["te_pr"][te_over], saved_s0["r18_raw2_kd"]["te_pr"][te_over]),
        ("OffTest_Tail_gt791476", y_te[te_tail], saved_s0["wmr131k_dp_kd"]["te_pr"][te_tail], saved_s0["r18_raw2_kd"]["te_pr"][te_tail]),
    ]:
        d131 = per_class_detailed(y_sub, p131_sub, compute_auc=True)
        dr18 = per_class_detailed(y_sub, pr18_sub, compute_auc=True)
        era_perf[pname] = {"wmr131k_dp_kd": d131, "r18_raw2_kd": dr18}
        print(
            f"  [Era Perf {pname:25s}] n={len(y_sub):7,d} (def={d131['n_defects']:5,d}, {d131['defect_rate']*100:5.2f}%) | "
            f"131K F1={d131['macro_f1']:.4f} (AUC={d131['mean_auroc']}, AP={d131['mean_auprc']}) | "
            f"R18 F1={dr18['macro_f1']:.4f} (AUC={dr18['mean_auroc']}, AP={dr18['mean_auprc']})",
            flush=True,
        )

    # Also check how many OffTrain_Overlap products overlap with OffTest_Overlap vs OffTrain_Early!
    p_tr_early = set(map(tuple, hwd_lab[off_tr_all_l[off_tr_all_g < cut_lo]]))
    p_tr_over = set(map(tuple, hwd_lab[off_tr_all_l[off_tr_all_g >= cut_lo]]))
    p_te_over = set(map(tuple, hwd_lab[off_te_l[off_te_g <= cut_hi]]))
    p_te_tail = set(map(tuple, hwd_lab[off_te_l[off_te_g > cut_hi]]))

    results["axis5"] = {
        "cut_lo": cut_lo,
        "cut_hi": cut_hi,
        "contiguous_code_switches_in_overlap": switches,
        "eras": eras,
        "era_perf": era_perf,
        "era_product_overlap": {
            "tr_early_n_prods": len(p_tr_early),
            "tr_over_n_prods": len(p_tr_over),
            "te_over_n_prods": len(p_te_over),
            "te_tail_n_prods": len(p_te_tail),
            "tr_early_and_tr_over": len(p_tr_early & p_tr_over),
            "tr_over_and_te_over": len(p_tr_over & p_te_over),
            "tr_early_and_te_over": len(p_tr_early & p_te_over),
            "tr_all_and_te_tail": len((p_tr_early | p_tr_over) & p_te_tail),
        },
    }

    # ------------------------------------------------------------------
    # AXIS 6: Held-Out Random-Split Ceiling (R_test ∩ OffTrain vs R_test ∩ OffTest)
    # ------------------------------------------------------------------
    print("\n=== AXIS 6: Held-Out Random-Split Ceiling (Intrinsic Difficulty vs Shift) ===", flush=True)
    rand_ckpt = os.path.join(REPO, "results", "dp_kd_v2", "random", "p0.05", "seed0", "random_dp_kd_v2_v2_best.pt")
    r_tr_g, r_va_g, r_te_g = make_random_split(labels_full, seed=0)
    r_va_l, r_te_l = g2l[r_va_g], g2l[r_te_g]

    axis6 = {}
    if os.path.exists(rand_ckpt):
        m_rand = load_wmr131k(rand_ckpt, device)
        _, r_va_pr = predict_logits_probs(m_rand, packed_lab[r_va_l], device)
        _, r_te_pr = predict_logits_probs(m_rand, packed_lab[r_te_l], device)
        del m_rand
        torch.cuda.empty_cache()

        r_va_f1 = float(f1_score(labels_lab[r_va_l], r_va_pr.argmax(axis=1), average="macro", zero_division=0))
        print(f"  [Random Model Verify] R_val Macro F1={r_va_f1:.4f} (expected 0.8740)", flush=True)

        # Evaluate random model on R_test partitioned by Official code & Era & Seen/Unseen product!
        m_rte_offtr = off_lab[r_te_l] == 1
        m_rte_offtr_early = m_rte_offtr & (r_te_g < cut_lo)
        m_rte_offtr_over = m_rte_offtr & (r_te_g >= cut_lo)
        m_rte_offte = off_lab[r_te_l] == 2
        m_rte_offte_over = m_rte_offte & (r_te_g <= cut_hi)
        m_rte_offte_tail = m_rte_offte & (r_te_g > cut_hi)

        # Also map official models onto the EXACT SAME R_test ∩ OffTest wafers!
        off_te_l_to_pos = {int(li): idx for idx, li in enumerate(off_te_l)}
        rte_offte_pos = np.array([off_te_l_to_pos[int(li)] for li in r_te_l[m_rte_offte]], dtype=np.int32)

        off_va0_l_to_pos = {int(li): idx for idx, li in enumerate(va0_l)}
        m_rte_offva0 = np.array([int(li) in off_va0_l_to_pos for li in r_te_l])
        rte_offva0_pos = np.array([off_va0_l_to_pos[int(li)] for li in r_te_l[m_rte_offva0]], dtype=np.int32)

        # Random model partitioned
        rand_parts = {}
        for pname, msk in [
            ("R_test_all", np.ones(len(r_te_l), dtype=bool)),
            ("R_test_in_OffTrain_all", m_rte_offtr),
            ("R_test_in_OffTrain_Early", m_rte_offtr_early),
            ("R_test_in_OffTrain_Overlap", m_rte_offtr_over),
            ("R_test_in_OffVal0_strict_heldout", m_rte_offva0),
            ("R_test_in_OffTest_all", m_rte_offte),
            ("R_test_in_OffTest_Overlap", m_rte_offte_over),
            ("R_test_in_OffTest_Tail", m_rte_offte_tail),
        ]:
            det = per_class_detailed(labels_lab[r_te_l[msk]], r_te_pr[msk], compute_auc=True)
            rand_parts[pname] = det
            print(
                f"  [RandomModel on {pname:32s}] n={det['n']:6,d} (def={det['n_defects']:4,d}, {det['defect_rate']*100:5.2f}%) | "
                f"F1={det['macro_f1']:.4f} (pres={det['macro_f1_present']:.4f}, AUC={det['mean_auroc']}, AP={det['mean_auprc']})",
                flush=True,
            )

        # Exact apples-to-apples on R_test ∩ OffTest (11,860 wafers, held-out from BOTH models!)
        off131_on_rte_offte = per_class_detailed(y_te[rte_offte_pos], saved_s0["wmr131k_dp_kd"]["te_pr"][rte_offte_pos], compute_auc=True)
        offr18_on_rte_offte = per_class_detailed(y_te[rte_offte_pos], saved_s0["r18_raw2_kd"]["te_pr"][rte_offte_pos], compute_auc=True)
        off131_on_rte_offva = per_class_detailed(y_va0[rte_offva0_pos], saved_s0["wmr131k_dp_kd"]["val_pr"][rte_offva0_pos], compute_auc=True)

        # Also split R_test ∩ OffTest by Seen vs Unseen product (relative to OffTrain!)
        rte_offte_cat = te_prod_cat[rte_offte_pos]
        seen_sub = rte_offte_cat <= 1
        unseen_sub = rte_offte_cat >= 2
        rand_te_sub_pr = r_te_pr[m_rte_offte]
        y_rte_offte = y_te[rte_offte_pos]

        seen_cmp = {
            "random_model": per_class_detailed(y_rte_offte[seen_sub], rand_te_sub_pr[seen_sub], compute_auc=True),
            "official_131k": per_class_detailed(y_rte_offte[seen_sub], saved_s0["wmr131k_dp_kd"]["te_pr"][rte_offte_pos][seen_sub], compute_auc=True),
            "official_r18": per_class_detailed(y_rte_offte[seen_sub], saved_s0["r18_raw2_kd"]["te_pr"][rte_offte_pos][seen_sub], compute_auc=True),
        }
        unseen_cmp = {
            "random_model": per_class_detailed(y_rte_offte[unseen_sub], rand_te_sub_pr[unseen_sub], compute_auc=True),
            "official_131k": per_class_detailed(y_rte_offte[unseen_sub], saved_s0["wmr131k_dp_kd"]["te_pr"][rte_offte_pos][unseen_sub], compute_auc=True),
            "official_r18": per_class_detailed(y_rte_offte[unseen_sub], saved_s0["r18_raw2_kd"]["te_pr"][rte_offte_pos][unseen_sub], compute_auc=True),
        }
        print(
            f"  [R_test ∩ OffTest SEEN   n={int(seen_sub.sum()):5,d}] RandomModel={seen_cmp['random_model']['macro_f1']:.4f} | "
            f"Off131K={seen_cmp['official_131k']['macro_f1']:.4f} | OffR18={seen_cmp['official_r18']['macro_f1']:.4f}",
            flush=True,
        )
        print(
            f"  [R_test ∩ OffTest UNSEEN n={int(unseen_sub.sum()):5,d}] RandomModel={unseen_cmp['random_model']['macro_f1']:.4f} | "
            f"Off131K={unseen_cmp['official_131k']['macro_f1']:.4f} | OffR18={unseen_cmp['official_r18']['macro_f1']:.4f}",
            flush=True,
        )

        # Agreement between RandomModel and Official131K on R_test ∩ OffTest
        p_rand_ot = rand_te_sub_pr.argmax(axis=1)
        p_off131_ot = saved_s0["wmr131k_dp_kd"]["te_pr"][rte_offte_pos].argmax(axis=1)
        m_ot_def = y_rte_offte != NONE_IDX
        m_ot_non = y_rte_offte == NONE_IDX
        m_off_d2n = m_ot_def & (p_off131_ot == NONE_IDX)
        m_off_n2d = m_ot_non & (p_off131_ot != NONE_IDX)

        axis6 = {
            "random_val_verify_f1": round(r_va_f1, 4),
            "random_model_partitions": rand_parts,
            "apples_to_apples_Rtest_OffTest": {
                "random_model": rand_parts["R_test_in_OffTest_all"],
                "official_131k": off131_on_rte_offte,
                "official_r18": offr18_on_rte_offte,
            },
            "apples_to_apples_Rtest_OffVal0": {
                "random_model": rand_parts["R_test_in_OffVal0_strict_heldout"],
                "official_131k": off131_on_rte_offva,
            },
            "Rtest_OffTest_seen_vs_unseen": {"seen_hwd": seen_cmp, "unseen_hwd": unseen_cmp},
            "random_vs_official_error_agreement": {
                "n_off131_d2n": int(m_off_d2n.sum()),
                "rand_also_none_given_off_d2n": round(float((p_rand_ot[m_off_d2n] == NONE_IDX).mean()), 4),
                "rand_correct_given_off_d2n": round(float((p_rand_ot[m_off_d2n] == y_rte_offte[m_off_d2n]).mean()), 4),
                "n_off131_n2d": int(m_off_n2d.sum()),
                "rand_also_same_def_given_off_n2d": round(float((p_rand_ot[m_off_n2d] == p_off131_ot[m_off_n2d]).mean()), 4),
                "rand_correct_none_given_off_n2d": round(float((p_rand_ot[m_off_n2d] == NONE_IDX).mean()), 4),
            },
        }
        print(
            f"  [Random vs Official on OffTest errors] Off d->n: Rand ALSO says none={axis6['random_vs_official_error_agreement']['rand_also_none_given_off_d2n']*100:.1f}%, "
            f"Rand gets RIGHT={axis6['random_vs_official_error_agreement']['rand_correct_given_off_d2n']*100:.1f}% | "
            f"Off n->d: Rand ALSO same def={axis6['random_vs_official_error_agreement']['rand_also_same_def_given_off_n2d']*100:.1f}%, "
            f"Rand gets none RIGHT={axis6['random_vs_official_error_agreement']['rand_correct_none_given_off_n2d']*100:.1f}%",
            flush=True,
        )
    results["axis6"] = axis6

    out_json = os.path.join(args.out, "autopsy_results.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n[DONE] Saved {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
