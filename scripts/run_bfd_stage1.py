"""BFD Stage-1 Falsification Experiment: Bernoulli-Fisher Field Deconfounding.

Single-variable ablation ladder on Official WM-811K (p0.1 = 4,620 labels, OffVal = 8,153,
OffTest = 118,595, pure supervised CE — ZERO KD, ZERO test labels, ZERO extra inference layers):

  M0_raw_ctrl   : Raw 1-ch input {0, 0.5, 1}, diegrid_none init (control, matches official_raw_1ch ~0.7017)
  M1_bfd_white  : Pillar 1+2 ONLY — 3-ch Zero-Centered Bernoulli-Fisher Field [Delta_raw, Z_abs, Z_rel]
                  using contamination-resistant Empirical-Bayes unlabeled baseline pi_p^EB(y,x), NO transport.
  M2_bfd_full   : Pillar 1+2+3 FULL — BFD Field + Counterfactual Native-Die Bernoulli Product-Transport do(p <- p')
                  (diegrid_none init).
  M2_bfd_scratch: Pillar 1+2+3 FULL trained strictly FROM SCRATCH (0 SSL pretraining).

Every BFD model is evaluated under ALL 3 deployment regimes without retraining:
  (a) Archive Unlabeled Baseline (638,507 unlabeled pool, same data access as DP-KD / WaPIRL)
  (b) Zero-Archive Single-Lot K=25 (only 25 unlabeled wafers of the test product, 0 historical archive)
  (c) Single-Wafer Online K=1 (pure single-wafer fallback pi_single, 0 other wafers)
Plus exact head-to-head on R_test n OffTest (11,826), Empty-Wafer OOD FAR (10,000),
Seen vs Unseen Product split, and Spearman corr(P_train(defect|prod), OffTest FAR).
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, unpack2bit
from wafer.engine import BalancedSampler, set_seed

NONE_IDX = CLASSES.index("none")
SCRATCH_IDX = CLASSES.index("Scratch")
RANDOM_IDX = CLASSES.index("Random")
NEARFULL_IDX = CLASSES.index("Near-full")


def make_official_split_from_arrays(labels_full: np.ndarray, off_full: np.ndarray, seed: int = 0):
    off_tr = np.nonzero((off_full == 1) & (labels_full >= 0))[0]
    off_te = np.nonzero((off_full == 2) & (labels_full >= 0))[0]
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(off_tr[labels_full[off_tr] == c])
        n_va = max(1, int(round(0.15 * len(idx))))
        va.append(idx[:n_va])
        tr.append(idx[n_va:])
    return np.concatenate(tr), np.concatenate(va), off_te


def make_labeled_subset(train_idx: np.ndarray, labels_full: np.ndarray, frac: float, seed: int = 0):
    if frac >= 1.0:
        return train_idx.copy()
    rng = np.random.default_rng(seed)
    out = []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(train_idx[labels_full[train_idx] == c])
        out.append(idx[: max(1, int(round(frac * len(idx))))])
    return np.concatenate(out)


def make_random_test_idx(labels_full: np.ndarray, seed: int = 0):
    rng = np.random.default_rng(seed)
    te = []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(np.nonzero(labels_full == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        n_va = int(round(0.1 * len(idx)))
        te.append(idx[n_tr + n_va :])
    return np.concatenate(te)


@torch.no_grad()
def compute_single_wafer_pi(fail: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """K=1 graceful fallback: 25th percentile of valid-normalized 9x9 local fail density, clamped [0.01, 0.25]."""
    v = valid.float()
    f = fail.float() * v
    num = F.avg_pool2d(f, kernel_size=9, stride=1, padding=4)
    den = F.avg_pool2d(v, kernel_size=9, stride=1, padding=4).clamp_min(1e-3)
    lfr = num / den
    B = fail.shape[0]
    lfr_flat = torch.where(v > 0.5, lfr, torch.full_like(lfr, 2.0)).reshape(B, -1)
    sorted_lfr, _ = torch.sort(lfr_flat, dim=1)
    n_val = v.reshape(B, -1).sum(dim=1).long().clamp_min(4)
    k_idx = (n_val // 4).clamp(min=0, max=9215)
    p25 = sorted_lfr.gather(1, k_idx[:, None]).clamp(0.01, 0.25)
    return p25[:, :, None, None] * v


@torch.no_grad()
def compute_bfd_field(fail: torch.Tensor, valid: torch.Tensor, pi_map: torch.Tensor) -> torch.Tensor:
    """Exact 3-channel Zero-Centered Bernoulli-Fisher Sufficient Field: [Delta_raw, Z_abs, Z_rel].
    Under H0 (normal wafer of ANY product p): E[Delta_raw]=0, E[Z_abs]=0, E[Z_rel]=0 at every die.
    """
    v = valid.float()
    f = fail.float() * v
    pi = pi_map.float().clamp(0.0, 0.995) * v

    # ch0: Absolute excess probability amplitude (preserves Edge-Ring / Near-full rim amplitude)
    d_raw = (f - pi) * v

    # ch1: Fisher-score standardized surprise (amplifies Scratch / Loc / Center; suppresses dead PCM dies)
    sd_abs = torch.sqrt((pi * (1.0 - pi)).clamp(0.01, 0.25))
    z_abs = ((f - pi) / sd_abs).clamp(-6.0, 6.0) * (v / 3.0)

    # ch2: Yield-drift-invariant spatial geometry (orthogonal to uniform lot/wafer yield fluctuations)
    n_v = v.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    fr_i = f.sum(dim=(2, 3), keepdim=True) / n_v
    pi_bar = (pi.sum(dim=(2, 3), keepdim=True) / n_v).clamp_min(0.005)
    pi_rel = (pi * (fr_i / pi_bar)).clamp(0.0, 0.995) * v
    sd_rel = torch.sqrt((pi_rel * (1.0 - pi_rel)).clamp(0.01, 0.25))
    z_rel = torch.where(fr_i > 1e-6, ((f - pi_rel) / sd_rel).clamp(-6.0, 6.0) * (v / 3.0), torch.zeros_like(f))

    return torch.cat([d_raw, z_abs, z_rel], dim=1)


@torch.no_grad()
def lookup_pi_batch(
    fail: torch.Tensor,
    valid: torch.Tensor,
    pids: torch.Tensor,
    pi_table: torch.Tensor,
    n_eff_table: torch.Tensor,
    force_k1: bool = False,
) -> torch.Tensor:
    """Fetch product baseline pi_p^EB(y,x), falling back smoothly to single-wafer pi_single when n_eff == 0."""
    if force_k1:
        return compute_single_wafer_pi(fail, valid)
    has_pi = (pids >= 0)
    safe_pids = pids.clamp_min(0)
    neff = torch.where(has_pi, n_eff_table[safe_pids], torch.zeros_like(pids))
    use_pop = neff > 0
    pi_pop = pi_table[safe_pids].unsqueeze(1).float() * (1.0 / 255.0)
    if use_pop.all():
        return pi_pop * valid.float()
    pi_s = compute_single_wafer_pi(fail, valid)
    return torch.where(use_pop[:, None, None, None], pi_pop * valid.float(), pi_s)


def _d4_random_tensor(x: torch.Tensor) -> torch.Tensor:
    """Independent random D4 (rot90 + hflip) per sample in (B, C, H, W)."""
    B = x.shape[0]
    out = x.clone()
    ks = torch.randint(0, 4, (B,), device=x.device)
    flips = torch.randint(0, 2, (B,), device=x.device).bool()
    for k in (1, 2, 3):
        m = ks == k
        if m.any():
            out[m] = torch.rot90(out[m], k, dims=(-2, -1))
    if flips.any():
        out[flips] = out[flips].flip(-1)
    return out


@torch.no_grad()
def extract_excess_defect_field(
    fail: torch.Tensor,
    valid: torch.Tensor,
    pi_src: torch.Tensor,
    y: torch.Tensor,
    ones5: torch.Tensor,
) -> torch.Tensor:
    """Extract denoised positive excess defect probability field s_i(u) in [0, 1] per class physics."""
    v = valid.float()
    e = (fail.float() - pi_src.float()).clamp_min(0.0) * v
    nb5_mean = F.avg_pool2d(e, kernel_size=5, stride=1, padding=2)
    nb3_mean = F.avg_pool2d(e, kernel_size=3, stride=1, padding=1)
    nb5_cnt = F.conv2d((e > 0.05).float(), ones5, padding=2)

    # Localized / ring / center blobs: suppress isolated single-die background speckles
    w_loc = (nb5_mean / 0.16).clamp(0.0, 1.0)
    s_blob = ((0.60 * e + 0.40 * nb3_mean) * w_loc).clamp(0.0, 1.0)

    # Scratch: preserve thin 1-die curvilinear chains (>=1 other positive neighbor in 5x5)
    s_scratch = (e * (nb5_cnt >= 1.5).float()).clamp(0.0, 1.0)

    # Random / Near-full: global excess probability across valid disk
    n_v = v.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    e_glob = (e.sum(dim=(2, 3), keepdim=True) / n_v).clamp(0.0, 1.0).expand_as(e)

    is_scr = (y == SCRATCH_IDX)[:, None, None, None]
    is_glob = ((y == RANDOM_IDX) | (y == NEARFULL_IDX))[:, None, None, None]
    s = torch.where(is_glob, e_glob, torch.where(is_scr, s_scratch, s_blob))
    return s


@torch.no_grad()
def counterfactual_transport_batch(
    raw: torch.Tensor,
    y: torch.Tensor,
    pids: torch.Tensor,
    pi_table: torch.Tensor,
    valid_table: torch.Tensor,
    n_eff_table: torch.Tensor,
    rep_idx_table: torch.Tensor,
    prod_h_table: torch.Tensor,
    clean_bank_pids: torch.Tensor,
    clean_bank_cdf: torch.Tensor,
    tr_def_clean_pids: torch.Tensor,
    ones5: torch.Tensor,
    p_cf_none: float = 0.55,
    p_cf_def: float = 0.50,
) -> torch.Tensor:
    """Pillar 3: Counterfactual Native-Die Bernoulli Product-Transport do(p <- p').
    Returns 3-channel whitened field phi (B, 3, 96, 96) in native orientation (before D4 aug).
    """
    device = raw.device
    B = raw.shape[0]
    valid = (raw > 0.5)
    fail = (raw > 1.5)
    pi_src = lookup_pi_batch(fail, valid, pids, pi_table, n_eff_table, force_k1=False)

    # Default: real whitened field
    phi = compute_bfd_field(fail, valid, pi_src)

    is_none = (y == NONE_IDX)
    is_def = ~is_none
    r_u = torch.rand(B, device=device)

    # --- Half 3a: Exact Native-Die Bernoulli `none` Counterfactuals on ALL products ---
    m_cf_n = is_none & (r_u < p_cf_none)
    if m_cf_n.any():
        idx_n = torch.nonzero(m_cf_n, as_tuple=False).squeeze(1)
        nn_cnt = len(idx_n)
        # 50% from OffTrain defect products (directly destroys 100%-defect silhouette shortcuts!),
        # 50% from general clean fab product bank
        use_trdef = (torch.rand(nn_cnt, device=device) < 0.50) & (len(tr_def_clean_pids) > 0)
        p_gen = clean_bank_pids[torch.searchsorted(clean_bank_cdf, torch.rand(nn_cnt, device=device)).clamp(max=len(clean_bank_pids) - 1)]
        if len(tr_def_clean_pids) > 0:
            p_trd = tr_def_clean_pids[torch.randint(0, len(tr_def_clean_pids), (nn_cnt,), device=device)]
            tgt_p = torch.where(use_trdef, p_trd, p_gen)
        else:
            tgt_p = p_gen

        pi_t = pi_table[tgt_p].unsqueeze(1).float() * (1.0 / 255.0)
        val_t = valid_table[tgt_p].unsqueeze(1).float()
        rep_t = rep_idx_table[tgt_p].long()  # (nn_cnt, 9216)

        # Mild uniform wafer-to-wafer yield drift gamma ~ Uniform(0.70, 1.35)
        gamma = (0.70 + 0.65 * torch.rand((nn_cnt, 1, 1, 1), device=device))
        q = (gamma * pi_t).clamp(0.0, 0.99)
        u_draw = torch.rand((nn_cnt, 9216), device=device).gather(1, rep_t)
        q_die = q.reshape(nn_cnt, 9216).gather(1, rep_t)
        fail_syn = (u_draw < q_die).reshape(nn_cnt, 1, 96, 96).float() * val_t
        phi[idx_n] = compute_bfd_field(fail_syn > 0.5, val_t > 0.5, pi_t)

    # --- Half 3b: Exact Native-Die Bernoulli Defect Transport onto Target Products p' ---
    m_cf_d = is_def & (r_u < p_cf_def)
    if m_cf_d.any():
        idx_d = torch.nonzero(m_cf_d, as_tuple=False).squeeze(1)
        nd_cnt = len(idx_d)
        tgt_p = clean_bank_pids[torch.searchsorted(clean_bank_cdf, torch.rand(nd_cnt, device=device)).clamp(max=len(clean_bank_pids) - 1)]

        pi_t = pi_table[tgt_p].unsqueeze(1).float() * (1.0 / 255.0)
        val_t = valid_table[tgt_p].unsqueeze(1).float()
        rep_t = rep_idx_table[tgt_p].long()

        y_d = y[idx_d]
        s_src = extract_excess_defect_field(fail[idx_d], valid[idx_d], pi_src[idx_d], y_d, ones5)
        s_rot = _d4_random_tensor(s_src)

        # Protect thin Scratches when transporting onto coarse small-die products (h' < 42)
        small_scr = (y_d == SCRATCH_IDX) & (prod_h_table[tgt_p] < 42)
        if small_scr.any():
            s_dil = F.max_pool2d(s_rot, kernel_size=3, stride=1, padding=1)
            s_rot = torch.where(small_scr[:, None, None, None], s_dil, s_rot)

        # Contrast variation alpha ~ U(0.50, 1.0) (Near-full keeps >=0.85 so it stays Near-full)
        alpha_base = 0.50 + 0.50 * torch.rand((nd_cnt, 1, 1, 1), device=device)
        alpha_nf = 0.85 + 0.15 * torch.rand((nd_cnt, 1, 1, 1), device=device)
        alpha = torch.where((y_d == NEARFULL_IDX)[:, None, None, None], alpha_nf, alpha_base)
        gamma = 0.80 + 0.45 * torch.rand((nd_cnt, 1, 1, 1), device=device)

        bg = (gamma * pi_t).clamp(0.0, 0.99)
        q = (bg + (1.0 - bg) * alpha * s_rot).clamp(0.0, 1.0)
        u_draw = torch.rand((nd_cnt, 9216), device=device).gather(1, rep_t)
        q_die = q.reshape(nd_cnt, 9216).gather(1, rep_t)
        fail_syn = (u_draw < q_die).reshape(nd_cnt, 1, 96, 96).float() * val_t
        phi[idx_d] = compute_bfd_field(fail_syn > 0.5, val_t > 0.5, pi_t)

    return phi


def build_wmr131k_bfd(in_ch: int, enc_ckpt: str | None, device: torch.device) -> nn.Module:
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=in_ch).to(device)
    if enc_ckpt is not None and os.path.exists(enc_ckpt):
        sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
        if isinstance(sd, dict):
            for k in ("encoder", "model", "state_dict"):
                if k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
        sd = dict(sd)
        w1 = sd.get("body.s1_c1.weight")
        if in_ch == 3 and w1 is not None and w1.shape[1] == 1:
            w3 = torch.zeros(w1.shape[0], 3, w1.shape[2], w1.shape[3], dtype=w1.dtype, device=w1.device)
            w3[:, 0:1] = 0.5 * w1
            w3[:, 1:2] = 0.5 * w1
            w3[:, 2:3] = 0.05 * w1
            sd["body.s1_c1.weight"] = w3
        missing, unexpected = m.load_state_dict(sd, strict=False)
        print(f"  [Load Init] {os.path.basename(enc_ckpt)} (in_ch={in_ch}) -> missing={missing} | unexpected={unexpected}", flush=True)
    else:
        print(f"  [Init] wmr131k_rzp (in_ch={in_ch}) FROM SCRATCH", flush=True)
    return m


def make_cosine_scheduler(opt, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


@torch.no_grad()
def predict_probs_bfd(
    model: nn.Module,
    packed_sub: np.ndarray,
    pids_sub: np.ndarray,
    mode: str,
    pi_table: torch.Tensor,
    n_eff_table: torch.Tensor,
    device: torch.device,
    force_k1: bool = False,
    bs: int = 512,
) -> np.ndarray:
    model.eval()
    n = len(packed_sub)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        p = torch.from_numpy(np.array(packed_sub[i : i + bs], copy=True)).to(device, non_blocking=True)
        raw = unpack2bit(p)
        if mode == "raw":
            x = wm.to_input(raw)
        else:
            pid_b = torch.from_numpy(pids_sub[i : i + bs]).to(device=device, dtype=torch.long)
            valid = raw > 0.5
            fail = raw > 1.5
            pi_b = lookup_pi_batch(fail, valid, pid_b, pi_table, n_eff_table, force_k1=force_k1)
            x = compute_bfd_field(fail, valid, pi_b)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out[i : i + bs] = F.softmax(model(x).float(), dim=1).cpu().numpy()
    return out


def compute_detailed_metrics(y_true: np.ndarray, probs: np.ndarray, compute_auc: bool = True) -> dict:
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, preds, labels=list(range(NUM_CLASSES)))
    f1s = f1_score(y_true, preds, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    per_cls = {}
    aurocs, auprcs = [], []
    for c, name in enumerate(CLASSES):
        sup = int(cm[c].sum())
        pcnt = int(cm[:, c].sum())
        tp = int(cm[c, c])
        ent = {
            "support": sup,
            "recall": round(float(tp / sup), 4) if sup > 0 else None,
            "precision": round(float(tp / pcnt), 4) if pcnt > 0 else None,
            "f1": round(float(f1s[c]), 4),
            "to_none": int(cm[c, NONE_IDX]) if c != NONE_IDX else 0,
            "from_none": int(cm[NONE_IDX, c]) if c != NONE_IDX else 0,
        }
        if compute_auc and sup > 0 and sup < len(y_true):
            yb = (y_true == c).astype(np.int32)
            auc = float(roc_auc_score(yb, probs[:, c]))
            ap = float(average_precision_score(yb, probs[:, c]))
            ent["auroc"] = round(auc, 4)
            ent["auprc"] = round(ap, 4)
            aurocs.append(auc)
            auprcs.append(ap)
        per_cls[name] = ent

    def_m = y_true != NONE_IDX
    pred_d = preds != NONE_IDX
    return {
        "n": int(len(y_true)),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_f1_def8": round(float(np.mean(f1s[:8])), 4),
        "scratch_f1": round(float(f1s[SCRATCH_IDX]), 4),
        "mean_auroc": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "mean_auprc": round(float(np.mean(auprcs)), 4) if auprcs else None,
        "d_correct": int((def_m & (y_true == preds)).sum()),
        "d_to_n": int((def_m & (~pred_d)).sum()),
        "d_to_d": int((def_m & pred_d & (y_true != preds)).sum()),
        "n_to_d": int(((~def_m) & pred_d).sum()),
        "s_to_none": int(cm[SCRATCH_IDX, NONE_IDX]),
        "none_to_s": int(cm[NONE_IDX, SCRATCH_IDX]),
        "per_class": per_cls,
        "confusion": cm.tolist(),
    }


def compute_prod_prior_far_corr(y_te, preds_te, pids_te, tr_p_def_rate: dict) -> dict:
    te_by_p = defaultdict(list)
    for i, pid in enumerate(pids_te):
        te_by_p[int(pid)].append(i)
    xs, ys = [], []
    for pid, p_tr_d in tr_p_def_rate.items():
        idxs = te_by_p.get(pid, [])
        if len(idxs) < 20:
            continue
        ia = np.array(idxs, dtype=np.int32)
        non_m = y_te[ia] == NONE_IDX
        if non_m.sum() < 10:
            continue
        xs.append(p_tr_d)
        ys.append(float((preds_te[ia[non_m]] != NONE_IDX).mean()))
    if len(xs) < 5:
        return {"n": len(xs), "spearman_r": None, "spearman_p": None}
    sr, sp = spearmanr(xs, ys)
    return {"n": len(xs), "spearman_r": round(float(sr), 4), "spearman_p": round(float(sp), 5)}


def run_smoke_test(device: torch.device):
    print("=== CPU/GPU SMOKE TEST (BFD: Field + Native-Die Counterfactual Transport + Grad Check) ===", flush=True)
    torch.manual_seed(0)
    B = 8
    raw = torch.randint(1, 3, (B, 1, 96, 96), device=device).float()
    raw[:, :, :4, :] = 0.0
    valid = raw > 0.5
    fail = raw > 1.5
    pi_t = torch.full((4, 96, 96), 30, dtype=torch.uint8, device=device)
    val_t = torch.ones((4, 96, 96), dtype=torch.uint8, device=device)
    val_t[:, :4, :] = 0
    neff_t = torch.tensor([100, 100, 0, 50], dtype=torch.int32, device=device)
    # Build exact 26x26 rep_idx
    ri = ((np.arange(96) + 0.5) * 26 / 96.0).astype(int)
    fr = {v: list(ri).index(v) for v in set(ri)}
    rep_r = np.array([fr[v] for v in ri])
    rep_26 = (rep_r[:, None] * 96 + rep_r[None, :]).reshape(-1)
    rep_t = torch.from_numpy(np.tile(rep_26, (4, 1))).to(device=device, dtype=torch.int16)
    h_t = torch.tensor([26, 30, 40, 26], dtype=torch.int32, device=device)
    pids = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long, device=device)
    y = torch.tensor([0, 2, 4, 6, 8, 8, 5, 7], dtype=torch.long, device=device)
    ones5 = torch.ones((1, 1, 5, 5), device=device)
    clean_p = torch.tensor([0, 1, 3], dtype=torch.long, device=device)
    clean_cdf = torch.tensor([0.33, 0.67, 1.0], device=device)

    phi = counterfactual_transport_batch(
        raw, y, pids, pi_t, val_t, neff_t, rep_t, h_t, clean_p, clean_cdf, clean_p, ones5, p_cf_none=1.0, p_cf_def=1.0
    )
    assert phi.shape == (B, 3, 96, 96) and torch.isfinite(phi).all(), "Bad phi shape/finiteness"

    # Empty wafer check: all values <= 0
    raw_emp = torch.ones((2, 1, 96, 96), device=device)
    raw_emp[:, :, :4, :] = 0.0
    pi_emp = lookup_pi_batch(raw_emp > 1.5, raw_emp > 0.5, torch.tensor([0, 2], device=device), pi_t, neff_t)
    phi_emp = compute_bfd_field(raw_emp > 1.5, raw_emp > 0.5, pi_emp)
    assert phi_emp.max().item() <= 1e-6, f"Empty wafer positive value: {phi_emp.max().item()}"

    # Model forward + backward grad check
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=3).to(device)
    lg = m(phi)
    loss = F.cross_entropy(lg, y)
    assert torch.isfinite(loss)
    loss.backward()
    gn = max(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert gn > 0, "Zero gradient!"
    print(f"  Smoke test PASSED: phi={tuple(phi.shape)}, emp_max={phi_emp.max().item():.4f}, loss={loss.item():.4f}, grad={gn:.4f}", flush=True)


def run_one_experiment(
    tag: str,
    mode: str,  # "raw" | "bfd_white" | "bfd_full"
    init_mode: str,  # "diegrid" | "scratch"
    packed_lab: np.ndarray,
    labels_lab: np.ndarray,
    pids_lab: np.ndarray,
    lab_l: np.ndarray,
    va_l: np.ndarray,
    te_l: np.ndarray,
    seen_te_mask: np.ndarray,
    rte_offte_pos: np.ndarray,
    tr_p_def_rate: dict,
    emp_packed: np.ndarray,
    emp_pids: np.ndarray,
    pi_arch_gpu: torch.Tensor,
    valid_gpu: torch.Tensor,
    neff_arch_gpu: torch.Tensor,
    pi_lot25_gpu: torch.Tensor,
    neff_lot25_gpu: torch.Tensor,
    rep_idx_gpu: torch.Tensor,
    prod_h_gpu: torch.Tensor,
    clean_bank_pids: torch.Tensor,
    clean_bank_cdf: torch.Tensor,
    tr_def_clean_pids: torch.Tensor,
    enc_ckpt: str,
    out_dir: str,
    epochs: int,
    steps_per_ep: int,
    seed: int,
    device: torch.device,
):
    set_seed(seed)
    in_ch = 1 if mode == "raw" else 3
    model = build_wmr131k_bfd(in_ch, enc_ckpt if init_mode == "diegrid" else None, device)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = make_cosine_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_steps=5 * steps_per_ep)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    lab_sampler = BalancedSampler(labels_lab[lab_l], power=0.35, seed=seed)
    ones5 = torch.ones((1, 1, 5, 5), device=device)

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    last_path = os.path.join(out_dir, f"{tag}_last.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [{tag}] mode={mode} init={init_mode} params={n_params:,} n_lab={len(lab_l)} ===", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            l_pos = lab_l[lab_sampler(256)]
            y_b = torch.from_numpy(labels_lab[l_pos]).to(device=device, dtype=torch.long)
            p_b = torch.from_numpy(np.array(packed_lab[l_pos], copy=True)).to(device, non_blocking=True)
            raw_b = unpack2bit(p_b)

            with torch.no_grad():
                if mode == "raw":
                    x_b = wm.to_input(A.hflip(A.rotate(raw_b)))
                elif mode == "bfd_white":
                    pid_b = torch.from_numpy(pids_lab[l_pos]).to(device=device, dtype=torch.long)
                    valid_b = raw_b > 0.5
                    fail_b = raw_b > 1.5
                    pi_b = lookup_pi_batch(fail_b, valid_b, pid_b, pi_arch_gpu, neff_arch_gpu, force_k1=False)
                    phi_b = compute_bfd_field(fail_b, valid_b, pi_b)
                    x_b = A.hflip(A.rotate(phi_b))
                elif mode == "bfd_full":
                    pid_b = torch.from_numpy(pids_lab[l_pos]).to(device=device, dtype=torch.long)
                    phi_b = counterfactual_transport_batch(
                        raw_b, y_b, pid_b,
                        pi_arch_gpu, valid_gpu, neff_arch_gpu, rep_idx_gpu, prod_h_gpu,
                        clean_bank_pids, clean_bank_cdf, tr_def_clean_pids, ones5,
                        p_cf_none=0.55, p_cf_def=0.50,
                    )
                    x_b = A.hflip(A.rotate(phi_b))
                else:
                    raise ValueError(mode)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg = model(x_b)
                loss = criterion(lg, y_b)
            scaler.scale(loss).backward()
            sb = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= sb:
                sched.step()
            tot_loss += float(loss.item())

        va_pr = predict_probs_bfd(model, packed_lab[va_l], pids_lab[va_l], mode, pi_arch_gpu, neff_arch_gpu, device)
        va_f1 = float(f1_score(labels_lab[va_l], va_pr.argmax(axis=1), average="macro", zero_division=0))
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, epochs):
            print(f"  ep={ep:2d}/{epochs} loss={tot_loss/steps_per_ep:.4f} val={va_f1:.4f} best={best_val_f1:.4f} (ep={best_ep})", flush=True)

    torch.save(model.state_dict(), last_path)
    train_sec = round(time.time() - t0, 1)

    # Full Evaluation on BOTH best_val ckpt AND last_ep=60 ckpt!
    y_va = labels_lab[va_l]
    y_te = labels_lab[te_l]
    pids_te = pids_lab[te_l]
    res = {"tag": tag, "mode": mode, "init": init_mode, "params": n_params, "best_ep": best_ep, "train_sec": train_sec}

    for ck_name, ck_path in [("best_val", best_path), ("last_ep", last_path)]:
        model.load_state_dict(torch.load(ck_path, map_location=device, weights_only=True), strict=True)
        model.eval()
        va_pr = predict_probs_bfd(model, packed_lab[va_l], pids_lab[va_l], mode, pi_arch_gpu, neff_arch_gpu, device)
        te_pr_arch = predict_probs_bfd(model, packed_lab[te_l], pids_te, mode, pi_arch_gpu, neff_arch_gpu, device)

        m_va = compute_detailed_metrics(y_va, va_pr, compute_auc=(ck_name == "best_val"))
        m_te_arch = compute_detailed_metrics(y_te, te_pr_arch, compute_auc=(ck_name == "best_val"))
        m_seen = compute_detailed_metrics(y_te[seen_te_mask], te_pr_arch[seen_te_mask], compute_auc=False)
        m_unseen = compute_detailed_metrics(y_te[~seen_te_mask], te_pr_arch[~seen_te_mask], compute_auc=False)
        m_rte = compute_detailed_metrics(y_te[rte_offte_pos], te_pr_arch[rte_offte_pos], compute_auc=(ck_name == "best_val"))
        pcorr = compute_prod_prior_far_corr(y_te, te_pr_arch.argmax(axis=1), pids_te, tr_p_def_rate)

        # Empty-Wafer OOD FAR (10,000 empty wafers)
        emp_pr = predict_probs_bfd(model, emp_packed, emp_pids, mode, pi_arch_gpu, neff_arch_gpu, device)
        emp_pred = emp_pr.argmax(axis=1)
        emp_far = round(100.0 * float((emp_pred != NONE_IDX).mean()), 3)
        emp_sfar = int((emp_pred == SCRATCH_IDX).sum())

        block = {
            "val": m_va,
            "test_archive": m_te_arch,
            "test_seen_hwd": m_seen,
            "test_unseen_hwd": m_unseen,
            "rtest_cap_offtest": m_rte,
            "prod_prior_far_corr": pcorr,
            "empty_wafer_ood": {"n": int(len(emp_packed)), "far_pct": emp_far, "n_alarm": int((emp_pred != NONE_IDX).sum()), "n_scratch_alarm": emp_sfar},
        }

        # Zero-Archive Single-Lot K=25 and Single-Wafer K=1 evaluations for BFD modes!
        if mode != "raw":
            te_pr_lot25 = predict_probs_bfd(model, packed_lab[te_l], pids_te, mode, pi_lot25_gpu, neff_lot25_gpu, device)
            block["test_lot25"] = compute_detailed_metrics(y_te, te_pr_lot25, compute_auc=(ck_name == "best_val"))
            block["rtest_cap_offtest_lot25"] = compute_detailed_metrics(y_te[rte_offte_pos], te_pr_lot25[rte_offte_pos], compute_auc=False)
            if ck_name == "best_val":
                te_pr_k1 = predict_probs_bfd(model, packed_lab[te_l], pids_te, mode, pi_arch_gpu, neff_arch_gpu, device, force_k1=True)
                block["test_k1_fallback"] = compute_detailed_metrics(y_te, te_pr_k1, compute_auc=False)

        res[ck_name] = block

    bv = res["best_val"]
    le = res["last_ep"]
    lot25_s = f" | Lot25={bv['test_lot25']['macro_f1']:.4f} | K1={bv['test_k1_fallback']['macro_f1']:.4f}" if mode != "raw" else ""
    print(
        f"-> [{tag}] BEST(ep={best_ep}): Val={bv['val']['macro_f1']:.4f} | "
        f"Test(Arch)={bv['test_archive']['macro_f1']:.4f} (AP={bv['test_archive']['mean_auprc']}, "
        f"S={bv['test_archive']['scratch_f1']:.4f}, d_ok={bv['test_archive']['d_correct']}, "
        f"d2n={bv['test_archive']['d_to_n']}, d2d={bv['test_archive']['d_to_d']}, n2d={bv['test_archive']['n_to_d']}) | "
        f"R_te∩OffTe={bv['rtest_cap_offtest']['macro_f1']:.4f}{lot25_s} | "
        f"Seen={bv['test_seen_hwd']['macro_f1']:.4f} Unseen={bv['test_unseen_hwd']['macro_f1']:.4f} | "
        f"EmpFAR={bv['empty_wafer_ood']['far_pct']:.2f}% | PCorr={bv['prod_prior_far_corr']['spearman_r']} | "
        f"LAST(ep={epochs})={le['test_archive']['macro_f1']:.4f} ({train_sec}s)",
        flush=True,
    )

    out_json = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Directory with bfd_baseline_bank.npz, bfd_labeled_meta.npz, packed_labeled_172950.bin.gz")
    ap.add_argument("--out_dir", default="/content/bfd_results")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps_per_ep", type=int, default=56)
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", nargs="+", default=["M0_raw_ctrl", "M1_bfd_white", "M2_bfd_full", "M2_bfd_scratch"])
    ap.add_argument("--smoke_only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BFD Stage-1] device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)
    run_smoke_test(device)
    if args.smoke_only:
        return

    os.makedirs(args.out_dir, exist_ok=True)
    t_load = time.time()

    # Load compact bundle
    bank = np.load(os.path.join(args.data_dir, "bfd_baseline_bank.npz"))
    meta = np.load(os.path.join(args.data_dir, "bfd_labeled_meta.npz"))
    with gzip.open(os.path.join(args.data_dir, "packed_labeled_172950.bin.gz"), "rb") as gzf:
        raw_bytes = gzf.read()
    packed_lab = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(172950, 96, 24).copy()
    del raw_bytes

    lab_global = meta["lab_global"]
    labels_lab = meta["labels_lab"].astype(np.int64)
    off_lab = meta["off_lab"]
    pids_lab = meta["lab_prod_ids"].astype(np.int64)
    emp_packed = meta["emp_packed"]
    emp_pids = meta["emp_prod_ids"].astype(np.int64)

    # Reconstruct exact Official Split & Random Test intersection
    labels_full = np.full(811457, -1, dtype=np.int64)
    labels_full[lab_global] = labels_lab
    off_full = np.zeros(811457, dtype=np.uint8)
    off_full[lab_global] = off_lab

    g2l = np.full(811457, -1, dtype=np.int32)
    g2l[lab_global] = np.arange(172950, dtype=np.int32)

    tr_g, va_g, te_g = make_official_split_from_arrays(labels_full, off_full, seed=0)
    lab_g_sel = make_labeled_subset(tr_g, labels_full, frac=args.frac, seed=args.seed)
    lab_l = g2l[lab_g_sel]
    va_l = g2l[va_g]
    te_l = g2l[te_g]

    # Exact R_test n OffTest positions inside te_l
    r_te_g = make_random_test_idx(labels_full, seed=0)
    r_te_offte_g = r_te_g[off_full[r_te_g] == 2]
    te_l_to_pos = {int(li): idx for idx, li in enumerate(te_l)}
    rte_offte_pos = np.array([te_l_to_pos[int(g2l[gi])] for gi in r_te_offte_g], dtype=np.int32)

    # Seen vs Unseen (h,w,dies) relative to ALL Official Training (matching Axis 2!)
    off_tr_all_l = g2l[np.nonzero((off_full == 1) & (labels_full >= 0))[0]]
    seen_pids = set(pids_lab[off_tr_all_l].tolist())
    seen_te_mask = np.array([int(p) in seen_pids for p in pids_lab[te_l]], dtype=bool)

    # Training product defect rates (for Axis 4 product-prior FAR correlation check)
    tr_p_tot = defaultdict(int)
    tr_p_def = defaultdict(int)
    for li in off_tr_all_l:
        pid = int(pids_lab[li])
        tr_p_tot[pid] += 1
        if labels_lab[li] != NONE_IDX:
            tr_p_def[pid] += 1
    tr_p_def_rate = {pid: tr_p_def[pid] / tot for pid, tot in tr_p_tot.items() if tot >= 20}

    # Upload baseline tables to GPU (~15 MB total!)
    pi_arch_u8 = bank["pi_arch_u8"]
    valid_u8 = bank["valid_u8"]
    neff_arch = bank["n_eff_arch"]
    contam_arch = bank["contam_arch"]
    n_unlab_cnt = bank["n_unlab_cnt"]

    pi_arch_gpu = torch.from_numpy(pi_arch_u8).to(device)
    valid_gpu = torch.from_numpy(valid_u8).to(device)
    neff_arch_gpu = torch.from_numpy(neff_arch).to(device)
    pi_lot25_gpu = torch.from_numpy(bank["pi_lot25_u8"]).to(device)
    neff_lot25_gpu = torch.from_numpy(bank["n_eff_lot25"]).to(device)
    rep_idx_gpu = torch.from_numpy(bank["rep_idx"]).to(device)
    prod_h_gpu = torch.from_numpy(bank["prod_hwd"][:, 0]).to(device)

    # Clean Target Product Bank for Pillar 3 (STRICTLY from unlabeled pool stats, ZERO test knowledge!)
    clean_mask = (neff_arch >= 20) & (contam_arch == 0) & (valid_u8.sum(axis=(1, 2)) > 100)
    # Require non-trivial baseline mean >= 0.005 so we don't pick dead-empty products
    for pid in np.nonzero(clean_mask)[0]:
        v = valid_u8[pid] > 0
        if (pi_arch_u8[pid][v].mean() / 255.0) < 0.005:
            clean_mask[pid] = False
    clean_pids_np = np.nonzero(clean_mask)[0]
    w_clean = (np.maximum(n_unlab_cnt[clean_pids_np], 1).astype(np.float64)) ** 0.35
    cdf_clean = np.cumsum(w_clean) / w_clean.sum()
    clean_bank_pids = torch.from_numpy(clean_pids_np).to(device=device, dtype=torch.long)
    clean_bank_cdf = torch.from_numpy(cdf_clean.astype(np.float32)).to(device)

    # Subset of clean_bank_pids that appear as DEFECTS in lab_l (4,620 labeled training wafers)
    lab_def_pids = set(pids_lab[lab_l[labels_lab[lab_l] != NONE_IDX]].tolist())
    tr_def_clean_np = np.array([p for p in clean_pids_np if int(p) in lab_def_pids], dtype=np.int64)
    tr_def_clean_pids = torch.from_numpy(tr_def_clean_np).to(device=device, dtype=torch.long)

    print(
        f"[Loaded in {time.time()-t_load:.1f}s] lab={len(lab_l):,} val={len(va_l):,} test={len(te_l):,} "
        f"R_te∩OffTe={len(rte_offte_pos):,} | clean_target_bank={len(clean_pids_np)} prods "
        f"(lab_def_clean={len(tr_def_clean_np)})",
        flush=True,
    )

    enc_ckpt = os.path.join(args.data_dir, "diegrid_none_s0_e50.pt")
    spec_map = {
        "M0_raw_ctrl": ("raw", "diegrid"),
        "M1_bfd_white": ("bfd_white", "diegrid"),
        "M2_bfd_full": ("bfd_full", "diegrid"),
        "M2_bfd_scratch": ("bfd_full", "scratch"),
    }

    summary = {}
    for cfg in args.configs:
        mode, init_m = spec_map[cfg]
        summary[cfg] = run_one_experiment(
            cfg, mode, init_m,
            packed_lab, labels_lab, pids_lab, lab_l, va_l, te_l, seen_te_mask, rte_offte_pos,
            tr_p_def_rate, emp_packed, emp_pids,
            pi_arch_gpu, valid_gpu, neff_arch_gpu, pi_lot25_gpu, neff_lot25_gpu,
            rep_idx_gpu, prod_h_gpu, clean_bank_pids, clean_bank_cdf, tr_def_clean_pids,
            enc_ckpt, args.out_dir, args.epochs, args.steps_per_ep, args.seed, device,
        )

    with open(os.path.join(args.out_dir, "stage1_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== ALL BFD STAGE-1 CONFIGS COMPLETED ===", flush=True)


if __name__ == "__main__":
    main()
