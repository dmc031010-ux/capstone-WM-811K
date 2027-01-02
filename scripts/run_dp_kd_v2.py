"""DP-KD v2: Complete 3-Channel Orthogonal Physical Decomposition Teacher + Physics-Routed Low-FR Distillation.

Fixes ALL 3 remaining gaps of DP-KD v1 while preserving 0% inference overhead (130,961 params, 0.056 ms/wafer 1-ch):
  1. Complete 3-Channel Offline Teacher (`Blindspot3ChWMRNet`):
       - ch0: raw wafer map `to_input(raw)` in {0, 0.5, 1} (initialized from `diegrid_none` 1-ch weights)
       - ch1: `tanh(Delta_radial / 2) * valid * non_empty` (localized/curvilinear systematic excess: Scratch, Loc, Edge-Loc)
       - ch2: `(p_bg(r) - p_glob).clamp(-1, 1) * valid * non_empty` (concentric radial excess: Edge-Ring, Center, Donut)
     Restores Edge-Ring/Center/Donut completely inside the offline teacher (discarded after KD -> 0% test overhead).
  2. Physics-Routed Low-FR Distillation (`--low_fr_ratio 0.05`):
       - FR > 2%        (95% of KD batch): 50/50 Orthogonal Dual-Physics (`0.5 * Raw + 0.5 * Blindspot-3ch`, C4 TTA)
       - 0 < FR <= 2%   (2.5% of KD batch): 100% Blindspot-3ch soft target (blocks Raw hallucinations, keeps thin Scratches)
       - FR == 0        (2.5% of KD batch): Soft zero-fail physical anchor (0.98 none + 0.0025/defect, smooth KL at T=2.0)
     Eliminates Unseen-Product OOD empty/near-empty false alarms in the 1-ch student without hard-CE Macro F1 penalty.
  3. Supports 3 Regimes:
       - `random`         : 5% Random Split (80/10/10, 6,919 labeled)
       - `strict_unseen`  : 0% Product Overlap across Blindspot teacher + KD + FT (strictly product-disjoint)
       - `official`       : Canonical WM-811K Official Split (Official Training 54,355 -> Official Test 118,595, 5% or 100%)
"""
import argparse
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from run_spwnet_bench import benchmark_latency_ms
from sp_wnet import optimize_class_scales
from scripts.run_blindspot_decompose import C4BlindspotNet
from scripts.run_blindspot_ood_bench import BlindspotWMRNet, eval_empty_wafer_far, load_baseline_1ch, make_unseen_product_split, precompute_sys_int8
from scripts.run_bsd_ssl import train_strict_blindspot_teacher
from scripts.run_dp_kd import c4_views, compute_strat_clean, make_unlab_weights_pow, predict_1ch_d4_ram, predict_2ch_d4_ram, predict_single, train_raw_b_teacher
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFICIAL_SPLIT_PATH = os.path.join(REPO, "results", "dp_kd_v2", "wm811k_official_split.npy")


@torch.no_grad()
def compute_2ch_phys(bs_net: C4BlindspotNet, raw_x: torch.Tensor) -> torch.Tensor:
    """Return exact C4-equivariant 2-channel physical decomposition (B, 2, 96, 96) in [-1, 1]:
       ch0 = tanh(Delta_radial / 2) * valid * non_empty   (localized/curvilinear)
       ch1 = (p_bg(r) - p_glob).clamp(-1, 1) * valid * non_empty (concentric radial)
    """
    delta, _, valid, fail, p_bg_r = bs_net(raw_x)
    vf = valid.float()
    ff = fail.float()
    n_v = vf.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
    p_glob = ff.sum(dim=(2, 3), keepdim=True) / n_v
    non_empty = (ff.sum(dim=(2, 3), keepdim=True) > 0.5).float()
    c_loc = torch.tanh(delta.float() * 0.5) * vf * non_empty
    c_rad = (p_bg_r.float() - p_glob).clamp(-1.0, 1.0) * vf * non_empty
    return torch.cat([c_loc, c_rad], dim=1)


class Blindspot3ChWMRNet(nn.Module):
    """Offline 3-channel Dual-Component Blindspot Teacher: [raw, Delta_radial, p_bg(r) - p_glob]."""

    def __init__(self, blindspot: C4BlindspotNet, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.blindspot = blindspot
        for p in self.blindspot.parameters():
            p.requires_grad_(False)
        self.blindspot.eval()
        self.net = wm.build_model("wmr131k_rzp", num_classes, in_ch=3)

    def train(self, mode: bool = True):
        super().train(mode)
        self.blindspot.eval()
        return self

    def load_diegrid_1ch(self, ckpt_path: str, device: torch.device):
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(sd, dict):
            for k in ("encoder", "model", "state_dict"):
                if k in sd and isinstance(sd[k], dict):
                    sd = sd[k]
                    break
        sd = dict(sd)
        w1 = sd.get("body.s1_c1.weight")
        if w1 is not None and w1.shape[1] == 1:
            w3 = torch.zeros(w1.shape[0], 3, w1.shape[2], w1.shape[3], dtype=w1.dtype)
            w3[:, 0:1] = w1
            sd["body.s1_c1.weight"] = w3
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        print(f"[Blindspot3Ch Load] {os.path.basename(ckpt_path)} -> missing={len(missing)} {missing} | unexpected={len(unexpected)} {unexpected}", flush=True)
        return missing, unexpected

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.shape[1] == 3:
            return self.net(x_in)
        with torch.no_grad():
            phys2 = compute_2ch_phys(self.blindspot, x_in * 2.0).to(x_in.dtype)
        return self.net(torch.cat([x_in, phys2], dim=1))


@torch.no_grad()
def precompute_phys2_int8(bs_net: C4BlindspotNet, ds: WM811K, indices: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    """Precompute 2-channel physical decomposition as int8 (scaled by 127) once."""
    bs_net.eval().to(device)
    n = len(indices)
    out = np.empty((n, 2, 96, 96), dtype=np.int8)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        raw = ds.fetch(indices[i : i + bs], device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            p2 = compute_2ch_phys(bs_net, raw)
        out[i : i + bs] = torch.round(p2.clamp(-1.0, 1.0) * 127.0).to(torch.int8).cpu().numpy()
    return out


def make_cached_predict_3ch(val_idx, val_p2_i8, test_idx, test_p2_i8):
    orig = T.predict_probs

    @torch.no_grad()
    def _predict(model, ds, idx, device, bs=512):
        cache = None
        if len(idx) == len(val_idx) and np.array_equal(idx, val_idx):
            cache = val_p2_i8
        elif len(idx) == len(test_idx) and np.array_equal(idx, test_idx):
            cache = test_p2_i8
        if cache is None or not isinstance(model, Blindspot3ChWMRNet):
            return orig(model, ds, idx, device)
        model.eval()
        probs = np.empty((len(idx), NUM_CLASSES), dtype=np.float32)
        use_amp = device.type == "cuda"
        for i in range(0, len(idx), bs):
            x0 = wm.to_input(ds.fetch(idx[i : i + bs], device))
            x12 = torch.from_numpy(np.array(cache[i : i + bs], copy=True)).to(device, non_blocking=True).float() * (1.0 / 127.0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs[i : i + bs] = F.softmax(model.net(torch.cat([x0, x12], dim=1)).float(), dim=1).cpu().numpy()
        return probs

    return _predict


@torch.no_grad()
def predict_3ch_c4_ram(ckpt_path: str, bs_net: C4BlindspotNet, packed_ram: np.ndarray, p2_i8: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    """Exact 4-view C4 TTA for Blindspot3ChWMRNet (exploiting exact C4 equivariance of both ch1 and ch2)."""
    m = Blindspot3ChWMRNet(bs_net, NUM_CLASSES).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        raw = unpack2bit(torch.from_numpy(packed_ram[i : i + bs]).to(device, non_blocking=True))
        x0 = wm.to_input(raw)
        x12 = torch.from_numpy(np.array(p2_i8[i : i + bs], copy=True)).to(device, non_blocking=True).float() * (1.0 / 127.0)
        x3 = torch.cat([x0, x12], dim=1)
        acc = torch.zeros((len(x0), NUM_CLASSES), device=device, dtype=torch.float32)
        for xv in c4_views(x3):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(m.net(xv).float(), dim=1)
        out[i : i + bs] = (acc / 4.0).cpu().numpy()
    return out


def extract_official_split(pkl_path: str, out_path: str):
    """Extract canonical WM-811K official split codes from LSWMD.pkl once: 0=unlabeled, 1=Training, 2=Test."""
    import pickle
    import pandas.core.indexes

    sys.modules.setdefault("pandas.indexes", pandas.core.indexes)
    print(f"[Extract Official Split] Loading {pkl_path} ...", flush=True)
    with open(pkl_path, "rb") as fh:
        df = pickle.load(fh, encoding="latin1")
    n = len(df)
    assert n == 811457, f"Unexpected row count: {n}"
    codes = np.zeros(n, dtype=np.uint8)
    tt = df["trianTestLabel"].values
    ft = df["failureType"].values
    del df
    for i in range(n):
        f_val = ft[i]
        if np.size(f_val) == 0:
            continue
        t_val = tt[i]
        if np.size(t_val) > 0:
            s = str(np.asarray(t_val).ravel()[0])
            if s == "Training":
                codes[i] = 1
            elif s == "Test":
                codes[i] = 2
    n_tr = int((codes == 1).sum())
    n_te = int((codes == 2).sum())
    print(f"[Official Split] Training={n_tr:,} (expected 54,355), Test={n_te:,} (expected 118,595), Unlabeled={(codes==0).sum():,}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.save(out_path, codes)
    print(f"[Saved] {out_path} ({codes.nbytes/1e3:.1f} KB)", flush=True)


def make_official_split(labels: np.ndarray, official_codes: np.ndarray, seed: int = 0):
    """Carve stratified 85/15 Train/Val strictly inside Official Training (54,355); Official Test (118,595) untouched."""
    off_tr = np.nonzero((official_codes == 1) & (labels >= 0))[0]
    off_te = np.nonzero((official_codes == 2) & (labels >= 0))[0]
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(NUM_CLASSES):
        idx = rng.permutation(off_tr[labels[off_tr] == c])
        n_va = max(1, int(round(0.15 * len(idx))))
        va.append(idx[:n_va])
        tr.append(idx[n_va:])
    return np.concatenate(tr), np.concatenate(va), off_te


def run_smoke_test(a):
    print("=== CPU SMOKE TEST (DP-KD v2: 3-ch Physical Teacher + Physics-Routed Low-FR KD) ===")
    torch.manual_seed(0)
    bs_net = C4BlindspotNet(width=24, shift=4, radial_bins=8).eval()
    with torch.no_grad():
        bs_net.head[-1].weight.normal_(0, 0.1)
        x = torch.randint(1, 3, (2, 1, 96, 96)).float()
        x[:, :, :4, :] = 0.0
        p2 = compute_2ch_phys(bs_net, x)
        assert p2.shape == (2, 2, 96, 96)
        # Exact C4 equivariance of BOTH ch0 (Delta_radial) AND ch1 (p_bg(r)-p_glob)
        p2_rot = compute_2ch_phys(bs_net, torch.rot90(x, 1, (-2, -1)))
        d_c4 = (torch.rot90(p2, 1, (-2, -1)) - p2_rot).abs().max().item()
        assert d_c4 < 1e-5, f"3-ch C4 equivariance broken: {d_c4}"
        # Empty wafer -> exact zero on BOTH ch0 and ch1
        x_emp = torch.ones(2, 1, 96, 96)
        x_emp[:, :, :4, :] = 0.0
        d_emp = compute_2ch_phys(bs_net, x_emp).abs().max().item()
        assert d_emp == 0.0, f"Empty wafer non-zero: {d_emp}"
        print(f"  2-ch Phys C4 equivariance: OK ({d_c4:.2e}) | Empty wafer: OK ({d_emp:.1f})")

    m3 = Blindspot3ChWMRNet(bs_net, NUM_CLASSES)
    enc_ckpt = os.path.join(a.cache, "ver3", "runs", "wmr131k_rzp", "p0.05", "seed0", "diegrid_none_die_wmr131k_rzp_e50.pt")
    if os.path.exists(enc_ckpt):
        m3.load_diegrid_1ch(enc_ckpt, torch.device("cpu"))
    x_in = wm.to_input(x)
    lg = m3(x_in)
    assert lg.shape == (2, NUM_CLASSES)
    loss = F.cross_entropy(lg, torch.tensor([0, 6]))
    assert torch.isfinite(loss)
    loss.backward()
    gn = max(p.grad.norm().item() for p in m3.net.parameters() if p.grad is not None)
    assert gn > 0 and all(p.grad is None for p in m3.blindspot.parameters())
    print(f"  Blindspot3ChWMRNet OK: loss={loss.item():.4f}, grad={gn:.4f}, frozen_bs=True")
    print("=== SMOKE TEST PASSED ===")


def setup_regime(a, ds: WM811K, shapes_dies: np.ndarray, fr_all: np.ndarray, device: torch.device):
    """Configure (ds.train, ds.val, ds.test), allowed unlabeled pools, and Blindspot teacher checkpoint."""
    if a.regime == "strict_unseen":
        tr_idx, va_idx, te_idx = make_unseen_product_split(ds.labels, shapes_dies, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
        heldout = set(prod_all[va_idx].tolist()) | set(prod_all[te_idx].tolist())
        unlab_ok = ds.unlabeled[~np.isin(prod_all[ds.unlabeled], list(heldout))]
        # Train strictly product-disjoint Blindspot teacher (0% overlap with Val/Test products!)
        bs_ckpt = os.path.join(a.out, "strict_unseen", "strict_blindspot_w24_s4_r8_e6.pt")
        train_strict_blindspot_teacher(ds, unlab_ok, fr_all, bs_ckpt, device, seed=0)
        print(f"[Strict Unseen] Train={len(tr_idx):,} Val={len(va_idx):,} Test={len(te_idx):,} | 0%-overlap unlab={len(unlab_ok):,}", flush=True)
    elif a.regime == "official":
        assert os.path.exists(OFFICIAL_SPLIT_PATH), f"Run --extract_official first to create {OFFICIAL_SPLIT_PATH}"
        codes = np.load(OFFICIAL_SPLIT_PATH)
        tr_idx, va_idx, te_idx = make_official_split(ds.labels, codes, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        unlab_ok = ds.unlabeled
        bs_ckpt = a.blindspot_ckpt
        print(f"[Official Split] OffTrain-sub={len(tr_idx):,} OffVal={len(va_idx):,} OffTest={len(te_idx):,}", flush=True)
    else:
        unlab_ok = ds.unlabeled
        bs_ckpt = a.blindspot_ckpt

    pool_hi = unlab_ok[fr_all[unlab_ok] > 0.02]
    n_fail_all = np.round(fr_all * shapes_dies[:, 2].astype(np.float64)).astype(np.int64)
    if a.anchor_mode == "nfail4":
        pool_near = unlab_ok[(n_fail_all[unlab_ok] >= 1) & (n_fail_all[unlab_ok] <= 4)]
        pool_empty = unlab_ok[n_fail_all[unlab_ok] == 0]
    else:
        pool_near = unlab_ok[(fr_all[unlab_ok] > 0.0) & (fr_all[unlab_ok] <= 0.02)]
        pool_empty = unlab_ok[fr_all[unlab_ok] == 0.0]
    return pool_hi, pool_near, pool_empty, bs_ckpt


def make_cached_predict_2ch(val_idx, val_s1_i8):
    orig = T.predict_probs

    @torch.no_grad()
    def _predict(model, ds, idx, device, bs=512):
        if not isinstance(model, BlindspotWMRNet):
            return orig(model, ds, idx, device)
        model.eval()
        probs = np.empty((len(idx), NUM_CLASSES), dtype=np.float32)
        use_amp = device.type == "cuda"
        is_val = len(idx) == len(val_idx) and np.array_equal(idx, val_idx)
        for i in range(0, len(idx), bs):
            x0 = wm.to_input(ds.fetch(idx[i : i + bs], device))
            if is_val:
                x1 = torch.from_numpy(np.array(val_s1_i8[i : i + bs], copy=True)).to(device, non_blocking=True).float() * (1.0 / 127.0)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    probs[i : i + bs] = F.softmax(model.net(torch.cat([x0, x1], dim=1)).float(), dim=1).cpu().numpy()
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    probs[i : i + bs] = F.softmax(model(x0).float(), dim=1).cpu().numpy()
        return probs

    return _predict


def train_teacher(a, kind: str, ds: WM811K, lab: np.ndarray, dies_all: np.ndarray, enc_ckpt: str, bs_ckpt: str, out_dir: str, device: torch.device):
    """Train offline teacher (`raw_1ch`, `bs_2ch`, or `bs_3ch`) using exact 60ep tournament recipe."""
    tag = f"{a.regime}_{kind}"
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    if os.path.exists(best_path) and os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip teacher] {best_path} exists", flush=True)
        return best_path

    if kind == "bs_2ch":
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8))
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bs_gpu = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device)
        bs_gpu.load_state_dict(ck["state_dict"], strict=True)
        t_pc = time.time()
        val_s1 = precompute_sys_int8(bs_gpu, ds, ds.val, device)
        print(f"[Precompute 2ch Val] val={val_s1.shape} in {time.time()-t_pc:.1f}s (streaming test)", flush=True)
        T.predict_probs = make_cached_predict_2ch(ds.val, val_s1)

        def build(spec, args):
            m = BlindspotWMRNet(bs_net, NUM_CLASSES)
            m.load_diegrid_1ch(enc_ckpt, torch.device("cpu"))
            return m
    elif kind == "bs_3ch":
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8))
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bs_gpu = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device)
        bs_gpu.load_state_dict(ck["state_dict"], strict=True)
        t_pc = time.time()
        val_p2 = precompute_phys2_int8(bs_gpu, ds, ds.val, device)
        test_p2 = precompute_phys2_int8(bs_gpu, ds, ds.test, device)
        print(f"[Precompute 3ch Val/Test] val={val_p2.shape} test={test_p2.shape} in {time.time()-t_pc:.1f}s", flush=True)
        T.predict_probs = make_cached_predict_3ch(ds.val, val_p2, ds.test, test_p2)

        def build(spec, args):
            m = Blindspot3ChWMRNet(bs_net, NUM_CLASSES)
            m.load_diegrid_1ch(enc_ckpt, torch.device("cpu"))
            return m
    else:
        from run_spwnet_bench import predict_probs as orig_pred
        T.predict_probs = orig_pred
        def build(spec, args):
            return load_baseline_1ch(enc_ckpt, torch.device("cpu"))

    T.build_model_from_spec = build
    spec = dict(arch="wmr131k_rzp", kind=kind, regime=a.regime, wd=3e-4, warmup_epochs=5, label_smoothing=0.0, frac=a.frac, n_lab=len(lab), enc_ckpt=enc_ckpt)
    args = types.SimpleNamespace(
        out_dir=out_dir, overwrite=a.overwrite, seed=a.seed, epochs=a.epochs, batch_size=256,
        lr=1.5e-3, wd=1e-4, warmup_epochs=0, sample_pow=0.35, label_smoothing=0.0, gate_reg=1e-3, dropout=0.1,
    )
    T.run_one_config(tag, spec, ds, lab, dies_all[ds.val], dies_all[ds.test], args, device)
    return best_path


def run_kd_v2(a, ds: WM811K, lab: np.ndarray, dies_all: np.ndarray, fr_all: np.ndarray, pool_hi, pool_near, pool_empty, enc_ckpt: str, bs_ckpt: str, raw_ckpt: str, bs3_ckpt: str | None, device: torch.device):
    """Distill into single 1-channel 130,961-param 0.056ms student with Physics-Routed Low-FR anchoring."""
    tag = a.tag or f"{a.regime}_{a.teacher_mode}_v2"
    out_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip KD] {mjson_path} exists", flush=True)
        return

    rng_p = np.random.default_rng(0)
    hi_idx = np.sort(rng_p.choice(pool_hi, size=min(a.unlab_pool, len(pool_hi)), replace=False))
    packed_hi = np.array(ds.packed[hi_idx], copy=True)

    # Low-FR unlabeled anchors (strictly from allowed pool_near & pool_empty!)
    use_low_fr = (a.low_fr_ratio > 0.0) and (a.anchor_mode == "nfail4" or a.teacher_mode in ("dp_kd_v2", "dp_kd_2ch"))
    near_cap = 8000 if a.anchor_mode == "nfail4" else 4000
    near_idx = np.sort(rng_p.choice(pool_near, size=min(near_cap, len(pool_near)), replace=False)) if (use_low_fr and len(pool_near) > 0) else np.array([], dtype=np.int64)
    emp_idx = np.sort(rng_p.choice(pool_empty, size=min(near_cap, len(pool_empty)), replace=False)) if (use_low_fr and len(pool_empty) > 0) else np.array([], dtype=np.int64)

    cache_dir = os.path.join(a.out, a.regime, "teacher_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # Raw 1-ch C4 teacher probs on hi_idx
    raw_pf = os.path.join(cache_dir, f"p_raw_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
    if os.path.exists(raw_pf):
        p_raw = np.load(raw_pf)
    else:
        p_raw = predict_1ch_d4_ram(raw_ckpt, packed_hi, device)
        np.save(raw_pf, p_raw)
        print(f"[Cache] p_raw s{a.seed}: pred={np.bincount(p_raw.argmax(1), minlength=9).tolist()}", flush=True)

    p_near = None
    packed_near = packed_emp = None
    if a.teacher_mode == "raw_kd":
        p_hi = p_raw
    elif a.teacher_mode == "raw2_kd":
        rawb_ckpt = os.path.join(cache_dir, f"rawB_s{a.seed}_f{a.frac:g}_best.pt")
        train_raw_b_teacher(a.seed, a.regime, ds, lab, dies_all, enc_ckpt, rawb_ckpt, device)
        rawb_pf = os.path.join(cache_dir, f"p_rawB_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
        p_rawb = np.load(rawb_pf) if os.path.exists(rawb_pf) else predict_1ch_d4_ram(rawb_ckpt, packed_hi, device)
        if not os.path.exists(rawb_pf):
            np.save(rawb_pf, p_rawb)
        p_hi = 0.5 * p_raw + 0.5 * p_rawb
    elif a.teacher_mode in ("dp_kd_v2", "dp_kd_2ch"):
        assert bs3_ckpt and os.path.exists(bs3_ckpt), f"Missing bs teacher ckpt: {bs3_ckpt}"
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device).eval()
        bs_net.load_state_dict(ck["state_dict"], strict=True)

        is_2ch = a.teacher_mode == "dp_kd_2ch"
        bs_tag = "bs2" if is_2ch else "bs3"
        bs_pf = os.path.join(cache_dir, f"p_{bs_tag}_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
        if os.path.exists(bs_pf):
            p_bs = np.load(bs_pf)
        else:
            if is_2ch:
                s1_file = os.path.join(cache_dir, f"sys1_i8_n{len(hi_idx)}.npy")
                if os.path.exists(s1_file):
                    s1_hi = np.load(s1_file, mmap_mode="r")
                else:
                    s1_hi = precompute_sys_int8(bs_net, ds, hi_idx, device)
                    np.save(s1_file, s1_hi)
                p_bs = predict_2ch_d4_ram(bs3_ckpt, bs_net, packed_hi, s1_hi, device)
            else:
                p2_file = os.path.join(cache_dir, f"phys2_i8_n{len(hi_idx)}.npy")
                if os.path.exists(p2_file):
                    p2_hi = np.load(p2_file, mmap_mode="r")
                else:
                    p2_hi = precompute_phys2_int8(bs_net, ds, hi_idx, device)
                    np.save(p2_file, p2_hi)
                p_bs = predict_3ch_c4_ram(bs3_ckpt, bs_net, packed_hi, p2_hi, device)
            np.save(bs_pf, p_bs)
            print(f"[Cache] p_{bs_tag} s{a.seed}: pred={np.bincount(p_bs.argmax(1), minlength=9).tolist()}", flush=True)
        p_hi = 0.5 * p_raw + 0.5 * p_bs

        # Physics-routed low-FR targets
        if use_low_fr and a.anchor_mode == "bs_near" and len(near_idx) > 0:
            packed_near = np.array(ds.packed[near_idx], copy=True)
            near_pf = os.path.join(cache_dir, f"p_near_{bs_tag}_s{a.seed}_f{a.frac:g}_n{len(near_idx)}.npy")
            if os.path.exists(near_pf):
                p_near = np.load(near_pf)
            else:
                if is_2ch:
                    s1_near = precompute_sys_int8(bs_net, ds, near_idx, device)
                    p_near = predict_2ch_d4_ram(bs3_ckpt, bs_net, packed_near, s1_near, device)
                else:
                    p2_near = precompute_phys2_int8(bs_net, ds, near_idx, device)
                    p_near = predict_3ch_c4_ram(bs3_ckpt, bs_net, packed_near, p2_near, device)
                np.save(near_pf, p_near)
            print(f"[Low-FR Routing] Near-empty (0<FR<=2%, N={len(near_idx)}) {bs_tag} pred none={100*(p_near.argmax(1)==NONE_IDX).mean():.1f}%", flush=True)
        del bs_net
        torch.cuda.empty_cache()

    if use_low_fr and a.anchor_mode == "nfail4":
        if len(near_idx) > 0:
            packed_near = np.array(ds.packed[near_idx], copy=True)
        if len(emp_idx) > 0:
            packed_emp = np.array(ds.packed[emp_idx], copy=True)
        print(f"[Physical Conservation Anchor] n_fail==0 (N={len(emp_idx):,}) + 1<=n_fail<=4 (N={len(near_idx):,}) -> soft none (0.98)", flush=True)
    elif use_low_fr and len(emp_idx) > 0:
        packed_emp = np.array(ds.packed[emp_idx], copy=True)

    u_weights = make_unlab_weights_pow(p_hi, power=0.35)
    u_cdf = np.cumsum(u_weights)
    u_cdf[-1] = 1.0

    # Student 1-ch wmr131k_rzp (exact 130,961 params, 0.056 ms/wafer!)
    set_seed(a.seed)
    model = load_baseline_1ch(enc_ckpt, torch.device("cpu")).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    batch_size = 256
    lab_sampler = BalancedSampler(ds.labels[lab], a.seed, power=0.35)
    u_rng = np.random.default_rng(a.seed + 777)

    def _temp_scale(p_np):
        t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
        if a.temp != 1.0:
            t = torch.pow(t.clamp_min(1e-8), 1.0 / a.temp)
            t = t / t.sum(dim=1, keepdim=True)
        return t

    p_hi_gpu = _temp_scale(p_hi)
    p_near_gpu = _temp_scale(p_near) if p_near is not None else None
    # Soft physical zero-fail target: 0.98 none, 0.0025 per defect (temperature-scaled)
    p_emp_vec = np.full((1, NUM_CLASSES), 0.0025, dtype=np.float32)
    p_emp_vec[0, NONE_IDX] = 0.98
    p_emp_gpu = _temp_scale(p_emp_vec)

    n_emp_b = int(round(batch_size * a.low_fr_ratio * 0.5)) if (packed_emp is not None and len(packed_emp) > 0) else 0
    n_near_b = int(round(batch_size * a.low_fr_ratio * 0.5)) if (packed_near is not None and len(packed_near) > 0 and (a.anchor_mode == "nfail4" or p_near_gpu is not None)) else 0
    n_hi_b = batch_size - n_emp_b - n_near_b

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, total_steps=a.epochs * a.steps_per_ep, warmup_steps=5 * a.steps_per_ep)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [{tag}] seed={a.seed} n_lab={len(lab)} hi={n_hi_b}/near={n_near_b}/emp={n_emp_b} params={n_params:,} ===", flush=True)

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_sup = tot_kd = 0.0
        w_u = a.lam_u * min(1.0, ep / 10.0)
        for _ in range(a.steps_per_ep):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()

            hi_pos = np.clip(np.searchsorted(u_cdf, u_rng.random(n_hi_b)), 0, len(hi_idx) - 1)
            raw_parts = [unpack2bit(torch.from_numpy(packed_hi[hi_pos]).to(device, non_blocking=True))]
            p_parts = [p_hi_gpu[torch.from_numpy(hi_pos).to(device)]]
            if n_near_b > 0:
                np_pos = u_rng.integers(0, len(packed_near), size=n_near_b)
                raw_parts.append(unpack2bit(torch.from_numpy(packed_near[np_pos]).to(device, non_blocking=True)))
                if a.anchor_mode == "nfail4":
                    p_parts.append(p_emp_gpu.expand(n_near_b, -1))
                else:
                    p_parts.append(p_near_gpu[torch.from_numpy(np_pos).to(device)])
            if n_emp_b > 0:
                ep_pos = u_rng.integers(0, len(packed_emp), size=n_emp_b)
                raw_parts.append(unpack2bit(torch.from_numpy(packed_emp[ep_pos]).to(device, non_blocking=True)))
                p_parts.append(p_emp_gpu.expand(n_emp_b, -1))

            with torch.no_grad():
                x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                x_u = wm.to_input(A.hflip(A.rotate(torch.cat(raw_parts, dim=0))))
                p_u = torch.cat(p_parts, dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg_all = model(torch.cat([x_l, x_u], dim=0))
                lg_l, lg_u = lg_all[:batch_size], lg_all[batch_size:]
                l_sup = criterion(lg_l, y_l)
                l_kd = F.kl_div(F.log_softmax(lg_u.float() / a.temp, dim=1), p_u, reduction="batchmean") * (a.temp ** 2)
                loss = l_sup + w_u * l_kd

            scaler.scale(loss).backward()
            sb = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= sb:
                sched.step()
            tot_sup += float(l_sup.item())
            tot_kd += float(l_kd.item())

        val_m = T.compute_metrics(ds.labels[ds.val], predict_single(model, ds, ds.val, device))
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, a.epochs):
            cm = val_m["confusion"]
            print(
                f"  ep={ep:2d}/{a.epochs} sup={tot_sup/a.steps_per_ep:.4f} kd={tot_kd/a.steps_per_ep:.4f} "
                f"val={val_m['macro_f1']:.4f} best={best_val_f1:.4f} S={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    val_probs = predict_single(model, ds, ds.val, device)
    test_probs = predict_single(model, ds, ds.test, device)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    val_s = compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val])
    val_ts = compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val], scales=scales)
    test_s = compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test])
    test_ts = compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test], scales=scales)
    lat_ms = benchmark_latency_ms(model, device)

    far_empty = eval_empty_wafer_far(model, ds, fr_all, device)
    rng_f = np.random.default_rng(0)
    near_empty = {}
    for bname, lo, hi in [("fr_0_0.5pct", 0.0, 0.005), ("fr_0.5_2pct", 0.005, 0.02)]:
        pool = ds.unlabeled[(fr_all[ds.unlabeled] > lo) & (fr_all[ds.unlabeled] <= hi)]
        samp = rng_f.choice(pool, size=min(2000, len(pool)), replace=False)
        n_al = 0
        with torch.no_grad():
            for i in range(0, len(samp), 512):
                x = wm.to_input(ds.fetch(samp[i : i + 512], device))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred = model(x).argmax(dim=1)
                n_al += int((pred != NONE_IDX).sum().item())
        near_empty[bname] = round(100.0 * n_al / max(1, len(samp)), 3)

    va, ta, tt = val_s["all"], test_s["all"], test_ts["all"]
    elapsed = round(time.time() - t0, 1)
    payload = dict(
        tag=tag, spec=vars(a), params=n_params, best_ep=best_ep, train_sec=elapsed, ms_per_wafer=round(lat_ms, 5),
        val=val_s, val_tuned=val_ts, test_argmax=test_s, test_tuned=test_ts, scales=scales.tolist(),
        empty_wafer_ood=far_empty, near_empty_ood_far_pct=near_empty,
    )
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(
        f"-> [{tag} s{a.seed}] Val={va['macro_f1']:.4f} (7cls={va['macro_f1_7cls']:.4f}, S={va['per_class_f1']['Scratch']:.4f}) | "
        f"Test={ta['macro_f1']:.4f} (7cls={ta['macro_f1_7cls']:.4f}, Tuned={tt['macro_f1']:.4f}, S={ta['per_class_f1']['Scratch']:.4f}/{tt['per_class_f1']['Scratch']:.4f}, "
        f"S->n={ta['confusion'][6][8]}, n->S={ta['confusion'][8][6]}) | Sm={test_s['small_lt1200']['macro_f1_present']:.4f} Lg={test_s['large_ge1200']['macro_f1_present']:.4f} | "
        f"FAR: 0%={far_empty['far_pct']:.2f}%, 0-0.5%={near_empty['fr_0_0.5pct']:.2f}%, 0.5-2%={near_empty['fr_0.5_2pct']:.2f}% ({elapsed}s, {lat_ms:.4f}ms)",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description="DP-KD v2: 3-ch Blindspot Teacher + Physics-Routed Low-FR KD")
    p.add_argument("--regime", choices=["random", "strict_unseen", "official"], default="random")
    p.add_argument("--stage", choices=["teacher_raw", "teacher_2ch", "teacher_3ch", "kd", "all"], default="all")
    p.add_argument("--teacher_mode", choices=["raw_kd", "raw2_kd", "dp_kd_v2", "dp_kd_2ch"], default="dp_kd_2ch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps_per_ep", type=int, default=56)
    p.add_argument("--unlab_pool", type=int, default=60000)
    p.add_argument("--low_fr_ratio", type=float, default=0.06)
    p.add_argument("--anchor_mode", choices=["nfail4", "bs_near"], default="nfail4")
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--tag", default=None)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--pkl", default=r"F:\umm_export\LSWMD.pkl")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\dp_kd_v2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--extract_official", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test(a)
        return
    if a.extract_official:
        extract_official_split(a.pkl, OFFICIAL_SPLIT_PATH)
        return

    device = torch.device(a.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    shapes_dies = np.load(a.dies)
    dies_all = shapes_dies[:, 2]
    fr_all = np.load(a.fail_ratio)
    ds = WM811K(a.cache, size=96, split_seed=0)
    pool_hi, pool_near, pool_empty, bs_ckpt = setup_regime(a, ds, shapes_dies, fr_all, device)

    lab = ds.labeled_subset(a.frac, seed=a.seed) if a.frac < 1.0 else ds.train.copy()
    enc_ckpt = os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{a.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    assert os.path.exists(enc_ckpt), f"Missing encoder ckpt: {enc_ckpt}"

    t_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}", "teachers")
    os.makedirs(t_dir, exist_ok=True)

    # Reuse existing raw_1ch teacher on random/strict_unseen when exact match exists!
    if a.regime == "random" and a.frac == 0.05:
        raw_ckpt = os.path.join(REPO, f"results/tourney_ft_wmr131k_rzp_diegrid/seed{a.seed}/wmr131k_rzp_diegrid_none_best.pt")
    elif a.regime == "strict_unseen" and a.frac == 0.05:
        raw_ckpt = os.path.join(REPO, f"results/blindspot_ood_bench/unseen_product/p0.05/seed{a.seed}/unseen_product_baseline_best.pt")
    else:
        raw_ckpt = os.path.join(t_dir, f"{a.regime}_raw_1ch_best.pt")
        if a.stage in ("teacher_raw", "all") or not os.path.exists(raw_ckpt):
            raw_ckpt = train_teacher(a, "raw_1ch", ds, lab, dies_all, enc_ckpt, bs_ckpt, t_dir, device)

    if a.stage == "teacher_raw":
        return

    if a.teacher_mode == "dp_kd_2ch" or a.stage == "teacher_2ch":
        if a.regime == "random" and a.frac == 0.05:
            bs_t_ckpt = os.path.join(REPO, f"results/blindspot_v2_ood_bench/random/p0.05/seed{a.seed}/random_blindspot_2ch_best.pt")
        else:
            bs_t_ckpt = os.path.join(t_dir, f"{a.regime}_bs_2ch_best.pt")
            if a.stage in ("teacher_2ch", "all") or not os.path.exists(bs_t_ckpt):
                bs_t_ckpt = train_teacher(a, "bs_2ch", ds, lab, dies_all, enc_ckpt, bs_ckpt, t_dir, device)
        if a.stage == "teacher_2ch":
            return
        bs3_ckpt = bs_t_ckpt
    else:
        bs3_ckpt = os.path.join(t_dir, f"{a.regime}_bs_3ch_best.pt")
        if a.stage in ("teacher_3ch", "all") and (a.teacher_mode == "dp_kd_v2" or a.stage == "teacher_3ch"):
            bs3_ckpt = train_teacher(a, "bs_3ch", ds, lab, dies_all, enc_ckpt, bs_ckpt, t_dir, device)
        if a.stage == "teacher_3ch":
            return

    run_kd_v2(a, ds, lab, dies_all, fr_all, pool_hi, pool_near, pool_empty, enc_ckpt, bs_ckpt, raw_ckpt, bs3_ckpt, device)


if __name__ == "__main__":
    main()
