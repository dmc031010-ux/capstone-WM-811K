"""Random-Split (5%) + OOD (Unseen-Product & 58K Empty-Wafer) Benchmark:
Baseline (`wmr131k_rzp_diegrid`) vs Blindspot-2ch (`wmr131k_rzp_diegrid` + frozen C4BlindspotNet systematic channel).

Zero edits to shared repo files; clean single-variable comparison:
  - Channel 0: standard `to_input(x)` in {0.0, 0.5, 1.0} (initialized from `diegrid_none` pretrained encoder)
  - Channel 1: frozen `C4BlindspotNet.systematic_channel(x)` in [-1, 1] (zero-initialized conv1 ch1 weights)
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
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from scripts.run_blindspot_decompose import C4BlindspotNet
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


class BlindspotWMRNet(nn.Module):
    """Wraps frozen C4BlindspotNet + 2-channel WMRNet (zero-init ch1 from 1-ch pretrained weights)."""

    def __init__(self, blindspot: C4BlindspotNet, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.blindspot = blindspot
        for p in self.blindspot.parameters():
            p.requires_grad_(False)
        self.blindspot.eval()
        self.net = wm.build_model("wmr131k_rzp", num_classes, in_ch=2)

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
        # Expand 1-channel first conv weight (24, 1, 3, 3) -> (24, 2, 3, 3) with zero-init ch1
        w1 = sd.get("body.s1_c1.weight")
        if w1 is not None and w1.shape[1] == 1:
            w2 = torch.zeros(w1.shape[0], 2, w1.shape[2], w1.shape[3], dtype=w1.dtype)
            w2[:, 0:1] = w1
            sd["body.s1_c1.weight"] = w2
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        print(f"[BlindspotWMRNet Load] {os.path.basename(ckpt_path)} -> missing={len(missing)} {missing} | unexpected={len(unexpected)} {unexpected}", flush=True)
        return missing, unexpected

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.shape[1] == 2:
            return self.net(x_in)
        with torch.no_grad():
            sys_ch = self.blindspot.systematic_channel(x_in * 2.0).to(x_in.dtype)
        return self.net(torch.cat([x_in, sys_ch], dim=1))


@torch.no_grad()
def precompute_sys_int8(blindspot: C4BlindspotNet, ds: WM811K, indices: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    """Precompute systematic_channel in [-1, 1] as int8 (scaled by 127) once for fixed Val/Test splits (~159 MB)."""
    blindspot.eval()
    n = len(indices)
    out = np.empty((n, 1, 96, 96), dtype=np.int8)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        sub = indices[i : i + bs]
        raw = ds.fetch(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            s = blindspot.systematic_channel(raw).float()
        out[i : i + bs] = torch.round(s.clamp(-1.0, 1.0) * 127.0).to(torch.int8).cpu().numpy()
    return out


def make_cached_predict_probs(val_idx: np.ndarray, val_sys_i8: np.ndarray, test_idx: np.ndarray, test_sys_i8: np.ndarray):
    """Drop-in replacement for T.predict_probs that reuses precomputed Val/Test Blindspot channels."""
    orig_predict = T.predict_probs

    @torch.no_grad()
    def _predict(model, ds, idx, device, bs=512):
        cache_i8 = None
        if len(idx) == len(val_idx) and np.array_equal(idx, val_idx):
            cache_i8 = val_sys_i8
        elif len(idx) == len(test_idx) and np.array_equal(idx, test_idx):
            cache_i8 = test_sys_i8
        if cache_i8 is None or not isinstance(model, BlindspotWMRNet):
            return orig_predict(model, ds, idx, device)

        model.eval()
        probs = np.empty((len(idx), NUM_CLASSES), dtype=np.float32)
        use_amp = device.type == "cuda"
        for i in range(0, len(idx), bs):
            sub = idx[i : i + bs]
            x0 = wm.to_input(ds.fetch(sub, device))
            x1 = torch.from_numpy(cache_i8[i : i + bs]).to(device, non_blocking=True).float() * (1.0 / 127.0)
            x2 = torch.cat([x0, x1], dim=1)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs[i : i + bs] = F.softmax(model.net(x2).float(), dim=1).cpu().numpy()
        return probs

    return _predict


def load_baseline_1ch(ckpt_path: str, device: torch.device) -> nn.Module:
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(sd, dict):
        for k in ("encoder", "model", "state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f"[BaselineWMRNet Load] {os.path.basename(ckpt_path)} -> missing={len(missing)} {missing} | unexpected={len(unexpected)} {unexpected}", flush=True)
    return m


def make_unseen_product_split(labels: np.ndarray, shapes_dies: np.ndarray, seed: int = 0):
    """Deterministic product-disjoint split (0% product overlap between Train and Val/Test).
    Assigns products in round-robin stratified by total labeled count so all 9 classes appear in Train, Val, and Test.
    """
    labeled_idx = np.nonzero(labels >= 0)[0]
    prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
    prod_lab = prod_all[labeled_idx]

    uniq_p, counts = np.unique(prod_lab, return_counts=True)
    # Sort products by size descending, then assign in shuffled blocks of 5: 3 train (60-75%), 1 val, 1 test
    # Better: assign 70% train, 15% val, 15% test in size-stratified blocks of 7 (5 train, 1 val, 1 test)
    order = np.argsort(-counts)
    rng = np.random.default_rng(seed)
    tr_prods, va_prods, te_prods = set(), set(), set()
    for start in range(0, len(order), 7):
        blk = uniq_p[order[start : start + 7]]
        perm = rng.permutation(len(blk))
        for j, idx_in_blk in enumerate(perm):
            pid = int(blk[idx_in_blk])
            if j == 0 and len(blk) >= 3:
                va_prods.add(pid)
            elif j == 1 and len(blk) >= 5:
                te_prods.add(pid)
            else:
                tr_prods.add(pid)

    tr_idx = labeled_idx[np.isin(prod_lab, list(tr_prods))]
    va_idx = labeled_idx[np.isin(prod_lab, list(va_prods))]
    te_idx = labeled_idx[np.isin(prod_lab, list(te_prods))]
    assert len(set(prod_all[tr_idx]) & set(prod_all[va_idx])) == 0
    assert len(set(prod_all[tr_idx]) & set(prod_all[te_idx])) == 0
    assert len(set(prod_all[va_idx]) & set(prod_all[te_idx])) == 0
    return tr_idx, va_idx, te_idx


@torch.no_grad()
def eval_empty_wafer_far(model: nn.Module, ds: WM811K, fr_all: np.ndarray, device: torch.device, bs: int = 512):
    """Measure false-alarm rate (predicting != none) on ALL zero-fail unlabeled wafers (N ~ 58,327)."""
    empty_idx = ds.unlabeled[fr_all[ds.unlabeled] == 0.0]
    model.eval()
    n_alarm = 0
    n_sc_alarm = 0
    use_amp = device.type == "cuda"
    for i in range(0, len(empty_idx), bs):
        sub = empty_idx[i : i + bs]
        x = wm.to_input(ds.fetch(sub, device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if isinstance(model, BlindspotWMRNet):
                # C4BlindspotNet is identically 0.0 on empty wafers (fail_sum == 0)
                x2 = torch.cat([x, torch.zeros_like(x)], dim=1)
                pred = model.net(x2).argmax(dim=1)
            else:
                pred = model(x).argmax(dim=1)
        n_alarm += int((pred != NONE_IDX).sum().item())
        n_sc_alarm += int((pred == SCRATCH_IDX).sum().item())
    return {
        "n_empty": int(len(empty_idx)),
        "n_alarm": n_alarm,
        "far_pct": round(100.0 * n_alarm / max(1, len(empty_idx)), 4),
        "n_scratch_alarm": n_sc_alarm,
    }


def run_smoke_test(args):
    print("=== CPU SMOKE TEST (BlindspotWMRNet + Unseen-Product Split) ===")
    device = torch.device("cpu")
    bs_net = C4BlindspotNet(width=24, shift=4)
    m = BlindspotWMRNet(bs_net, NUM_CLASSES).to(device)
    enc_ckpt = os.path.join(args.cache, "ver3", "runs", "wmr131k_rzp", "p0.05", "seed0", "diegrid_none_die_wmr131k_rzp_e50.pt")
    if os.path.exists(enc_ckpt):
        m.load_diegrid_1ch(enc_ckpt, device)
    x = wm.to_input(torch.randint(0, 3, (8, 1, 96, 96)).float())
    y = torch.randint(0, NUM_CLASSES, (8,))
    logits = m(x)
    assert logits.shape == (8, NUM_CLASSES)
    loss = F.cross_entropy(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    gn = max(p.grad.norm().item() for p in m.net.parameters() if p.grad is not None)
    assert gn > 0.0
    # Verify BlindspotNet stays frozen
    assert all(p.grad is None for p in m.blindspot.parameters()), "BlindspotNet should be frozen!"
    print(f"  BlindspotWMRNet forward/backward OK: logits={tuple(logits.shape)}, loss={loss.item():.4f}, max_grad={gn:.4f}")

    labels = np.load(os.path.join(args.cache, "wm811k_labels.npy"))
    shapes_dies = np.load(args.dies)
    tr, va, te = make_unseen_product_split(labels, shapes_dies, seed=0)
    print(f"  Unseen-Product split OK: Train={len(tr):,} Val={len(va):,} Test={len(te):,}")
    for name, idx in [("Val", va), ("Test", te)]:
        cnts = np.bincount(labels[idx], minlength=NUM_CLASSES)
        print(f"    {name} per-class: " + ", ".join(f"{CLASSES[c]}={cnts[c]}" for c in range(NUM_CLASSES)))
    print("=== SMOKE TEST PASSED ===")


def main():
    p = argparse.ArgumentParser(description="Random + OOD Benchmark for C4BlindspotNet Fusion")
    p.add_argument("--regime", choices=["random", "unseen_product"], required=True)
    p.add_argument("--mode", choices=["baseline", "blindspot_2ch"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_latest.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_ood_bench")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test(a)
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

    if a.regime == "unseen_product":
        tr_idx, va_idx, te_idx = make_unseen_product_split(ds.labels, shapes_dies, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        print(f"[Unseen-Product Split] Train={len(tr_idx):,}, Val={len(va_idx):,}, Test={len(te_idx):,}", flush=True)

    lab = ds.labeled_subset(a.frac, seed=a.seed)
    enc_ckpt = os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", f"p{a.frac:g}", f"seed{a.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    assert os.path.exists(enc_ckpt), f"Missing encoder ckpt: {enc_ckpt}"

    if a.mode == "blindspot_2ch":
        assert os.path.exists(a.blindspot_ckpt), f"Missing blindspot ckpt: {a.blindspot_ckpt}"
        ck = torch.load(a.blindspot_ckpt, map_location="cpu", weights_only=True)
        rb = ck.get("radial_bins", 1)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=rb)
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bs_net_gpu = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=rb).to(device)
        bs_net_gpu.load_state_dict(ck["state_dict"], strict=True)
        t_pc = time.time()
        val_sys_i8 = precompute_sys_int8(bs_net_gpu, ds, ds.val, device)
        test_sys_i8 = precompute_sys_int8(bs_net_gpu, ds, ds.test, device)
        print(f"[Precomputed Blindspot Val/Test Cache] val={val_sys_i8.shape} test={test_sys_i8.shape} in {time.time()-t_pc:.1f}s", flush=True)
        T.predict_probs = make_cached_predict_probs(ds.val, val_sys_i8, ds.test, test_sys_i8)

        def build(spec, args):
            m = BlindspotWMRNet(bs_net, NUM_CLASSES)
            m.load_diegrid_1ch(enc_ckpt, torch.device("cpu"))
            return m
    else:
        def build(spec, args):
            return load_baseline_1ch(enc_ckpt, torch.device("cpu"))

    T.build_model_from_spec = build
    tag = f"{a.regime}_{a.mode}"
    out_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}")
    spec = dict(
        arch="wmr131k_rzp",
        mode=a.mode,
        regime=a.regime,
        wd=3e-4,
        warmup_epochs=5,
        label_smoothing=0.0,
        init="diegrid_none",
        frac=a.frac,
        n_lab=len(lab),
        enc_ckpt=enc_ckpt,
        blindspot_ckpt=a.blindspot_ckpt if a.mode == "blindspot_2ch" else None,
        recipe=f"spwnet_v2_tournament_{a.epochs}ep",
    )
    args = types.SimpleNamespace(
        out_dir=out_dir,
        overwrite=a.overwrite,
        seed=a.seed,
        epochs=a.epochs,
        batch_size=256,
        lr=1.5e-3,
        wd=1e-4,
        warmup_epochs=0,
        sample_pow=0.35,
        label_smoothing=0.0,
        gate_reg=1e-3,
        dropout=0.1,
    )
    T.run_one_config(tag, spec, ds, lab, dies_all[ds.val], dies_all[ds.test], args, device)

    # Evaluate Empty-Wafer OOD False-Alarm Rate on the saved best checkpoint
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    m_eval = build(spec, args).to(device)
    m_eval.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    far_info = eval_empty_wafer_far(m_eval, ds, fr_all, device)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(mjson_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["empty_wafer_ood"] = far_info
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"  [Empty-Wafer OOD] {tag}: {far_info['n_alarm']}/{far_info['n_empty']} ({far_info['far_pct']:.3f}%, Scratch alarms={far_info['n_scratch_alarm']})", flush=True)
    T.refresh_reports(out_dir)


if __name__ == "__main__":
    main()
