"""Phase 1: Exact `ver3_ft` Recipe Apples-to-Apples Fair Comparison on ResNet-18 (5% Random Split, 3 seeds).

Strictly replicates `scripts/eval_ver3_ft.py` & `AGENTS.md` §5 (`ver3_ft` recipe):
  - Backbone   : Standard ResNet-18 (`11,174,857` params, in_ch=1, from scratch — NO ImageNet!)
  - Split      : 5% Random Split (`80/10/10`, 6,919 labeled, 17,295 Val, 17,295 Test), seeds 0, 1, 2
  - Recipe     : 90 epochs, B=256, steps=ceil(6919/256)=28 steps/ep (2,520 total steps),
                 AdamW(lr=1e-3, wd=3e-4), constant LR (cosine=False, warmup=0),
                 BalancedSampler(y_lab, seed, power=0.0),
                 Augmentation: A.weak(..., "rotate") ONLY (NO hflip!),
                 Flat 9-class linear head + CrossEntropyLoss.

5-Way Fair Comparison (all deployed as identical 1-ch ResNet-18, 11,174,857 params, 0% inference overhead):
  1. `ver3_nossl`        : From-scratch ResNet-18 under exact `ver3_ft` (also Teacher Raw_A)
  2. `ver3_simclr`       : Existing `ver3` SimCLR 50-ep encoder (`simclr_random_cut_e50.pt`) under exact `ver3_ft`
  3. `ver3_raw2_kd`      : 2-Teacher Same-View KD (`Raw_A + Raw_B`, C4 4-view, FR>2%) under exact `ver3_ft`
  4. `ver3_raw2_kd_phys` : 2-Teacher Same-View KD + `n_fail<=4` Physical Conservation Anchor (6%) under exact `ver3_ft`
  5. `ver3_dp_kd_phys`   : OURS — `Raw_A + Blindspot2ChResNet18` (trained under exact `ver3_ft`!) + `n_fail<=4` anchor (6%)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs
from sp_wnet import optimize_class_scales
from scripts.run_blindspot_decompose import C4BlindspotNet
from scripts.run_blindspot_ood_bench import eval_empty_wafer_far, precompute_sys_int8
from scripts.run_dp_kd import c4_views, compute_strat_clean, make_unlab_weights_pow, predict_single
from scripts.run_dp_kd_resnet18 import (
    Blindspot2ChResNet18,
    build_resnet18_1ch,
    eval_near_empty_far,
    predict_r18_1ch_c4_ram,
    predict_r18_2ch_c4_ram,
)
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


@torch.no_grad()
def predict_2ch_cached(model: Blindspot2ChResNet18, ds: WM811K, idx: np.ndarray, s1_i8: np.ndarray | None, device: torch.device, bs: int = 512) -> np.ndarray:
    model.eval()
    probs = np.empty((len(idx), NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, len(idx), bs):
        x0 = wm.to_input(ds.fetch(idx[i : i + bs], device))
        if s1_i8 is not None:
            x1 = torch.from_numpy(np.array(s1_i8[i : i + bs], copy=True)).to(device, non_blocking=True).float() * (1.0 / 127.0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs[i : i + bs] = F.softmax(model.net(torch.cat([x0, x1], dim=1)).float(), dim=1).cpu().numpy()
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                probs[i : i + bs] = F.softmax(model(x0).float(), dim=1).cpu().numpy()
    return probs


def eval_and_save(tag, model, ds, dies_all, fr_all, best_ep, elapsed, out_dir, meta, device, s1_val=None, s1_test=None):
    model.eval()
    if isinstance(model, Blindspot2ChResNet18):
        val_probs = predict_2ch_cached(model, ds, ds.val, s1_val, device)
        test_probs = predict_2ch_cached(model, ds, ds.test, s1_test, device)
        lat_ms = -1.0
        far_empty = {}
        near_empty = {}
    else:
        val_probs = predict_single(model, ds, ds.val, device)
        test_probs = predict_single(model, ds, ds.test, device)
        lat_ms = benchmark_latency_ms(model, device)
        far_empty = eval_empty_wafer_far(model, ds, fr_all, device)
        near_empty = eval_near_empty_far(model, ds, fr_all, device)

    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    val_s = compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val])
    val_ts = compute_strat_clean(ds.labels[ds.val], val_probs, dies_all[ds.val], scales=scales)
    test_s = compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test])
    test_ts = compute_strat_clean(ds.labels[ds.test], test_probs, dies_all[ds.test], scales=scales)

    va, ta, tt = val_s["all"], test_s["all"], test_ts["all"]
    payload = dict(
        tag=tag, recipe="exact_ver3_ft", meta=meta,
        params=sum(p.numel() for p in model.parameters()),
        best_ep=best_ep, train_sec=round(elapsed, 1), ms_per_wafer=round(lat_ms, 5),
        val=val_s, val_tuned=val_ts, test_argmax=test_s, test_tuned=test_ts, scales=scales.tolist(),
        empty_wafer_ood=far_empty, near_empty_ood_far_pct=near_empty,
    )
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    far_str = (
        f"FAR: 0%={far_empty['far_pct']:.2f}%, 0-0.5%={near_empty['fr_0_0.5pct']:.2f}%, 0.5-2%={near_empty['fr_0.5_2pct']:.2f}%"
        if far_empty else "offline-teacher"
    )
    print(
        f"-> [{tag}] Val={va['macro_f1']:.4f} (7cls={va['macro_f1_7cls']:.4f}, S={va['per_class_f1']['Scratch']:.4f}) | "
        f"Test={ta['macro_f1']:.4f} (7cls={ta['macro_f1_7cls']:.4f}, Tuned={tt['macro_f1']:.4f}, S={ta['per_class_f1']['Scratch']:.4f}/{tt['per_class_f1']['Scratch']:.4f}, "
        f"S->n={ta['confusion'][6][8]}, n->S={ta['confusion'][8][6]}) | Sm={test_s['small_lt1200']['macro_f1_present']:.4f} Lg={test_s['large_ge1200']['macro_f1_present']:.4f} | "
        f"{far_str} ({elapsed:.1f}s, {lat_ms:.4f}ms)",
        flush=True,
    )


def train_ver3_supervised(tag, kind, ds, lab, dies_all, fr_all, enc_ckpt, bs_ckpt, out_dir, seed, epochs, device, overwrite=False):
    """Exact `eval_ver3_ft.py` supervised loop: 90ep, B=256, AdamW(1e-3, wd=3e-4), constant LR, pow=0.0, rotate-only."""
    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(best_path) and os.path.exists(mjson_path) and not overwrite:
        print(f"[skip] {best_path} exists", flush=True)
        return best_path

    eff_seed = seed + 100 if kind == "raw_1ch_b" else seed
    set_seed(eff_seed)
    s1_val = s1_test = None
    if kind == "bs_2ch":
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8))
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bs_gpu = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device)
        bs_gpu.load_state_dict(ck["state_dict"], strict=True)
        s1_val = precompute_sys_int8(bs_gpu, ds, ds.val, device)
        s1_test = precompute_sys_int8(bs_gpu, ds, ds.test, device)
        del bs_gpu
        torch.cuda.empty_cache()
        model = Blindspot2ChResNet18(bs_net, NUM_CLASSES).to(device)
    else:
        model = build_resnet18_1ch().to(device)
        if enc_ckpt is not None:
            sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
            bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            missing, unexpected = model.load_state_dict(bb_sd, strict=False)
            print(f"[ver3-FT:{tag}] loaded {os.path.basename(enc_ckpt)} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    batch_size = 256
    steps = math.ceil(len(lab) / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    sampler = BalancedSampler(ds.labels[lab], eff_seed, power=0.0)

    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [ver3-FT:{tag}] seed={seed} kind={kind} ep={epochs} steps={steps} lr=1e-3(const) pow=0.0 aug=rotate_only ===", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps):
            li = lab[sampler(batch_size)]
            yl = torch.from_numpy(ds.labels[li]).to(device).long()
            with torch.no_grad():
                xin = wm.to_input(A.weak(ds.fetch(li, device), "rotate"))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(xin).float()
            loss = F.cross_entropy(logits, yl)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += float(loss.item())

        val_probs = predict_2ch_cached(model, ds, ds.val, s1_val, device) if isinstance(model, Blindspot2ChResNet18) else predict_single(model, ds, ds.val, device)
        val_m = compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if ep % 30 == 0 or ep == epochs:
            cm = val_m["confusion"]
            print(
                f"  ep={ep:02d}/{epochs} loss={tot/steps:.4f} val={val_m['macro_f1']:.4f} best={best_val_f1:.4f}@{best_ep} "
                f"S={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[6][8]} n->S={cm[8][6]}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    eval_and_save(tag, model, ds, dies_all, fr_all, best_ep, time.time() - t0, out_dir, dict(seed=seed, kind=kind, enc_ckpt=enc_ckpt), device, s1_val, s1_test)
    return best_path


def run_ver3_kd(a, mode, ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, raw_a_ckpt, raw_b_ckpt, bs2_ckpt, device):
    """Exact `ver3_ft` student loop + KD: 90ep, 28 steps/ep, constant lr=1e-3, wd=3e-4, pow=0.0, rotate-only, from-scratch ResNet-18."""
    tag = f"ver3_r18_{mode}"
    out_dir = os.path.join(a.out, f"p{a.frac:g}", f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip KD] {mjson_path} exists", flush=True)
        return

    rng_p = np.random.default_rng(0)
    hi_idx = np.sort(rng_p.choice(pool_hi, size=min(a.unlab_pool, len(pool_hi)), replace=False))
    packed_hi = np.array(ds.packed[hi_idx], copy=True)

    use_phys = mode in ("raw2_kd_phys", "dp_kd_phys")
    sparse_idx = np.sort(rng_p.choice(pool_sparse, size=min(8000, len(pool_sparse)), replace=False)) if use_phys else np.array([], dtype=np.int64)
    emp_idx = np.sort(rng_p.choice(pool_empty, size=min(8000, len(pool_empty)), replace=False)) if use_phys else np.array([], dtype=np.int64)

    cache_dir = os.path.join(a.out, "teacher_cache")
    os.makedirs(cache_dir, exist_ok=True)

    p_raw_f = os.path.join(cache_dir, f"p_ver3_rawA_s{a.seed}_n{len(hi_idx)}.npy")
    p_raw = np.load(p_raw_f) if os.path.exists(p_raw_f) else predict_r18_1ch_c4_ram(raw_a_ckpt, packed_hi, device)
    if not os.path.exists(p_raw_f):
        np.save(p_raw_f, p_raw)
        print(f"[Cache] p_ver3_rawA s{a.seed}: pred={np.bincount(p_raw.argmax(1), minlength=9).tolist()}", flush=True)

    if mode in ("raw2_kd", "raw2_kd_phys"):
        p_b_f = os.path.join(cache_dir, f"p_ver3_rawB_s{a.seed}_n{len(hi_idx)}.npy")
        p_b = np.load(p_b_f) if os.path.exists(p_b_f) else predict_r18_1ch_c4_ram(raw_b_ckpt, packed_hi, device)
        if not os.path.exists(p_b_f):
            np.save(p_b_f, p_b)
        p_hi = 0.5 * p_raw + 0.5 * p_b
    elif mode == "dp_kd_phys":
        p_bs_f = os.path.join(cache_dir, f"p_ver3_bs2_s{a.seed}_n{len(hi_idx)}.npy")
        if os.path.exists(p_bs_f):
            p_bs = np.load(p_bs_f)
        else:
            ck = torch.load(a.blindspot_ckpt, map_location="cpu", weights_only=True)
            bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device).eval()
            bs_net.load_state_dict(ck["state_dict"], strict=True)
            shared_s1 = os.path.join(REPO, "results", "dp_kd", "random", "teacher_cache", f"sys_i8_n{len(hi_idx)}.npy")
            local_s1 = os.path.join(cache_dir, f"sys1_i8_n{len(hi_idx)}.npy")
            if os.path.exists(shared_s1):
                s1_hi = np.load(shared_s1, mmap_mode="r")
            elif os.path.exists(local_s1):
                s1_hi = np.load(local_s1, mmap_mode="r")
            else:
                s1_hi = precompute_sys_int8(bs_net, ds, hi_idx, device)
                np.save(local_s1, s1_hi)
            p_bs = predict_r18_2ch_c4_ram(bs2_ckpt, bs_net, packed_hi, s1_hi, device)
            np.save(p_bs_f, p_bs)
            del bs_net
            torch.cuda.empty_cache()
            print(f"[Cache] p_ver3_bs2 s{a.seed}: pred={np.bincount(p_bs.argmax(1), minlength=9).tolist()}", flush=True)
        p_hi = 0.5 * p_raw + 0.5 * p_bs
    else:
        raise ValueError(mode)

    packed_sparse = np.array(ds.packed[sparse_idx], copy=True) if len(sparse_idx) > 0 else None
    packed_emp = np.array(ds.packed[emp_idx], copy=True) if len(emp_idx) > 0 else None

    u_weights = make_unlab_weights_pow(p_hi, power=0.35)
    u_cdf = np.cumsum(u_weights)
    u_cdf[-1] = 1.0

    # Exact ver3_ft student: from-scratch ResNet-18, 90ep, steps=28, constant lr=1e-3, wd=3e-4, pow=0.0, rotate-only!
    set_seed(a.seed)
    model = build_resnet18_1ch().to(device)
    batch_size = 256
    steps = math.ceil(len(lab) / batch_size)
    lab_sampler = BalancedSampler(ds.labels[lab], a.seed, power=0.0)
    u_rng = np.random.default_rng(a.seed + 777)

    def _tscale(p_np):
        t = torch.from_numpy(p_np).to(device=device, dtype=torch.float32)
        if a.temp != 1.0:
            t = torch.pow(t.clamp_min(1e-8), 1.0 / a.temp)
            t = t / t.sum(dim=1, keepdim=True)
        return t

    p_hi_gpu = _tscale(p_hi)
    p_emp_vec = np.full((1, NUM_CLASSES), 0.0025, dtype=np.float32)
    p_emp_vec[0, NONE_IDX] = 0.98
    p_emp_gpu = _tscale(p_emp_vec)

    n_emp_b = int(round(batch_size * a.low_fr_ratio * 0.5)) if (use_phys and packed_emp is not None) else 0
    n_sp_b = int(round(batch_size * a.low_fr_ratio * 0.5)) if (use_phys and packed_sparse is not None) else 0
    n_hi_b = batch_size - n_emp_b - n_sp_b

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [ver3-KD:{tag}] seed={a.seed} ep={a.epochs} steps={steps} hi={n_hi_b}/sp={n_sp_b}/emp={n_emp_b} lr=1e-3(const) pow=0.0 aug=rotate_only ===", flush=True)

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_sup = tot_kd = 0.0
        w_u = a.lam_u * min(1.0, ep / 10.0)
        for _ in range(steps):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()

            hi_pos = np.clip(np.searchsorted(u_cdf, u_rng.random(n_hi_b)), 0, len(hi_idx) - 1)
            raw_parts = [unpack2bit(torch.from_numpy(packed_hi[hi_pos]).to(device, non_blocking=True))]
            p_parts = [p_hi_gpu[torch.from_numpy(hi_pos).to(device)]]
            if n_sp_b > 0:
                sp_pos = u_rng.integers(0, len(packed_sparse), size=n_sp_b)
                raw_parts.append(unpack2bit(torch.from_numpy(packed_sparse[sp_pos]).to(device, non_blocking=True)))
                p_parts.append(p_emp_gpu.expand(n_sp_b, -1))
            if n_emp_b > 0:
                ep_pos = u_rng.integers(0, len(packed_emp), size=n_emp_b)
                raw_parts.append(unpack2bit(torch.from_numpy(packed_emp[ep_pos]).to(device, non_blocking=True)))
                p_parts.append(p_emp_gpu.expand(n_emp_b, -1))

            with torch.no_grad():
                x_l = wm.to_input(A.weak(ds.fetch(l_idx, device), "rotate"))
                x_u = wm.to_input(A.weak(torch.cat(raw_parts, dim=0), "rotate"))
                p_u = torch.cat(p_parts, dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lg_all = model(torch.cat([x_l, x_u], dim=0))
                lg_l, lg_u = lg_all[:batch_size], lg_all[batch_size:]
                l_sup = F.cross_entropy(lg_l.float(), y_l)
                l_kd = F.kl_div(F.log_softmax(lg_u.float() / a.temp, dim=1), p_u, reduction="batchmean") * (a.temp ** 2)
                loss = l_sup + w_u * l_kd

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_sup += float(l_sup.item())
            tot_kd += float(l_kd.item())

        val_m = compute_metrics(ds.labels[ds.val], predict_single(model, ds, ds.val, device))
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if ep % 30 == 0 or ep == a.epochs:
            cm = val_m["confusion"]
            print(
                f"  ep={ep:02d}/{a.epochs} sup={tot_sup/steps:.4f} kd={tot_kd/steps:.4f} val={val_m['macro_f1']:.4f} "
                f"best={best_val_f1:.4f}@{best_ep} S={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[6][8]} n->S={cm[8][6]}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    eval_and_save(tag, model, ds, dies_all, fr_all, best_ep, time.time() - t0, out_dir, dict(seed=a.seed, mode=mode, use_phys=use_phys), device)


def main():
    p = argparse.ArgumentParser(description="Exact ver3_ft Fair Comparison of DP-KD-Phys on ResNet-18")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--unlab_pool", type=int, default=60000)
    p.add_argument("--low_fr_ratio", type=float, default=0.06)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\dp_kd_resnet18_ver3")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        print("=== CPU SMOKE TEST (Exact ver3_ft ResNet-18 DP-KD-Phys) ===")
        torch.manual_seed(0)
        bs_net = C4BlindspotNet(width=24, shift=4, radial_bins=8).eval()
        m1 = build_resnet18_1ch()
        m2 = Blindspot2ChResNet18(bs_net, NUM_CLASSES)
        x = wm.to_input(torch.randint(0, 3, (2, 1, 96, 96)).float())
        l1 = F.cross_entropy(m1(x), torch.tensor([0, 6]))
        l2 = F.cross_entropy(m2(x), torch.tensor([0, 6]))
        (l1 + l2).backward()
        assert torch.isfinite(l1) and torch.isfinite(l2)
        print("  ver3_ft ResNet-18 1-ch & 2-ch OK! === SMOKE TEST PASSED ===")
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
    lab = ds.labeled_subset(a.frac, seed=a.seed)

    n_fail_all = np.round(fr_all * dies_all.astype(np.float64)).astype(np.int64)
    pool_hi = ds.unlabeled[fr_all[ds.unlabeled] > 0.02]
    pool_sparse = ds.unlabeled[(n_fail_all[ds.unlabeled] >= 1) & (n_fail_all[ds.unlabeled] <= 4)]
    pool_empty = ds.unlabeled[n_fail_all[ds.unlabeled] == 0]

    # SimCLR ver3 encoder ckpt (per-seed if present for seed 0/1, else seed0 shared)
    simclr_s = os.path.join(a.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{a.seed}", "simclr_random_cut_e50.pt")
    if not os.path.exists(simclr_s):
        simclr_s = os.path.join(a.cache, "ver3", "runs", "resnet18", "p0.05", "seed0", "simclr_random_cut_e50.pt")

    t_dir = os.path.join(a.out, f"p{a.frac:g}", f"seed{a.seed}", "teachers")
    base_dir = os.path.join(a.out, f"p{a.frac:g}", f"seed{a.seed}")

    # 1. Exact ver3_ft supervised baselines & offline teachers
    raw_a = train_ver3_supervised("ver3_r18_nossl", "raw_1ch", ds, lab, dies_all, fr_all, None, a.blindspot_ckpt, base_dir, a.seed, a.epochs, device, a.overwrite)
    train_ver3_supervised("ver3_r18_simclr", "raw_1ch", ds, lab, dies_all, fr_all, simclr_s, a.blindspot_ckpt, base_dir, a.seed, a.epochs, device, a.overwrite)
    raw_b = train_ver3_supervised("ver3_r18_rawB", "raw_1ch_b", ds, lab, dies_all, fr_all, None, a.blindspot_ckpt, t_dir, a.seed, a.epochs, device, a.overwrite)
    bs_2c = train_ver3_supervised("ver3_r18_bs2ch", "bs_2ch", ds, lab, dies_all, fr_all, None, a.blindspot_ckpt, t_dir, a.seed, a.epochs, device, a.overwrite)

    # 2. Exact ver3_ft KD comparison: raw2_kd -> raw2_kd_phys -> dp_kd_phys (2x2 factorial!)
    run_ver3_kd(a, "raw2_kd", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, raw_a, raw_b, bs_2c, device)
    run_ver3_kd(a, "raw2_kd_phys", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, raw_a, raw_b, bs_2c, device)
    run_ver3_kd(a, "dp_kd_phys", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, raw_a, raw_b, bs_2c, device)


if __name__ == "__main__":
    main()
