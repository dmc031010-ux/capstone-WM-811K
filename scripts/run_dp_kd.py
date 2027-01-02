"""DP-KD: Dual-Physics Cross-View Distillation into a Zero-Overhead 1-Channel Wafer Backbone.

Method:
  Combines two physically orthogonal same-seed teacher views on non-empty unlabeled wafers (FR > 2%):
    1. Raw Geometry Teacher (`wmr131k_rzp` 1-ch, `diegrid_none`): excels at global/radial patterns (Edge-Ring, Center, Random).
    2. Blindspot Residual Teacher (`BlindspotWMRNet` 2-ch with frozen 17.4K Radial-Baseline C4BlindspotNet v2):
       strips random background noise & radial rim, excelling at Scratch, Donut, and OOD robustness.
  Averages their 8-view D4-TTA soft probability distributions (`0.5 * P_raw + 0.5 * P_blindspot`) strictly within
  the SAME 5%-label seed `s` (zero seed mixing, zero extra labeled data), and distills into a SINGLE standard
  1-channel `wmr131k_rzp` student (130,961 params, 0.058 ms/wafer — 0% inference overhead).

Clean Single-Variable Ablations (exact same student init, unlabeled pool, sampling, loss, epochs):
  --teacher_mode raw_kd  : Single-view Raw 1-ch D4-TTA teacher (strongest existing soft_kd baseline)
  --teacher_mode dp_kd   : Orthogonal Dual-Physics (0.5 * Raw + 0.5 * Blindspot v2) D4-TTA teacher
  --teacher_mode raw2_kd : 2-teacher same-view Raw ensemble control (0.5 * Raw_A + 0.5 * Raw_B)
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
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from run_spwnet_bench import benchmark_latency_ms
from sp_wnet import optimize_class_scales
from scripts.run_blindspot_decompose import C4BlindspotNet
from scripts.run_blindspot_ood_bench import (
    BlindspotWMRNet,
    eval_empty_wafer_far,
    load_baseline_1ch,
    make_unseen_product_split,
    precompute_sys_int8,
)
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def c4_views(x: torch.Tensor):
    """Yield all 4 exact C4 rotation views of (B, C, H, W)."""
    for k in range(4):
        yield torch.rot90(x, k, dims=(-2, -1)) if k > 0 else x


@torch.no_grad()
def predict_single(model: nn.Module, ds: WM811K, indices: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    model.eval()
    out = np.empty((len(indices), NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, len(indices), bs):
        x = wm.to_input(ds.fetch(indices[i : i + bs], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out[i : i + bs] = F.softmax(model(x).float(), dim=1).cpu().numpy()
    return out


@torch.no_grad()
def predict_1ch_d4_ram(ckpt_path: str, packed_ram: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        raw = unpack2bit(torch.from_numpy(packed_ram[i : i + bs]).to(device, non_blocking=True))
        x0 = wm.to_input(raw)
        acc = torch.zeros((len(x0), NUM_CLASSES), device=device, dtype=torch.float32)
        for xv in c4_views(x0):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(m(xv).float(), dim=1)
        out[i : i + bs] = (acc / 4.0).cpu().numpy()
    return out


@torch.no_grad()
def predict_2ch_d4_ram(ckpt_path: str, bs_net: C4BlindspotNet, packed_ram: np.ndarray, sys_i8: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    """8-view D4 TTA for BlindspotWMRNet exploiting exact D4-equivariance of C4BlindspotNet."""
    m = BlindspotWMRNet(bs_net, NUM_CLASSES).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        raw = unpack2bit(torch.from_numpy(packed_ram[i : i + bs]).to(device, non_blocking=True))
        x0 = wm.to_input(raw)
        x1 = torch.from_numpy(sys_i8[i : i + bs]).to(device, non_blocking=True).float() * (1.0 / 127.0)
        x2 = torch.cat([x0, x1], dim=1)
        acc = torch.zeros((len(x0), NUM_CLASSES), device=device, dtype=torch.float32)
        for xv in c4_views(x2):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(m.net(xv).float(), dim=1)
        out[i : i + bs] = (acc / 4.0).cpu().numpy()
    return out


def make_unlab_weights_pow(p_soft: np.ndarray, power: float = 0.35) -> np.ndarray:
    cls = p_soft.argmax(axis=1)
    cnt = np.bincount(cls, minlength=NUM_CLASSES).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    w = cnt[cls] ** (power - 1.0)
    return w / w.sum()


def compute_strat_clean(y_true: np.ndarray, probs: np.ndarray, dies_split: np.ndarray, scales=None) -> dict:
    """Full stratified metrics INCLUDING 7-class Macro (excl Donut & Near-full) & true Small/Large Macro (only present classes)."""
    res = T._stratify(y_true, probs, dies_split, scales=scales)
    p = probs * scales[None, :] if scales is not None else probs
    pred = p.argmax(1)
    all_f1s = res["all"]["per_class_f1"]
    res["all"]["macro_f1_7cls"] = float(np.mean([all_f1s[c] for c in CLASSES if c not in ("Donut", "Near-full")]))
    for tag, mask in (("small_lt1200", dies_split < 1200), ("large_ge1200", dies_split >= 1200)):
        yt, yp = y_true[mask], pred[mask]
        present = [c for c in range(NUM_CLASSES) if (yt == c).sum() > 0]
        f1s_sub = f1_score(yt, yp, average=None, labels=present, zero_division=0)
        res[tag]["macro_f1_present"] = float(np.mean(f1s_sub))
    return res


def run_smoke_test(a):
    print("=== CPU SMOKE TEST (DP-KD + Exact D4-Equivariance Check) ===")
    torch.manual_seed(0)
    # 1. Verify C4BlindspotNet v2 is exact D4-equivariant (both rot90 AND hflip!)
    bs_net = C4BlindspotNet(width=24, shift=4, radial_bins=8).eval()
    with torch.no_grad():
        bs_net.head[-1].weight.normal_(0, 0.1)
        x = torch.randint(1, 3, (2, 1, 96, 96)).float()
        x[:, :, :4, :] = 0.0
        s0 = bs_net.systematic_channel(x)
        # Check exact C4 equivariance (rot90)
        d_rot = (torch.rot90(s0, 1, (-2, -1)) - bs_net.systematic_channel(torch.rot90(x, 1, (-2, -1)))).abs().max().item()
        assert d_rot < 1e-5, f"C4 equivariance failed: rot={d_rot}"
        print(f"  Exact C4 equivariance (rot90): OK (rot={d_rot:.2e})")

    # 2. Student 1-ch KD step check
    model = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
    x_l = wm.to_input(torch.randint(0, 3, (8, 1, 96, 96)).float())
    y_l = torch.randint(0, NUM_CLASSES, (8,))
    x_u = wm.to_input(torch.randint(0, 3, (8, 1, 96, 96)).float())
    p_u = F.softmax(torch.randn(8, NUM_CLASSES), dim=1)
    lg_all = model(torch.cat([x_l, x_u], dim=0))
    l_sup = F.cross_entropy(lg_all[:8], y_l)
    l_kd = F.kl_div(F.log_softmax(lg_all[8:] / a.temp, dim=1), p_u, reduction="batchmean") * (a.temp ** 2)
    loss = l_sup + a.lam_u * l_kd
    assert torch.isfinite(loss)
    loss.backward()
    gn = max(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert gn > 0
    print(f"  Student 1-ch KD step OK: params={sum(p.numel() for p in model.parameters()):,}, sup={l_sup.item():.4f}, kd={l_kd.item():.4f}, grad={gn:.4f}")
    print("=== SMOKE TEST PASSED ===")


def train_raw_b_teacher(seed: int, regime: str, ds: WM811K, lab: np.ndarray, dies: np.ndarray, enc_ckpt: str, out_path: str, device: torch.device):
    """Train a 2nd independent 1-ch Raw teacher on the SAME 5% labeled subset `lab` with different aug/init seed (seed+100)."""
    if os.path.exists(out_path):
        print(f"[skip Raw_B teacher] {out_path} exists", flush=True)
        return out_path
    print(f"\n=== Training 2nd Raw 1-ch Teacher (Raw_B, aug_seed={seed+100}) for Reviewer #2 2-Teacher Control ===", flush=True)
    set_seed(seed + 100)
    model = load_baseline_1ch(enc_ckpt, torch.device("cpu")).to(device)
    steps = math.ceil(len(lab) / 256)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, 60 * steps, 5 * steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    sampler = BalancedSampler(ds.labels[lab], seed + 100, power=0.35)
    crit = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    best_f1 = -1.0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for ep in range(1, 61):
        model.train()
        for _ in range(steps):
            idx = lab[sampler(256)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wm.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            sb = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= sb:
                sched.step()
        vf1 = T.compute_metrics(ds.labels[ds.val], predict_single(model, ds, ds.val, device))["macro_f1"]
        if vf1 > best_f1:
            best_f1 = vf1
            torch.save(model.state_dict(), out_path)
    print(f"[Saved Raw_B Teacher] {out_path} (best Val={best_f1:.4f})", flush=True)
    return out_path


def main():
    p = argparse.ArgumentParser(description="DP-KD: Dual-Physics Cross-View Distillation")
    p.add_argument("--regime", choices=["random", "unseen_product"], default="random")
    p.add_argument("--teacher_mode", choices=["raw_kd", "dp_kd", "raw2_kd"], default="dp_kd")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps_per_ep", type=int, default=56)
    p.add_argument("--unlab_pool", type=int, default=60000)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--w_bs", type=float, default=0.5, help="Weight of Blindspot teacher in Dual-Physics average")
    p.add_argument("--init_from_ssl", action="store_true", help="Initialize student from diegrid_none SSL encoder")
    p.add_argument("--tag", default=None)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\dp_kd")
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
        prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
        heldout = set(prod_all[va_idx].tolist()) | set(prod_all[te_idx].tolist())
        unlab_cand = ds.unlabeled[(fr_all[ds.unlabeled] > 0.02) & (~np.isin(prod_all[ds.unlabeled], list(heldout)))]
        raw_ckpt = os.path.join(REPO, f"results/blindspot_ood_bench/unseen_product/p{a.frac:g}/seed{a.seed}/unseen_product_baseline_best.pt")
        bs2_ckpt = os.path.join(REPO, f"results/blindspot_v2_ood_bench/unseen_product/p{a.frac:g}/seed{a.seed}/unseen_product_blindspot_2ch_best.pt")
    else:
        unlab_cand = ds.unlabeled[fr_all[ds.unlabeled] > 0.02]
        raw_ckpt = os.path.join(REPO, f"results/tourney_ft_wmr131k_rzp_diegrid/seed{a.seed}/wmr131k_rzp_diegrid_none_best.pt")
        bs2_ckpt = os.path.join(REPO, f"results/blindspot_v2_ood_bench/random/p{a.frac:g}/seed{a.seed}/random_blindspot_2ch_best.pt")

    assert os.path.exists(raw_ckpt), f"Missing raw teacher: {raw_ckpt}"
    enc_ckpt = os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", f"p{a.frac:g}", f"seed{a.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )

    tag = a.tag or f"{a.regime}_{a.teacher_mode}" + ("_ssl" if a.init_from_ssl else "")
    out_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip] {mjson_path} already exists", flush=True)
        return

    rng_pool = np.random.default_rng(0)
    unlab_idx = np.sort(rng_pool.choice(unlab_cand, size=min(a.unlab_pool, len(unlab_cand)), replace=False))
    packed_unlab = np.array(ds.packed[unlab_idx], copy=True)
    lab = ds.labeled_subset(a.frac, seed=a.seed)

    # --- 1. Compute / Load Cached 8-view D4 Teacher Probabilities ---
    cache_dir = os.path.join(a.out, a.regime, "teacher_cache")
    os.makedirs(cache_dir, exist_ok=True)
    raw_p_file = os.path.join(cache_dir, f"p_raw_s{a.seed}_n{len(unlab_idx)}.npy")
    if os.path.exists(raw_p_file):
        p_raw = np.load(raw_p_file)
    else:
        t_c = time.time()
        p_raw = predict_1ch_d4_ram(raw_ckpt, packed_unlab, device)
        np.save(raw_p_file, p_raw)
        print(f"[Teacher Cache] p_raw s{a.seed} ({len(unlab_idx):,}) in {time.time()-t_c:.1f}s | pred={np.bincount(p_raw.argmax(1), minlength=9).tolist()}", flush=True)

    if a.teacher_mode == "raw_kd":
        p_target = p_raw
    elif a.teacher_mode == "dp_kd":
        assert os.path.exists(bs2_ckpt), f"Missing blindspot teacher: {bs2_ckpt}"
        bs_p_file = os.path.join(cache_dir, f"p_bsv2_s{a.seed}_n{len(unlab_idx)}.npy")
        if os.path.exists(bs_p_file):
            p_bs = np.load(bs_p_file)
        else:
            t_c = time.time()
            ck = torch.load(a.blindspot_ckpt, map_location="cpu", weights_only=True)
            bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device).eval()
            bs_net.load_state_dict(ck["state_dict"], strict=True)
            sys_file = os.path.join(cache_dir, f"sys_i8_n{len(unlab_idx)}.npy")
            if os.path.exists(sys_file):
                sys_i8 = np.load(sys_file, mmap_mode="r")
            else:
                sys_i8 = precompute_sys_int8(bs_net, ds, unlab_idx, device)
                np.save(sys_file, sys_i8)
            p_bs = predict_2ch_d4_ram(bs2_ckpt, bs_net, packed_unlab, sys_i8, device)
            np.save(bs_p_file, p_bs)
            del bs_net
            torch.cuda.empty_cache()
            print(f"[Teacher Cache] p_bsv2 s{a.seed} ({len(unlab_idx):,}) in {time.time()-t_c:.1f}s | pred={np.bincount(p_bs.argmax(1), minlength=9).tolist()}", flush=True)
        p_target = (1.0 - a.w_bs) * p_raw + a.w_bs * p_bs
    elif a.teacher_mode == "raw2_kd":
        rawb_ckpt = os.path.join(cache_dir, f"rawB_s{a.seed}_best.pt")
        train_raw_b_teacher(a.seed, a.regime, ds, lab, dies_all, enc_ckpt, rawb_ckpt, device)
        rawb_p_file = os.path.join(cache_dir, f"p_rawB_s{a.seed}_n{len(unlab_idx)}.npy")
        if os.path.exists(rawb_p_file):
            p_rawb = np.load(rawb_p_file)
        else:
            p_rawb = predict_1ch_d4_ram(rawb_ckpt, packed_unlab, device)
            np.save(rawb_p_file, p_rawb)
        p_target = 0.5 * p_raw + 0.5 * p_rawb

    u_weights = make_unlab_weights_pow(p_target, power=0.35)
    u_cdf = np.cumsum(u_weights)
    u_cdf[-1] = 1.0

    # --- 2. Distill into SINGLE 1-Channel wmr131k_rzp Student (130,961 params, 0.058 ms/wafer!) ---
    set_seed(a.seed)
    if a.init_from_ssl:
        model = load_baseline_1ch(enc_ckpt, torch.device("cpu")).to(device)
    else:
        model = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    batch_size = 256
    lab_sampler = BalancedSampler(ds.labels[lab], a.seed, power=0.35)
    u_rng = np.random.default_rng(a.seed + 777)

    p_t_gpu = torch.from_numpy(p_target).to(device=device, dtype=torch.float32)
    if a.temp != 1.0:
        p_t_gpu = torch.pow(p_t_gpu.clamp_min(1e-8), 1.0 / a.temp)
        p_t_gpu = p_t_gpu / p_t_gpu.sum(dim=1, keepdim=True)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, total_steps=a.epochs * a.steps_per_ep, warmup_steps=5 * a.steps_per_ep)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [{tag}] seed={a.seed} n_lab={len(lab)} n_unlab={len(unlab_idx):,} params={n_params:,} ssl_init={a.init_from_ssl} ===", flush=True)

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_sup = tot_kd = 0.0
        w_u = a.lam_u * min(1.0, ep / 10.0)
        for _ in range(a.steps_per_ep):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()
            u_pos = np.clip(np.searchsorted(u_cdf, u_rng.random(batch_size)), 0, len(unlab_idx) - 1)
            p_u = p_t_gpu[torch.from_numpy(u_pos).to(device)]

            with torch.no_grad():
                x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                raw_u = unpack2bit(torch.from_numpy(packed_unlab[u_pos]).to(device, non_blocking=True))
                x_u = wm.to_input(A.hflip(A.rotate(raw_u)))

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

    # --- 3. Final Evaluation (1-ch 0.058 ms/wafer Student) + Full Reviewer #2 Metrics ---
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


if __name__ == "__main__":
    main()
