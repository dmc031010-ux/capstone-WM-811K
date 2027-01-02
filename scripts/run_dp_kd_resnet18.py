"""Cross-Backbone Validation of DP-KD-Phys on Standard ResNet-18 (11.17M params, 0% inference overhead).

Proves DP-KD-Phys is genuinely model-agnostic:
  - Student: vanilla torchvision ResNet-18 (`in_ch=1`, 11,174,857 params, from scratch — NO custom SSL encoder!)
  - Offline Teacher 1 (Raw_A): vanilla ResNet-18 (`in_ch=1`)
  - Offline Teacher 2 (Control `raw2_kd`): 2nd independent ResNet-18 (`Raw_B`, `in_ch=1`)
  - Offline Teacher 2 (OURS `dp_kd_phys`): `Blindspot2ChResNet18` = frozen `C4BlindspotNet` (17K) + ResNet-18 (`in_ch=2`)
  - Physical Conservation Anchor (`n_fail <= 4` -> soft 0.98 `none`, 6% of KD batch)

Supports `official` (OffTrain 54.4K @ 10% -> OffTest 118,595, Seen 88.5K + Unseen 30.1K + Empty/Near-Empty FAR),
`strict_unseen` (0% product overlap across Blindspot + KD + FT), and `random` (5% Random Split).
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

import torchvision.models as tv_models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from run_spwnet_bench import benchmark_latency_ms
from sp_wnet import optimize_class_scales
from scripts.run_blindspot_decompose import C4BlindspotNet
from scripts.run_blindspot_ood_bench import eval_empty_wafer_far, make_unseen_product_split, precompute_sys_int8
from scripts.run_bsd_ssl import train_strict_blindspot_teacher
from scripts.run_dp_kd import c4_views, compute_strat_clean, make_unlab_weights_pow, predict_single
from scripts.run_dp_kd_v2 import OFFICIAL_SPLIT_PATH, make_official_split
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_resnet18_1ch(init: str = "scratch") -> nn.Module:
    m = wm.build_model("resnet18", NUM_CLASSES, in_ch=1)
    if init == "imagenet":
        ref = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        sd = ref.state_dict()
        sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"} and len(unexpected) == 0, f"bad imagenet load: {missing}, {unexpected}"
    return m


class Blindspot2ChResNet18(nn.Module):
    """Offline 2-channel Blindspot Teacher using vanilla ResNet-18 (`in_ch=2`): [raw, tanh(Delta_radial/2)]."""

    def __init__(self, blindspot: C4BlindspotNet, num_classes: int = NUM_CLASSES, init: str = "scratch"):
        super().__init__()
        self.blindspot = blindspot
        for p in self.blindspot.parameters():
            p.requires_grad_(False)
        self.blindspot.eval()
        self.net = wm.build_model("resnet18", num_classes, in_ch=2)
        if init == "imagenet":
            ref = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
            sd = ref.state_dict()
            w1 = sd["conv1.weight"].sum(dim=1, keepdim=True)
            w2 = torch.zeros(w1.shape[0], 2, w1.shape[2], w1.shape[3], dtype=w1.dtype)
            w2[:, 0:1] = w1
            sd["conv1.weight"] = w2
            sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            missing, unexpected = self.net.load_state_dict(sd, strict=False)
            assert set(missing) == {"fc.weight", "fc.bias"} and len(unexpected) == 0, f"bad imagenet2ch load: {missing}, {unexpected}"

    def train(self, mode: bool = True):
        super().train(mode)
        self.blindspot.eval()
        return self

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        if x_in.shape[1] == 2:
            return self.net(x_in)
        with torch.no_grad():
            s1 = self.blindspot.systematic_channel(x_in * 2.0).to(x_in.dtype)
        return self.net(torch.cat([x_in, s1], dim=1))


def make_cached_predict_r18_2ch(val_idx, val_s1_i8):
    orig = T.predict_probs

    @torch.no_grad()
    def _predict(model, ds, idx, device, bs=512):
        if not isinstance(model, Blindspot2ChResNet18):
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


@torch.no_grad()
def predict_r18_1ch_c4_ram(ckpt_path: str, packed_ram: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    m = build_resnet18_1ch().to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        x0 = wm.to_input(unpack2bit(torch.from_numpy(packed_ram[i : i + bs]).to(device, non_blocking=True)))
        acc = torch.zeros((len(x0), NUM_CLASSES), device=device, dtype=torch.float32)
        for xv in c4_views(x0):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(m(xv).float(), dim=1)
        out[i : i + bs] = (acc / 4.0).cpu().numpy()
    return out


@torch.no_grad()
def predict_r18_2ch_c4_ram(ckpt_path: str, bs_net: C4BlindspotNet, packed_ram: np.ndarray, s1_i8: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    m = Blindspot2ChResNet18(bs_net, NUM_CLASSES).to(device)
    m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    m.eval()
    n = len(packed_ram)
    out = np.empty((n, NUM_CLASSES), dtype=np.float32)
    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        x0 = wm.to_input(unpack2bit(torch.from_numpy(packed_ram[i : i + bs]).to(device, non_blocking=True)))
        x1 = torch.from_numpy(np.array(s1_i8[i : i + bs], copy=True)).to(device, non_blocking=True).float() * (1.0 / 127.0)
        x2 = torch.cat([x0, x1], dim=1)
        acc = torch.zeros((len(x0), NUM_CLASSES), device=device, dtype=torch.float32)
        for xv in c4_views(x2):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                acc += F.softmax(m.net(xv).float(), dim=1)
        out[i : i + bs] = (acc / 4.0).cpu().numpy()
    return out


def eval_near_empty_far(model, ds, fr_all, device):
    use_amp = device.type == "cuda"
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
    return near_empty


def train_r18_supervised(tag, kind, ds, lab, dies_all, fr_all, bs_ckpt, out_dir, seed, epochs, lr, init, device, overwrite=False):
    """Train vanilla ResNet-18 (`raw_1ch`, `raw_1ch_b`, or `bs_2ch`) with identical 60-ep recipe."""
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    if os.path.exists(best_path) and os.path.exists(mjson_path) and not overwrite:
        print(f"[skip] {best_path} exists", flush=True)
        return best_path

    if kind == "bs_2ch":
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8))
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bs_gpu = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device)
        bs_gpu.load_state_dict(ck["state_dict"], strict=True)
        t_pc = time.time()
        val_s1 = precompute_sys_int8(bs_gpu, ds, ds.val, device)
        print(f"[Precompute R18-2ch Val] val={val_s1.shape} in {time.time()-t_pc:.1f}s", flush=True)
        del bs_gpu
        torch.cuda.empty_cache()
        T.predict_probs = make_cached_predict_r18_2ch(ds.val, val_s1)

        def build(spec, args):
            return Blindspot2ChResNet18(bs_net, NUM_CLASSES, init=init)
    else:
        from run_spwnet_bench import predict_probs as orig_pred
        T.predict_probs = orig_pred

        def build(spec, args):
            return build_resnet18_1ch(init=init)

    T.build_model_from_spec = build
    eff_seed = seed + 100 if kind == "raw_1ch_b" else seed
    spec = dict(arch="resnet18", init=init, kind=kind, lr=lr, wd=3e-4, warmup_epochs=5, label_smoothing=0.0, n_lab=len(lab))
    args = types.SimpleNamespace(
        out_dir=out_dir, overwrite=overwrite, seed=eff_seed, epochs=epochs, batch_size=256,
        lr=lr, wd=3e-4, warmup_epochs=5, sample_pow=0.35, label_smoothing=0.0, gate_reg=0.0, dropout=0.0,
    )
    T.run_one_config(tag, spec, ds, lab, dies_all[ds.val], dies_all[ds.test], args, device)

    # Also attach OOD Empty & Near-Empty FAR for 1-ch Base so comparison table is 100% complete
    if kind == "raw_1ch":
        m = build_resnet18_1ch().to(device)
        m.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        m.eval()
        far_emp = eval_empty_wafer_far(m, ds, fr_all, device)
        far_near = eval_near_empty_far(m, ds, fr_all, device)
        with open(mjson_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        payload["empty_wafer_ood"] = far_emp
        payload["near_empty_ood_far_pct"] = far_near
        with open(mjson_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(
            f"  [Base FAR] 0%={far_emp['far_pct']:.2f}%, 0-0.5%={far_near['fr_0_0.5pct']:.2f}%, 0.5-2%={far_near['fr_0.5_2pct']:.2f}%",
            flush=True,
        )
    return best_path


def run_r18_kd(a, mode, ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, bs_ckpt, raw_a_ckpt, raw_b_ckpt, bs2_ckpt, device):
    tag = f"{a.regime}_r18_{a.init}_{mode}"
    out_dir = os.path.join(a.out, f"{a.regime}_{a.init}", f"p{a.frac:g}", f"seed{a.seed}")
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

    cache_dir = os.path.join(a.out, f"{a.regime}_{a.init}", "teacher_cache")
    os.makedirs(cache_dir, exist_ok=True)

    p_raw_f = os.path.join(cache_dir, f"p_r18_rawA_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
    if os.path.exists(p_raw_f):
        p_raw = np.load(p_raw_f)
    else:
        p_raw = predict_r18_1ch_c4_ram(raw_a_ckpt, packed_hi, device)
        np.save(p_raw_f, p_raw)
        print(f"[Cache] p_r18_rawA s{a.seed}: pred={np.bincount(p_raw.argmax(1), minlength=9).tolist()}", flush=True)

    if mode in ("raw2_kd", "raw2_kd_phys"):
        p_b_f = os.path.join(cache_dir, f"p_r18_rawB_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
        if os.path.exists(p_b_f):
            p_b = np.load(p_b_f)
        else:
            p_b = predict_r18_1ch_c4_ram(raw_b_ckpt, packed_hi, device)
            np.save(p_b_f, p_b)
        p_hi = 0.5 * p_raw + 0.5 * p_b
    elif mode == "dp_kd_phys":
        p_bs_f = os.path.join(cache_dir, f"p_r18_bs2_s{a.seed}_f{a.frac:g}_n{len(hi_idx)}.npy")
        if os.path.exists(p_bs_f):
            p_bs = np.load(p_bs_f)
        else:
            ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
            bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device).eval()
            bs_net.load_state_dict(ck["state_dict"], strict=True)
            # Reuse existing sys1_i8 cache from dp_kd_v2 if exact same pool size!
            shared_s1 = os.path.join(REPO, "results", "dp_kd_v2", a.regime, "teacher_cache", f"sys1_i8_n{len(hi_idx)}.npy")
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
            print(f"[Cache] p_r18_bs2 s{a.seed}: pred={np.bincount(p_bs.argmax(1), minlength=9).tolist()}", flush=True)
        p_hi = 0.5 * p_raw + 0.5 * p_bs
    else:
        raise ValueError(mode)

    packed_sparse = np.array(ds.packed[sparse_idx], copy=True) if len(sparse_idx) > 0 else None
    packed_emp = np.array(ds.packed[emp_idx], copy=True) if len(emp_idx) > 0 else None

    u_weights = make_unlab_weights_pow(p_hi, power=0.35)
    u_cdf = np.cumsum(u_weights)
    u_cdf[-1] = 1.0

    # 1-ch ResNet-18 Student (11,174,857 params, identical init — 0% inference overhead!)
    set_seed(a.seed)
    model = build_resnet18_1ch(init=a.init).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    batch_size = 256
    lab_sampler = BalancedSampler(ds.labels[lab], a.seed, power=0.35)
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

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=3e-4)
    sched = T._make_scheduler(opt, total_steps=a.epochs * a.steps_per_ep, warmup_steps=5 * a.steps_per_ep)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()
    print(f"\n=== [{tag}] seed={a.seed} n_lab={len(lab)} hi={n_hi_b}/sp={n_sp_b}/emp={n_emp_b} params={n_params:,} ===", flush=True)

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
            if n_sp_b > 0:
                sp_pos = u_rng.integers(0, len(packed_sparse), size=n_sp_b)
                raw_parts.append(unpack2bit(torch.from_numpy(packed_sparse[sp_pos]).to(device, non_blocking=True)))
                p_parts.append(p_emp_gpu.expand(n_sp_b, -1))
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
    near_empty = eval_near_empty_far(model, ds, fr_all, device)

    va, ta, tt = val_s["all"], test_s["all"], test_ts["all"]
    elapsed = round(time.time() - t0, 1)
    payload = dict(
        tag=tag, mode=mode, spec=vars(a), params=n_params, best_ep=best_ep, train_sec=elapsed, ms_per_wafer=round(lat_ms, 5),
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


def run_smoke_test(init: str = "imagenet"):
    print(f"=== CPU SMOKE TEST (ResNet-18 Cross-Backbone DP-KD-Phys, init={init}) ===")
    torch.manual_seed(0)
    bs_net = C4BlindspotNet(width=24, shift=4, radial_bins=8).eval()
    m1 = build_resnet18_1ch(init=init)
    m2 = Blindspot2ChResNet18(bs_net, NUM_CLASSES, init=init)
    x = torch.randint(0, 3, (2, 1, 96, 96)).float()
    x_in = wm.to_input(x)
    lg1 = m1(x_in)
    lg2 = m2(x_in)
    assert lg1.shape == (2, NUM_CLASSES) and lg2.shape == (2, NUM_CLASSES)
    loss = F.cross_entropy(lg1, torch.tensor([0, 6])) + F.cross_entropy(lg2, torch.tensor([0, 6]))
    assert torch.isfinite(loss)
    loss.backward()
    g1 = max(p.grad.norm().item() for p in m1.parameters() if p.grad is not None)
    g2 = max(p.grad.norm().item() for p in m2.net.parameters() if p.grad is not None)
    assert g1 > 0 and g2 > 0 and all(p.grad is None for p in m2.blindspot.parameters())
    print(f"  ResNet-18 1-ch params={sum(p.numel() for p in m1.parameters()):,} (grad={g1:.4f})")
    print(f"  ResNet-18 2-ch Blindspot params={sum(p.numel() for p in m2.net.parameters()):,} (grad={g2:.4f}, frozen_bs=True)")
    print("=== SMOKE TEST PASSED ===")


def main():
    p = argparse.ArgumentParser(description="Cross-Backbone DP-KD-Phys Validation on ResNet-18 (2x2 Factorial)")
    p.add_argument("--regime", choices=["official", "strict_unseen", "random"], default="official")
    p.add_argument("--init", choices=["imagenet", "scratch"], default="imagenet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps_per_ep", type=int, default=56)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--unlab_pool", type=int, default=60000)
    p.add_argument("--low_fr_ratio", type=float, default=0.06)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\dp_kd_resnet18")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test(a.init)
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

    if a.regime == "official":
        codes = np.load(OFFICIAL_SPLIT_PATH)
        ds.train, ds.val, ds.test = make_official_split(ds.labels, codes, seed=0)
        unlab_ok = ds.unlabeled
        bs_ckpt = a.blindspot_ckpt
    elif a.regime == "strict_unseen":
        tr_idx, va_idx, te_idx = make_unseen_product_split(ds.labels, shapes_dies, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
        heldout = set(prod_all[va_idx].tolist()) | set(prod_all[te_idx].tolist())
        unlab_ok = ds.unlabeled[~np.isin(prod_all[ds.unlabeled], list(heldout))]
        bs_ckpt = os.path.join(REPO, "results", "dp_kd_v2", "strict_unseen", "strict_blindspot_w24_s4_r8_e6.pt")
        if not os.path.exists(bs_ckpt):
            train_strict_blindspot_teacher(ds, unlab_ok, fr_all, bs_ckpt, device, seed=0)
    else:
        unlab_ok = ds.unlabeled
        bs_ckpt = a.blindspot_ckpt

    n_fail_all = np.round(fr_all * dies_all.astype(np.float64)).astype(np.int64)
    pool_hi = unlab_ok[fr_all[unlab_ok] > 0.02]
    pool_sparse = unlab_ok[(n_fail_all[unlab_ok] >= 1) & (n_fail_all[unlab_ok] <= 4)]
    pool_empty = unlab_ok[n_fail_all[unlab_ok] == 0]

    lab = ds.labeled_subset(a.frac, seed=a.seed)
    t_dir = os.path.join(a.out, f"{a.regime}_{a.init}", f"p{a.frac:g}", f"seed{a.seed}", "teachers")

    # 1. Train 3 ResNet-18 teachers (Base = Raw_A, Control = Raw_B, Orthogonal = BS_2ch)
    raw_a = train_r18_supervised(f"{a.regime}_r18_{a.init}_base", "raw_1ch", ds, lab, dies_all, fr_all, bs_ckpt, t_dir, a.seed, a.epochs, a.lr, a.init, device, a.overwrite)
    raw_b = train_r18_supervised(f"{a.regime}_r18_{a.init}_rawB", "raw_1ch_b", ds, lab, dies_all, fr_all, bs_ckpt, t_dir, a.seed, a.epochs, a.lr, a.init, device, a.overwrite)
    bs_2c = train_r18_supervised(f"{a.regime}_r18_{a.init}_bs2ch", "bs_2ch", ds, lab, dies_all, fr_all, bs_ckpt, t_dir, a.seed, a.epochs, a.lr, a.init, device, a.overwrite)

    # 2. 2x2 Factorial KD into identical 1-ch ResNet-18: raw2_kd -> raw2_kd_phys -> dp_kd_phys
    run_r18_kd(a, "raw2_kd", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, bs_ckpt, raw_a, raw_b, bs_2c, device)
    run_r18_kd(a, "raw2_kd_phys", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, bs_ckpt, raw_a, raw_b, bs_2c, device)
    run_r18_kd(a, "dp_kd_phys", ds, lab, dies_all, fr_all, pool_hi, pool_sparse, pool_empty, bs_ckpt, raw_a, raw_b, bs_2c, device)


if __name__ == "__main__":
    main()
