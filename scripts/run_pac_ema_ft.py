"""PAC-EMA: Physics-Anchored Blindspot-Stratified C4-EMA Self-Distillation (Zero Inference Overhead).

Single-stage 60-epoch fine-tuning on top of the exact 1-channel `wmr131k_rzp_diegrid` backbone
(130,961 params, 0.058 ms/wafer — 0 extra params, 0 test-time latency overhead):

  1. Zero-Label Physical Mining (`C4BlindspotNet v2`, 17.4K params, 0.9249 Defect AUROC):
     Scores non-empty unlabeled wafers (FR > 2%, avoiding empty-wafer pitfall) by:
       s_sys(x) = max(rank(s_loc), rank(s_peak), rank(s_rad))
     where:
       - s_loc  = Mean ReLU(Delta_radial) / valid  (localized clusters: Loc, Edge-Loc)
       - s_peak = Top32 ReLU(Delta_radial) on fails (thin curvilinear defects: Scratch)
       - s_rad  = Max_r (p_bg(r) - p_glob)          (concentric defects: Edge-Ring, Center, Donut)
  2. Blindspot-Stratified Unlabeled Sampling (`bsd_stratified` vs `uniform` ablation):
     Draws unlabeled consistency batches as 40% High-Systematicity (top 15% s_sys) +
     30% Borderline (70-85% percentile) + 30% Background (bottom 70%), overcoming the 85-90%
     `none` dominance without using ANY pseudo-labels or classifier bias.
  3. 4-View C4-Averaged EMA Soft Consistency (Zero Hard Thresholding):
     EMA teacher (decay=0.995) averages softmax(logits/T) over 4 exact C4 rotations (0/90/180/270),
     eliminating 45% orientation disagreement, and supervises the 1-view student via T^2 * KL(p_T || p_S).
"""
import argparse
import copy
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
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs
from sp_wnet import optimize_class_scales
from scripts.run_blindspot_decompose import C4BlindspotNet
from scripts.run_blindspot_ood_bench import eval_empty_wafer_far, load_baseline_1ch, make_unseen_product_split
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


@torch.no_grad()
def score_unlabeled_systematicity(
    bs_ckpt: str,
    ds: WM811K,
    pool_idx: np.ndarray,
    cache_file: str,
    device: torch.device,
    bs: int = 512,
) -> dict:
    """Score non-empty unlabeled pool ONCE using frozen C4BlindspotNet v2 (zero labels)."""
    if os.path.exists(cache_file):
        d = np.load(cache_file)
        if len(d["pool_idx"]) == len(pool_idx) and np.array_equal(d["pool_idx"], pool_idx):
            print(f"[Cache Hit] Loaded physical systematicity scores ({len(pool_idx):,} wafers) from {cache_file}", flush=True)
            return {k: d[k] for k in d.files}

    ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
    bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8)).to(device)
    bs_net.load_state_dict(ck["state_dict"], strict=True)
    bs_net.eval()

    n = len(pool_idx)
    s_loc = np.zeros(n, dtype=np.float32)
    s_peak = np.zeros(n, dtype=np.float32)
    s_rad = np.zeros(n, dtype=np.float32)
    use_amp = device.type == "cuda"
    t0 = time.time()

    for i in range(0, n, bs):
        sub = pool_idx[i : i + bs]
        raw = ds.fetch(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            delta, _, valid, fail, p_bg_r = bs_net(raw)
        valid_f = valid.float()
        fail_f = fail.float()
        n_v = valid_f.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        p_glob = fail_f.sum(dim=(2, 3), keepdim=True) / n_v

        d_pos = F.relu(delta.float()) * fail_f
        flat = d_pos.flatten(1)
        s_peak[i : i + bs] = torch.topk(flat, k=32, dim=1).values.mean(dim=1).cpu().numpy()
        s_loc[i : i + bs] = (flat.sum(dim=1) / n_v.squeeze().clamp_min(1.0)).cpu().numpy()
        rad_exc = ((p_bg_r.float() - p_glob) * valid_f).flatten(1).amax(dim=1)
        s_rad[i : i + bs] = rad_exc.cpu().numpy()

    r_loc = rankdata(s_loc) / float(n)
    r_peak = rankdata(s_peak) / float(n)
    r_rad = rankdata(s_rad) / float(n)
    s_sys = np.maximum(np.maximum(r_loc, r_peak), r_rad).astype(np.float32)

    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    np.savez(cache_file, pool_idx=pool_idx, s_loc=s_loc, s_peak=s_peak, s_rad=s_rad, s_sys=s_sys)
    print(f"[Physical Miner] Scored {n:,} unlabeled wafers in {time.time()-t0:.1f}s -> {cache_file}", flush=True)
    return dict(pool_idx=pool_idx, s_loc=s_loc, s_peak=s_peak, s_rad=s_rad, s_sys=s_sys)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float):
    for ep, mp in zip(ema_model.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
    for eb, mb in zip(ema_model.buffers(), model.buffers()):
        if eb.is_floating_point():
            eb.data.mul_(decay).add_(mb.data, alpha=1.0 - decay)
        else:
            eb.data.copy_(mb.data)


@torch.no_grad()
def teacher_c4_probs(ema_model: nn.Module, raw_u: torch.Tensor, temp: float, use_amp: bool, n_views: int = 4) -> torch.Tensor:
    """Compute C4-averaged (or 1-view if n_views==1) soft probability distribution from EMA teacher."""
    ema_model.eval()
    if n_views == 1:
        x_in = wm.to_input(raw_u)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = ema_model(x_in).float()
        return F.softmax(lg / temp, dim=1)

    b = raw_u.shape[0]
    views = [raw_u] + [torch.rot90(raw_u, k, dims=(-2, -1)) for k in (1, 2, 3)]
    x4 = wm.to_input(torch.cat(views, dim=0))  # (4*B, 1, 96, 96)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        lg4 = ema_model(x4).float().view(4, b, NUM_CLASSES)
    return F.softmax(lg4 / temp, dim=-1).mean(dim=0)


class StratifiedUnlabSampler:
    """Samples unlabeled batches from RAM-preloaded packed buffer using Blindspot tiers or uniform."""

    def __init__(self, packed_ram: np.ndarray, s_sys: np.ndarray | None, mode: str, seed: int):
        self.packed_ram = packed_ram
        self.mode = mode
        self.rng = np.random.default_rng(seed + 777)
        n = len(packed_ram)
        if mode == "bsd_stratified" and s_sys is not None:
            q85 = np.quantile(s_sys, 0.85)
            q70 = np.quantile(s_sys, 0.70)
            self.hi = np.nonzero(s_sys >= q85)[0]
            self.mid = np.nonzero((s_sys >= q70) & (s_sys < q85))[0]
            self.lo = np.nonzero(s_sys < q70)[0]
            print(
                f"[Unlab Sampler: bsd_stratified] High(top15%)={len(self.hi):,}, Border(70-85%)={len(self.mid):,}, Bg(bot70%)={len(self.lo):,}",
                flush=True,
            )
        else:
            self.all_idx = np.arange(n)
            print(f"[Unlab Sampler: {mode}] Pool={n:,}", flush=True)

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        if self.mode == "bsd_stratified":
            n_hi = int(round(0.40 * batch_size))
            n_mid = int(round(0.30 * batch_size))
            n_lo = batch_size - n_hi - n_mid
            idx = np.concatenate([
                self.rng.choice(self.hi, size=n_hi, replace=True),
                self.rng.choice(self.mid, size=n_mid, replace=True),
                self.rng.choice(self.lo, size=n_lo, replace=True),
            ])
        else:
            idx = self.rng.choice(self.all_idx, size=batch_size, replace=True)
        p = torch.from_numpy(self.packed_ram[idx]).to(device, non_blocking=True)
        return unpack2bit(p)


def _set_bn_eval_stats(model: nn.Module, freeze: bool):
    """Freeze/unfreeze BatchNorm running_mean/running_var tracking without disabling gradient batch-norm."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if freeze:
                m._saved_momentum = m.momentum
                m.momentum = 0.0
            else:
                if hasattr(m, "_saved_momentum"):
                    m.momentum = m._saved_momentum
                    del m._saved_momentum


def _sampler_target_prior(labels_lab: np.ndarray, power: float) -> torch.Tensor:
    """Analytical marginal class distribution produced by BalancedSampler(power)."""
    cnts = np.bincount(labels_lab, minlength=NUM_CLASSES).astype(np.float64)
    # BalancedSampler weights sample i of class c by 1 / cnt[c]^power -> total weight of class c ~ cnt[c]^(1 - power)
    w_c = np.where(cnts > 0, np.power(np.maximum(cnts, 1.0), 1.0 - power), 0.0)
    pi = w_c / max(w_c.sum(), 1e-12)
    return torch.tensor(pi, dtype=torch.float32)


def run_smoke_test(args):
    print("=== CPU SMOKE TEST (PAC-EMA Zero-Overhead 1-ch) ===")
    device = torch.device("cpu")
    model = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)

    x_l = torch.randint(0, 3, (8, 1, 96, 96)).float()
    y_l = torch.randint(0, NUM_CLASSES, (8,))
    x_u = torch.randint(0, 3, (8, 1, 96, 96)).float()

    p_t = teacher_c4_probs(ema, x_u, temp=args.temp, use_amp=False, n_views=args.c4_views)
    assert p_t.shape == (8, NUM_CLASSES) and torch.allclose(p_t.sum(dim=1), torch.ones(8), atol=1e-5)

    model.train()
    lg_l = model(wm.to_input(A.hflip(A.rotate(x_l))))
    lg_u = model(wm.to_input(A.hflip(A.rotate(x_u))))
    l_sup = F.cross_entropy(lg_l, y_l)
    log_ps = F.log_softmax(lg_u / args.temp, dim=1)
    l_cons = (args.temp ** 2) * F.kl_div(log_ps, p_t, reduction="batchmean")
    loss = l_sup + args.lam_cons * l_cons
    assert torch.isfinite(loss)
    opt.zero_grad()
    loss.backward()
    gn = max(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
    assert gn > 0.0
    opt.step()
    update_ema(ema, model, decay=0.99)
    print(f"  Forward/backward/EMA OK: sup={l_sup.item():.4f}, cons={l_cons.item():.4f}, max_grad={gn:.4f}, params={sum(p.numel() for p in model.parameters()):,}")
    print("=== SMOKE TEST PASSED ===")


def train_and_eval(a):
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
        print(f"[Unseen-Product Regime] Train={len(tr_idx):,} Val={len(va_idx):,} Test={len(te_idx):,} | allowed non-empty unlab={len(unlab_cand):,}", flush=True)
    else:
        unlab_cand = ds.unlabeled[fr_all[ds.unlabeled] > 0.02]

    # Sample fixed 40,000 non-empty unlabeled wafers (deterministic per regime, ~92 MB RAM)
    rng_pool = np.random.default_rng(0)
    pool_idx = np.sort(rng_pool.choice(unlab_cand, size=min(a.unlab_pool, len(unlab_cand)), replace=False))

    tag = a.tag or f"{a.regime}_{a.unlab_mode}_c{a.c4_views}_l{a.lam_cons:g}_T{a.temp:g}" + (f"_da{a.da_alpha:g}" if a.da_alpha > 0 else "")
    out_dir = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(mjson_path) and not a.overwrite:
        print(f"[skip] {tag} already exists ({mjson_path})", flush=True)
        return

    s_sys = None
    if a.unlab_mode == "bsd_stratified":
        score_cache = os.path.join(a.out, a.regime, f"sys_scores_n{len(pool_idx)}.npz")
        scores = score_unlabeled_systematicity(a.blindspot_ckpt, ds, pool_idx, score_cache, device)
        s_sys = scores["s_sys"]

    packed_unlab_ram = np.array(ds.packed[pool_idx], copy=True)
    unlab_sampler = StratifiedUnlabSampler(packed_unlab_ram, s_sys, a.unlab_mode, seed=a.seed)

    lab_idx = ds.labeled_subset(a.frac, seed=a.seed)
    enc_ckpt = os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", f"p{a.frac:g}", f"seed{a.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    assert os.path.exists(enc_ckpt), f"Missing encoder ckpt: {enc_ckpt}"

    set_seed(a.seed)
    model = load_baseline_1ch(enc_ckpt, torch.device("cpu")).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    ema_model.eval()

    params_total = sum(p.numel() for p in model.parameters())
    steps = math.ceil(len(lab_idx) / a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = T._make_scheduler(opt, a.epochs * steps, a.warmup_epochs * steps)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    sampler = BalancedSampler(ds.labels[lab_idx], a.seed, power=a.sample_pow)
    criterion = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    use_amp = device.type == "cuda"
    pi_lab = _sampler_target_prior(ds.labels[lab_idx], a.sample_pow).to(device)
    q_ema = pi_lab.clone()

    best_path = os.path.join(out_dir, f"{tag}_best.pt")
    best_val_f1 = -1.0
    best_src = "ema"
    global_step = 0
    t0 = time.time()

    print(
        f"\n=== [{tag}] params={params_total:,} ep={a.epochs} lam_cons={a.lam_cons} T={a.temp} "
        f"c4={a.c4_views} ema={a.ema_decay} da={a.da_alpha} start_ep={a.cons_start_ep} mode={a.unlab_mode} ===",
        flush=True,
    )

    for ep in range(1, a.epochs + 1):
        model.train()
        tot_sup = tot_cons = 0.0
        # Delayed linear ramp-up + optional cosine decay so unlabeled prior never overwhelms decaying sup loss
        if ep <= a.cons_start_ep:
            ramp = 0.0
        elif ep <= a.cons_start_ep + a.cons_warmup_ep:
            ramp = (ep - a.cons_start_ep) / max(1.0, float(a.cons_warmup_ep))
        elif a.cons_cosine_decay:
            rem = max(1.0, float(a.epochs - (a.cons_start_ep + a.cons_warmup_ep)))
            prog = min(1.0, (ep - (a.cons_start_ep + a.cons_warmup_ep)) / rem)
            ramp = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            ramp = 1.0
        w_cons = a.lam_cons * ramp

        for _ in range(steps):
            global_step += 1
            idx_l = lab_idx[sampler(a.batch_size)]
            y_l = torch.from_numpy(ds.labels[idx_l]).to(device).long()
            with torch.no_grad():
                x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(idx_l, device))))

            if w_cons > 0.0:
                raw_u = unlab_sampler.sample(a.unlab_batch_size, device)
                p_t = teacher_c4_probs(ema_model, raw_u, temp=a.temp, use_amp=use_amp, n_views=a.c4_views)
                if a.da_alpha > 0.0:
                    with torch.no_grad():
                        q_ema.mul_(0.98).add_(p_t.mean(dim=0), alpha=0.02)
                        ratio = (pi_lab / q_ema.clamp_min(1e-4)).clamp(0.25, 4.0).pow(a.da_alpha)
                        p_t = p_t * ratio.unsqueeze(0)
                        p_t = p_t / p_t.sum(dim=1, keepdim=True).clamp_min(1e-8)
                with torch.no_grad():
                    x_u = wm.to_input(A.hflip(A.rotate(raw_u)))
            else:
                p_t = x_u = None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if w_cons > 0.0 and a.joint_bn:
                    # Single unified BN forward across 50/50 labeled + Blindspot-stratified unlabeled batch
                    lg_all = model(torch.cat([x_l, x_u], dim=0))
                    lg_l, lg_u = lg_all[: len(x_l)], lg_all[len(x_l) :]
                    l_sup = criterion(lg_l, y_l)
                    log_ps = F.log_softmax(lg_u.float() / a.temp, dim=1)
                    l_cons = (a.temp ** 2) * F.kl_div(log_ps, p_t, reduction="batchmean")
                    loss = l_sup + w_cons * l_cons
                else:
                    lg_l = model(x_l)
                    l_sup = criterion(lg_l, y_l)
                    if w_cons > 0.0:
                        if a.clean_bn:
                            _set_bn_eval_stats(model, True)
                        lg_u = model(x_u)
                        if a.clean_bn:
                            _set_bn_eval_stats(model, False)
                        log_ps = F.log_softmax(lg_u.float() / a.temp, dim=1)
                        l_cons = (a.temp ** 2) * F.kl_div(log_ps, p_t, reduction="batchmean")
                        loss = l_sup + w_cons * l_cons
                    else:
                        l_cons = torch.zeros((), device=device)
                        loss = l_sup

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()

            # EMA update with warmup schedule
            d_eff = min(a.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            update_ema(ema_model, model, d_eff)

            tot_sup += float(l_sup.item())
            tot_cons += float(l_cons.item())

        # Evaluate EMA model (primary) & student model on Val; save best EMA checkpoint
        ema_probs = predict_probs(ema_model, ds, ds.val, device)
        ema_m = compute_metrics(ds.labels[ds.val], ema_probs)
        if ema_m["macro_f1"] > best_val_f1:
            best_val_f1 = ema_m["macro_f1"]
            best_src = "ema"
            torch.save(ema_model.state_dict(), best_path)

        if ep % 10 == 0 or ep == a.epochs:
            cm = ema_m["confusion"]
            stu_probs = predict_probs(model, ds, ds.val, device)
            stu_f1 = compute_metrics(ds.labels[ds.val], stu_probs)["macro_f1"]
            print(
                f"  ep={ep:02d}/{a.epochs} sup={tot_sup/steps:.4f} cons={tot_cons/steps:.4f} "
                f"ema_val={ema_m['macro_f1']:.4f} (stu={stu_f1:.4f}) S_F1={ema_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    # Final evaluation on best EMA 1-channel checkpoint (exact 0.058 ms/wafer!)
    eval_model = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)
    eval_model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    eval_model.eval()

    val_probs = predict_probs(eval_model, ds, ds.val, device)
    test_probs = predict_probs(eval_model, ds, ds.test, device)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    val_strat = T._stratify(ds.labels[ds.val], val_probs, dies_all[ds.val])
    val_tuned_strat = T._stratify(ds.labels[ds.val], val_probs, dies_all[ds.val], scales=scales)
    test_strat = T._stratify(ds.labels[ds.test], test_probs, dies_all[ds.test])
    test_tuned_strat = T._stratify(ds.labels[ds.test], test_probs, dies_all[ds.test], scales=scales)
    lat_ms = benchmark_latency_ms(eval_model, device)

    # Empty + Near-Empty OOD FAR
    far_empty = eval_empty_wafer_far(eval_model, ds, fr_all, device)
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
                    pred = eval_model(x).argmax(dim=1)
                n_al += int((pred != NONE_IDX).sum().item())
        near_empty[bname] = round(100.0 * n_al / max(1, len(samp)), 3)

    va, vt, ta, tt = val_strat["all"], val_tuned_strat["all"], test_strat["all"], test_tuned_strat["all"]
    row = dict(
        model=tag,
        params=params_total,
        active_factors="-",
        train_sec=round(time.time() - t0, 1),
        ms_per_wafer=round(lat_ms, 5),
        val_macro_f1=round(va["macro_f1"], 4),
        val_tuned_macro_f1=round(vt["macro_f1"], 4),
        test_argmax_macro_f1=round(ta["macro_f1"], 4),
        test_tuned_macro_f1=round(tt["macro_f1"], 4),
        val_s_f1=va["per_class_f1"]["Scratch"],
        test_s_f1=ta["per_class_f1"]["Scratch"],
        test_tuned_s_f1=tt["per_class_f1"]["Scratch"],
        val_s_to_n=va["confusion"][SCRATCH_IDX][NONE_IDX],
        val_n_to_s=va["confusion"][NONE_IDX][SCRATCH_IDX],
        test_s_to_n=ta["confusion"][SCRATCH_IDX][NONE_IDX],
        test_n_to_s=ta["confusion"][NONE_IDX][SCRATCH_IDX],
        test_small_f1=round(test_strat.get("small_lt1200", {}).get("macro_f1", 0.0), 4),
        test_large_f1=round(test_strat.get("large_ge1200", {}).get("macro_f1", 0.0), 4),
    )
    for c in CLASSES:
        row[f"F1_{c}"] = ta["per_class_f1"][c]
        row[f"TunedF1_{c}"] = tt["per_class_f1"][c]

    payload = dict(
        tag=tag,
        spec=vars(a),
        params=params_total,
        best_src=best_src,
        val=val_strat,
        val_tuned=val_tuned_strat,
        test_argmax=test_strat,
        test_tuned=test_tuned_strat,
        scales=scales.tolist(),
        empty_wafer_ood=far_empty,
        near_empty_ood_far_pct=near_empty,
        summary_row=row,
    )
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # Also compute 7-class Macro F1 (excluding Donut & Near-full) directly for immediate Reviewer #2 audit
    v7 = np.mean([va["per_class_f1"][c] for c in CLASSES if c not in ("Donut", "Near-full")])
    t7 = np.mean([ta["per_class_f1"][c] for c in CLASSES if c not in ("Donut", "Near-full")])
    print(
        f"-> [{tag}] Val={row['val_macro_f1']:.4f} (7cls={v7:.4f}, Tuned={row['val_tuned_macro_f1']:.4f}, S={row['val_s_f1']:.4f}) | "
        f"Test={row['test_argmax_macro_f1']:.4f} (7cls={t7:.4f}, Tuned={row['test_tuned_macro_f1']:.4f}, S={row['test_s_f1']:.4f}/{row['test_tuned_s_f1']:.4f}, "
        f"S->n={row['test_s_to_n']}, n->S={row['test_n_to_s']}) | <1200={row['test_small_f1']:.4f} >=1200={row['test_large_f1']:.4f} | "
        f"OOD_FAR: 0%={far_empty['far_pct']:.2f}%, 0-0.5%={near_empty['fr_0_0.5pct']:.2f}%, 0.5-2%={near_empty['fr_0.5_2pct']:.2f}% ({row['train_sec']}s)",
        flush=True,
    )
    T.refresh_reports(out_dir)


def main():
    p = argparse.ArgumentParser(description="PAC-EMA: Blindspot-Stratified C4-EMA Self-Distillation")
    p.add_argument("--regime", choices=["random", "unseen_product"], default="random")
    p.add_argument("--unlab_mode", choices=["bsd_stratified", "uniform", "ema_only"], default="bsd_stratified")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--unlab_batch_size", type=int, default=256)
    p.add_argument("--unlab_pool", type=int, default=40000)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=3e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--sample_pow", type=float, default=0.35)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--lam_cons", type=float, default=1.5)
    p.add_argument("--cons_start_ep", type=int, default=2)
    p.add_argument("--cons_warmup_ep", type=int, default=10)
    p.add_argument("--da_alpha", type=float, default=0.0)
    p.add_argument("--clean_bn", action="store_true")
    p.add_argument("--joint_bn", action="store_true")
    p.add_argument("--cons_cosine_decay", action="store_true")
    p.add_argument("--temp", type=float, default=1.5)
    p.add_argument("--c4_views", type=int, default=4, choices=[1, 4])
    p.add_argument("--ema_decay", type=float, default=0.992)
    p.add_argument("--tag", default=None)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\pac_ema")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    a = p.parse_args()

    if a.unlab_mode == "ema_only":
        a.lam_cons = 0.0
    if a.smoke_test:
        run_smoke_test(a)
        return
    train_and_eval(a)


if __name__ == "__main__":
    main()
