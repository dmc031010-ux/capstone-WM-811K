"""BSD-SSL: Blindspot-Guided Physical Systematic-vs-Random Decomposition SSL (Zero Inference Overhead).

Single-variable SSL extension on top of `diegrid_none` (`wmr131k_rzp`, 1-channel, 130,961 params, 0.058 ms/wafer):
  1. Uses a frozen 17.4K C4-equivariant Radial-Baseline Blindspot Teacher (`C4BlindspotNet v2`, radial_bins=8)
     to decompose each real unlabeled wafer into 3 complementary physical channels at 24x24 (precomputed once in ~40s):
       - ch0: max_pool4(tanh(ReLU(Delta_radial)/2))   -> peak localized/curvilinear structure (Scratch, Loc, Edge-Loc)
       - ch1: avg_pool4(tanh(ReLU(Delta_radial)/2))   -> area density of localized structure (blob vs thin line)
       - ch2: avg_pool4((p_bg(r) - p_glob) * valid)   -> concentric radial excess (preserves Edge-Ring, Center, Donut)
  2. During 50-epoch `diegrid_none` SSL, attaches an SSL-only 12x12 spatial auxiliary head (`bsd_head`) on `f12`
     to reconstruct the identically-rotated 3-channel physical decomposition target strictly inside `v12 == 1`
     on the real unlabeled views (`neg` and `v_neg`).
  3. Discards `C4BlindspotNet` and `bsd_head` completely after SSL: fine-tuning and inference use the EXACT
     1-channel `wmr131k_rzp` architecture (0 extra params, 0.058 ms/wafer, 0 s1 BN mismatch).
  4. Supports `--strict_unseen` mode where held-out unseen products are excluded from BOTH Blindspot teacher
     training AND SSL pretraining AND labeled fine-tuning (0% product leakage end-to-end).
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from scripts import run_hybrid_ssl as H
from scripts.run_blindspot_decompose import C4BlindspotNet, blindspot_bce_loss
from scripts.run_blindspot_ood_bench import eval_empty_wafer_far, load_baseline_1ch, make_unseen_product_split
from wafer import augment as A
from wafer import die_grid as DG
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import set_seed
from wafer.selfsup import V3, select_subset

NONE_IDX = CLASSES.index("none")
SCRATCH_IDX = CLASSES.index("Scratch")


class BSDHead(nn.Module):
    """SSL-only 12x12 spatial decoder from f12 (c12=56) -> 3 physical decomposition channels."""

    def __init__(self, c12: int = 56):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c12, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 3, kernel_size=1),
        )

    def forward(self, f12: torch.Tensor) -> torch.Tensor:
        return self.net(f12)


@torch.no_grad()
def precompute_bsd_targets_24(
    bs_net: C4BlindspotNet,
    ds: WM811K,
    sub_idx: np.ndarray,
    device: torch.device,
    bs: int = 512,
) -> np.ndarray:
    """Precompute 3-channel 24x24 int8 physical decomposition targets for `sub_idx` (~173 MB for 100K wafers)."""
    bs_net.eval().to(device)
    n = len(sub_idx)
    out = np.empty((n, 3, 24, 24), dtype=np.int8)
    use_amp = device.type == "cuda"
    t0 = time.time()
    for i in range(0, n, bs):
        idx = sub_idx[i : i + bs]
        raw = ds.fetch(idx, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            delta, _, valid, fail, p_bg_r = bs_net(raw)
        valid_f = valid.float()
        fail_f = fail.float()
        n_v = valid_f.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        p_glob = fail_f.sum(dim=(2, 3), keepdim=True) / n_v
        non_empty = (fail_f.sum(dim=(2, 3), keepdim=True) > 0.5).float()

        s_loc = torch.tanh(F.relu(delta.float()) * 0.5) * valid_f * non_empty  # [0, 1]
        s_rad = (p_bg_r.float() - p_glob).clamp(-1.0, 1.0) * valid_f * non_empty  # [-1, 1]

        t0_24 = F.max_pool2d(s_loc, kernel_size=4, stride=4)  # peak curvilinear/localized
        t1_24 = F.avg_pool2d(s_loc, kernel_size=4, stride=4)  # mean localized density
        t2_24 = F.avg_pool2d(s_rad, kernel_size=4, stride=4)  # concentric radial excess
        tgt = torch.cat([t0_24, t1_24, t2_24], dim=1)  # (B, 3, 24, 24)
        out[i : i + bs] = torch.round(tgt.clamp(-1.0, 1.0) * 127.0).to(torch.int8).cpu().numpy()
    print(f"[BSD Targets] Precomputed {n:,} x (3,24,24) int8 ({out.nbytes/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def make_diegrid_bsd_batch(
    x: torch.Tensor,
    hw: torch.Tensor,
    tgt24: torch.Tensor,
    bg_noise_max: float = 0.04,
):
    """Exact `diegrid_none` batch + identically-rotated 12x12 BSD decomposition targets for `neg` and `v_neg`."""
    (neg, pos, v_neg, v_pos), y, flip, valid = DG.make_pairs(
        x, hw, hn="none", grid="die", hn_prob=0.80, bg_noise_max=bg_noise_max
    )
    # Upsample 24x24 target -> 96x96 (nearest) so exact same affine rotate+hflip aligns pixels 1:1
    t96 = F.interpolate(tgt24, size=(96, 96), mode="nearest")

    # Rotate (neg, pos, flip, t96) together with identical angle & flip
    cat_a = torch.cat([neg, pos, flip, t96], dim=1)  # (B, 6, 96, 96)
    rot_a = A.hflip(A.rotate(cat_a))
    neg_r, pos_r, flip_r = rot_a[:, 0:1], rot_a[:, 1:2], rot_a[:, 2:3]
    t96_neg = rot_a[:, 3:6]

    # Rotate (v_neg, t96) together with identical independent angle & flip
    cat_vn = torch.cat([v_neg, t96], dim=1)  # (B, 4, 96, 96)
    rot_vn = A.hflip(A.rotate(cat_vn))
    v_neg_r = rot_vn[:, 0:1]
    t96_vneg = rot_vn[:, 1:4]

    # Rotate v_pos independently as in make_diegrid_batch
    v_pos_r = A.hflip(A.rotate(v_pos))

    # Downsample aligned targets to 12x12: ch0 uses max_pool (preserves thin Scratches!), ch1..2 use avg_pool
    def _to_12(t_96):
        c0 = F.max_pool2d(t_96[:, 0:1], kernel_size=8, stride=8)
        c12 = F.avg_pool2d(t_96[:, 1:3], kernel_size=8, stride=8)
        return torch.cat([c0, c12], dim=1)

    bsd_t12_neg = _to_12(t96_neg)
    bsd_t12_vneg = _to_12(t96_vneg)

    m12 = (F.max_pool2d(flip_r, 8) > 0.5).float()[:, 0]
    v_all = wm.to_input(torch.cat([neg_r, pos_r, v_neg_r, v_pos_r], dim=0))
    return v_all, y, m12, valid, bsd_t12_neg, bsd_t12_vneg


def compute_bsd_ssl_loss(
    enc: nn.Module,
    heads: H.HybridSSLHeads,
    bsd_head: BSDHead | None,
    v_all: torch.Tensor,
    y_syn: torch.Tensor,
    m12_res: torch.Tensor,
    valid_twin: torch.Tensor,
    bsd_t12_neg: torch.Tensor | None,
    bsd_t12_vneg: torch.Tensor | None,
    b_pair: int,
    temp: float,
    lam_bsd: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
):
    """Exact `diegrid_none` VICReg+TwinMargin loss + optional `lam_bsd * L_bsd` on `f12` of `neg` and `v_neg`."""
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        feat_all, f12_all, v12_all = H._forward_backbone_with_spatial("wmr131k_rzp", enc, v_all)
        u_all = heads.proj(feat_all).float()
        if bsd_head is not None and lam_bsd > 0.0:
            pred_neg = bsd_head(f12_all[:b_pair]).float()
            pred_vneg = bsd_head(f12_all[2 * b_pair : 3 * b_pair]).float()
        else:
            pred_neg = pred_vneg = None

    # Exact `diegrid_none` VICReg + TwinMargin
    u_hn, u_plus, u_cb, u_pb = u_all.chunk(4, dim=0)
    u_a = torch.cat([u_hn, u_plus], dim=0)
    u_b = torch.cat([u_cb, u_pb], dim=0)
    l_inv = F.mse_loss(u_a, u_b)
    std_a = torch.sqrt(u_a.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
    std_b = torch.sqrt(u_b.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
    l_var = 0.5 * (F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean())
    n_emb, d_emb = u_a.shape
    ua_c = u_a - u_a.mean(dim=0, keepdim=True)
    ub_c = u_b - u_b.mean(dim=0, keepdim=True)
    cov_a = (ua_c.T @ ua_c) / max(n_emb - 1, 1)
    cov_b = (ub_c.T @ ub_c) / max(n_emb - 1, 1)
    l_cov = 0.5 * ((cov_a.pow(2).sum() - cov_a.diagonal().pow(2).sum()) + (cov_b.pow(2).sum() - cov_b.diagonal().pow(2).sum())) / d_emb

    z_hn = F.normalize(u_hn, dim=1, eps=1e-6)
    z_plus = F.normalize(u_plus, dim=1, eps=1e-6)
    z_cb = F.normalize(u_cb, dim=1, eps=1e-6)
    z_pb = F.normalize(u_pb, dim=1, eps=1e-6)
    pos_1 = (z_hn * z_cb).sum(dim=1)
    pos_2 = (z_plus * z_pb).sum(dim=1)
    neg_base = (z_hn * z_plus).sum(dim=1)
    twin_vec = F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp)
    l_twin = twin_vec[valid_twin].mean() if valid_twin.any() else twin_vec.mean() * 0.0
    loss_con = (l_inv + l_var + 0.04 * l_cov) + l_twin

    # BSD-SSL masked SmoothL1 decomposition loss strictly inside valid wafer v12 > 0.5
    if pred_neg is not None and bsd_t12_neg is not None and lam_bsd > 0.0:
        vm_neg = (v12_all[:b_pair] > 0.5).float()
        vm_vneg = (v12_all[2 * b_pair : 3 * b_pair] > 0.5).float()
        e_neg = F.smooth_l1_loss(pred_neg, bsd_t12_neg, beta=0.1, reduction="none")
        e_vneg = F.smooth_l1_loss(pred_vneg, bsd_t12_vneg, beta=0.1, reduction="none")
        l_bsd_n = (e_neg * vm_neg).sum() / (vm_neg.sum() * 3.0).clamp_min(1.0)
        l_bsd_v = (e_vneg * vm_vneg).sum() / (vm_vneg.sum() * 3.0).clamp_min(1.0)
        loss_bsd = 0.5 * (l_bsd_n + l_bsd_v)
    else:
        loss_bsd = torch.zeros((), device=v_all.device)

    loss = loss_con + lam_bsd * loss_bsd
    return loss, float(loss_con.item()), float(loss_bsd.item()), float(l_twin.item())


def pretrain_bsd_ssl(
    ds: WM811K,
    hw_all: np.ndarray,
    sub: np.ndarray,
    bsd_targets_i8: np.ndarray | None,
    seed: int,
    ssl_epochs: int,
    lam_bsd: float,
    out_ckpt: str,
    device: torch.device,
    batch_size: int = 128,
    ssl_lr: float = 1e-3,
    ssl_wd: float = 1e-4,
    bg_noise_max: float = 0.04,
):
    if os.path.exists(out_ckpt):
        print(f"[skip SSL] {out_ckpt} already exists", flush=True)
        return

    set_seed(seed)
    enc, feat_dim, c12 = H._build_encoder("wmr131k_rzp", None)
    enc = enc.to(device)
    heads = H.HybridSSLHeads(feat_dim, c12, use_loc=False, use_cls=False).to(device)
    bsd_head = BSDHead(c12).to(device) if (lam_bsd > 0.0 and bsd_targets_i8 is not None) else None

    params = list(enc.parameters()) + list(heads.parameters())
    if bsd_head is not None:
        params += list(bsd_head.parameters())

    opt = torch.optim.AdamW(params, lr=ssl_lr, weight_decay=ssl_wd)
    steps = max(1, len(sub) // (2 * batch_size))  # 390 steps at 100K, B=128 (exact parity with diegrid_none)
    total_steps = max(1, steps * ssl_epochs)
    sched = H._make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = H._select_amp_dtype(device) if use_amp else torch.float32
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    hw_sub = torch.from_numpy(hw_all[sub].copy())
    # Preload compact packed SSL subset into RAM (~230 MB for 100K wafers) -> eliminates random HDD seeks!
    packed_sub = np.array(ds.packed[sub], copy=True)
    print(
        f"\n=== [BSD-SSL Pretrain] N={len(sub):,} ({packed_sub.nbytes/1e6:.1f} MB RAM) "
        f"ep={ssl_epochs} steps/ep={steps} lam_bsd={lam_bsd} seed={seed} ===",
        flush=True,
    )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sub))
    cursor = 0
    t0 = time.time()

    for ep in range(1, ssl_epochs + 1):
        enc.train()
        heads.train()
        if bsd_head is not None:
            bsd_head.train()
        s_con = s_bsd = s_tw = 0.0

        for _ in range(steps):
            if cursor + batch_size > len(perm):
                perm = rng.permutation(len(sub))
                cursor = 0
            loc_idx = perm[cursor : cursor + batch_size]
            cursor += batch_size

            p_t = torch.from_numpy(packed_sub[loc_idx]).to(device, non_blocking=True)
            x = unpack2bit(p_t)
            hw = hw_sub[loc_idx].to(device, non_blocking=True)

            if bsd_head is not None:
                tgt24 = torch.from_numpy(bsd_targets_i8[loc_idx]).to(device, non_blocking=True).float() * (1.0 / 127.0)
                v_all, y_syn, m12, valid_tw, t12_n, t12_vn = make_diegrid_bsd_batch(
                    x, hw, tgt24, bg_noise_max=bg_noise_max
                )
            else:
                v_all, y_syn, m12, valid_tw = DG.make_diegrid_batch(
                    x, hw, hn="none", grid="die", hn_prob=0.80, bg_noise_max=bg_noise_max
                )
                t12_n = t12_vn = None

            opt.zero_grad(set_to_none=True)
            loss, l_con, l_bsd, l_tw = compute_bsd_ssl_loss(
                enc, heads, bsd_head, v_all, y_syn, m12, valid_tw, t12_n, t12_vn,
                batch_size, 0.2, lam_bsd, use_amp, amp_dtype,
            )
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            s_con += l_con
            s_bsd += l_bsd
            s_tw += l_tw

        if ep == 1 or ep % 10 == 0 or ep == ssl_epochs:
            print(
                f"  ep={ep:02d}/{ssl_epochs} con={s_con/steps:.4f} twin={s_tw/steps:.4f} "
                f"bsd={s_bsd/steps:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    torch.save(enc.state_dict(), out_ckpt)
    print(f"[Saved 1-ch Encoder] {out_ckpt} ({time.time()-t0:.1f}s)", flush=True)


def train_strict_blindspot_teacher(
    ds: WM811K,
    train_unlab_idx: np.ndarray,
    fr_all: np.ndarray,
    out_path: str,
    device: torch.device,
    seed: int = 0,
    max_wafers: int = 25000,
    epochs: int = 6,
):
    """Train C4BlindspotNet v2 strictly on Train-product unlabeled wafers (0% product overlap with Val/Test)."""
    if os.path.exists(out_path):
        print(f"[skip Blindspot Teacher] {out_path} already exists", flush=True)
        return out_path

    pool = train_unlab_idx[fr_all[train_unlab_idx] > 0.005]
    if len(pool) > max_wafers:
        pool = np.sort(np.random.default_rng(seed).choice(pool, size=max_wafers, replace=False))
    packed_ram = np.array(ds.packed[pool], copy=True)
    print(f"[Strict Blindspot Teacher] Train-products only: {len(pool):,} wafers ({packed_ram.nbytes/1e6:.1f} MB), ep={epochs}", flush=True)

    set_seed(seed)
    model = C4BlindspotNet(width=24, shift=4, radial_bins=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 128
    steps = len(pool) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps))
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    use_amp = device.type == "cuda"
    rng = np.random.default_rng(seed)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(pool))
        tl = tb = 0.0
        for st in range(steps):
            sp = perm[st * bs : (st + 1) * bs]
            x = unpack2bit(torch.from_numpy(packed_ram[sp]).to(device, non_blocking=True))
            flip = torch.rand(len(sp), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                delta, lbg, val, fail, _ = model(x)
                loss, base = blindspot_bce_loss(delta, lbg, val, fail)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += float(loss.item())
            tb += float(base.item())
        print(f"  ep={ep}/{epochs} bce={tl/steps:.5f} gain={tb/steps - tl/steps:+.5f} ({time.time()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": 24, "shift": 4, "radial_bins": 8}, out_path)
    print(f"[Saved Strict Blindspot Teacher] {out_path}", flush=True)
    return out_path


def run_smoke_test(args):
    print("=== CPU SMOKE TEST (BSD-SSL Zero-Overhead 1-ch) ===")
    device = torch.device("cpu")
    bs_net = C4BlindspotNet(width=24, shift=4, radial_bins=8).eval()
    x = torch.randint(0, 3, (8, 1, 96, 96)).float()
    x[:, :, 20:76, 20:76] = torch.randint(1, 3, (8, 1, 56, 56)).float()
    hw = torch.tensor([[32, 32]] * 8)

    with torch.no_grad():
        delta, _, valid, fail, p_bg_r = bs_net(x)
        p_glob = fail.sum(dim=(2, 3), keepdim=True) / valid.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        s_loc = torch.tanh(F.relu(delta) * 0.5) * valid
        s_rad = (p_bg_r - p_glob).clamp(-1.0, 1.0) * valid
        tgt24 = torch.cat([F.max_pool2d(s_loc, 4, 4), F.avg_pool2d(s_loc, 4, 4), F.avg_pool2d(s_rad, 4, 4)], dim=1)

    v_all, y_syn, m12, valid_tw, t12_n, t12_vn = make_diegrid_bsd_batch(x, hw, tgt24, bg_noise_max=0.04)
    assert v_all.shape == (32, 1, 96, 96)
    assert t12_n.shape == (8, 3, 12, 12) and t12_vn.shape == (8, 3, 12, 12)

    enc, feat_dim, c12 = H._build_encoder("wmr131k_rzp", None)
    heads = H.HybridSSLHeads(feat_dim, c12, use_loc=False, use_cls=False)
    bsd_head = BSDHead(c12)
    loss, l_con, l_bsd, l_tw = compute_bsd_ssl_loss(
        enc, heads, bsd_head, v_all, y_syn, m12, valid_tw, t12_n, t12_vn,
        8, 0.2, args.lam_bsd, False, torch.float32,
    )
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    gn_enc = max(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
    gn_bsd = max(p.grad.norm().item() for p in bsd_head.parameters() if p.grad is not None)
    assert gn_enc > 0 and gn_bsd > 0

    # Verify saved encoder loads cleanly into standard 1-ch wmr131k_rzp with ONLY fc missing!
    m_ft = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
    missing, unexpected = m_ft.load_state_dict(enc.state_dict(), strict=False)
    assert set(missing) == {"fc.weight", "fc.bias"} and len(unexpected) == 0, f"m={missing}, u={unexpected}"
    params_ft = sum(p.numel() for p in m_ft.parameters())
    print(f"  Batch/loss OK: con={l_con:.4f}, bsd={l_bsd:.4f}, twin={l_tw:.4f} | enc_grad={gn_enc:.4f}, bsd_grad={gn_bsd:.4f}")
    print(f"  FT 1-ch model load OK: params={params_ft:,}, missing={missing}, unexpected={unexpected}")
    print("=== SMOKE TEST PASSED ===")


def main():
    p = argparse.ArgumentParser(description="BSD-SSL: Zero-Overhead Blindspot Physical Decomposition SSL + FT")
    p.add_argument("--regime", choices=["random", "strict_unseen"], default="random")
    p.add_argument("--lam_bsd", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=60)
    p.add_argument("--tag", default=None)
    p.add_argument("--blindspot_ckpt", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose\blindspot_w24_s4_r8_e6.pt")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\bsd_ssl")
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
    hw_all = shapes_dies[:, :2]
    dies_all = shapes_dies[:, 2]
    fr_all = np.load(a.fail_ratio)
    ds = WM811K(a.cache, size=96, split_seed=0)

    tag = a.tag or (f"{a.regime}_bsd_lam{a.lam_bsd:g}" if a.lam_bsd > 0 else f"{a.regime}_diegrid_ctrl")
    out_root = os.path.join(a.out, a.regime, f"p{a.frac:g}", f"seed{a.seed}")
    os.makedirs(out_root, exist_ok=True)
    enc_ckpt = os.path.join(out_root, f"{tag}_enc_e{a.ssl_epochs}.pt")

    if a.regime == "strict_unseen":
        # Strictly exclude Val & Test products from BOTH Blindspot teacher AND SSL AND labeled FT!
        tr_idx, va_idx, te_idx = make_unseen_product_split(ds.labels, shapes_dies, seed=0)
        ds.train, ds.val, ds.test = tr_idx, va_idx, te_idx
        prod_all = shapes_dies[:, 0].astype(np.int64) * 10**9 + shapes_dies[:, 1].astype(np.int64) * 10**6 + shapes_dies[:, 2].astype(np.int64)
        heldout_prods = set(prod_all[va_idx].tolist()) | set(prod_all[te_idx].tolist())
        # Keep ONLY unlabeled wafers whose product is NOT in heldout_prods
        unlab_ok = ds.unlabeled[~np.isin(prod_all[ds.unlabeled], list(heldout_prods))]
        rng_u = np.random.default_rng(a.seed)
        sub = np.sort(rng_u.choice(unlab_ok, size=min(100_000, len(unlab_ok)), replace=False))
        print(f"[Strict Unseen-Product] 0% product overlap in Blindspot+SSL+FT | allowed_unlab={len(unlab_ok):,}, ssl_sub={len(sub):,}", flush=True)

        bs_ckpt = os.path.join(a.out, "strict_unseen", "strict_blindspot_w24_s4_r8_e6.pt")
        if a.lam_bsd > 0.0:
            train_strict_blindspot_teacher(ds, unlab_ok, fr_all, bs_ckpt, device, seed=0)
    else:
        # Exact same 100K SSL subset as diegrid_none
        d_sub = os.path.join(a.cache, "ver3") if a.seed == 0 else os.path.join(a.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{a.seed}")
        sub_path = os.path.join(d_sub, "ssl_subset_random.npy")
        sub = np.load(sub_path) if os.path.exists(sub_path) else select_subset(ds, V3["r0"], V3["n_sub"], a.seed)[0]
        bs_ckpt = a.blindspot_ckpt

    # Precompute 3-ch 24x24 targets once if SSL encoder doesn't exist yet and lam_bsd > 0
    bsd_targets_i8 = None
    if a.lam_bsd > 0.0 and not os.path.exists(enc_ckpt):
        assert os.path.exists(bs_ckpt), f"Missing Blindspot teacher ckpt: {bs_ckpt}"
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        bs_net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 8))
        bs_net.load_state_dict(ck["state_dict"], strict=True)
        bsd_targets_i8 = precompute_bsd_targets_24(bs_net, ds, sub, device)
        del bs_net
        torch.cuda.empty_cache()

    # Step 1: 50-epoch 1-channel SSL
    pretrain_bsd_ssl(
        ds, hw_all, sub, bsd_targets_i8, seed=a.seed, ssl_epochs=a.ssl_epochs,
        lam_bsd=a.lam_bsd, out_ckpt=enc_ckpt, device=device,
    )
    del bsd_targets_i8

    # Step 2: Standard 60-epoch 1-channel Tournament FT (100% identical recipe to diegrid_none!)
    lab = ds.labeled_subset(a.frac, seed=a.seed)
    T.build_model_from_spec = lambda spec, args: load_baseline_1ch(enc_ckpt, torch.device("cpu"))
    spec = dict(
        arch="wmr131k_rzp",
        wd=3e-4,
        warmup_epochs=5,
        label_smoothing=0.0,
        init=tag,
        regime=a.regime,
        lam_bsd=a.lam_bsd,
        frac=a.frac,
        n_lab=len(lab),
        enc_ckpt=enc_ckpt,
        recipe=f"spwnet_v2_tournament_{a.ft_epochs}ep",
    )
    t_args = types.SimpleNamespace(
        out_dir=out_root,
        overwrite=a.overwrite,
        seed=a.seed,
        epochs=a.ft_epochs,
        batch_size=256,
        lr=1.5e-3,
        wd=1e-4,
        warmup_epochs=0,
        sample_pow=0.35,
        label_smoothing=0.0,
        gate_reg=1e-3,
        dropout=0.1,
    )
    T.run_one_config(tag, spec, ds, lab, dies_all[ds.val], dies_all[ds.test], t_args, device)

    # Step 3: Measure Empty + Near-Empty OOD FAR (0%, 0-0.5%, 0.5-2%) cleanly!
    best_path = os.path.join(out_root, f"{tag}_best.pt")
    m_eval = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1).to(device)
    m_eval.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    m_eval.eval()
    far_empty = eval_empty_wafer_far(m_eval, ds, fr_all, device)

    # Also evaluate 0 < FR <= 0.5% and 0.5% < FR <= 2% (all or 2000 sample)
    rng_f = np.random.default_rng(0)
    near_empty = {}
    for bname, lo, hi in [("fr_0_0.5pct", 0.0, 0.005), ("fr_0.5_2pct", 0.005, 0.02)]:
        pool = ds.unlabeled[(fr_all[ds.unlabeled] > lo) & (fr_all[ds.unlabeled] <= hi)]
        samp = rng_f.choice(pool, size=min(2000, len(pool)), replace=False)
        n_al = 0
        with torch.no_grad():
            for i in range(0, len(samp), 512):
                x = wm.to_input(ds.fetch(samp[i : i + 512], device))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    pred = m_eval(x).argmax(dim=1)
                n_al += int((pred != NONE_IDX).sum().item())
        near_empty[bname] = round(100.0 * n_al / max(1, len(samp)), 3)

    mjson_path = os.path.join(out_root, f"{tag}_metrics.json")
    with open(mjson_path, encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["empty_wafer_ood"] = far_empty
    payload["near_empty_ood_far_pct"] = near_empty
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(
        f"  [OOD FAR] {tag}: FR==0: {far_empty['far_pct']:.3f}% | 0<FR<=0.5%: {near_empty['fr_0_0.5pct']:.2f}% | 0.5-2%: {near_empty['fr_0.5_2pct']:.2f}%",
        flush=True,
    )
    T.refresh_reports(out_root)


if __name__ == "__main__":
    main()
