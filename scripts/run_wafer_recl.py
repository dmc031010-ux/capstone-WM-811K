"""Wafer-ReCL (Wafer Residual Contrastive Localization) dual-backbone SSL + Frozen Probe + FT runner.

Addresses the Scratch -> none absorption shortcut identified in DINO-JEPA by forcing every wafer x
apart from an exact residual twin x+ = x + delta (synthetic scratch curve / ellipse cluster / partial arc),
with zero shift/crop/scale distortion and an auxiliary 12x12 residual localization head on (f12(x+) - f12(x)).
"""

from __future__ import annotations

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs
from run_spwnet_v2_tournament import (
    NONE_IDX,
    SCRATCH_IDX,
    TOURNEY_PRESETS,
    _make_scheduler,
    _stratify,
    _write_live_progress,
    build_model_from_spec,
)
from scripts.eval_frozen_and_stratified import (
    _compute_detail,
    _knn_predict,
    _linear_probe_once,
    _summarize_probe_runs,
)
from scripts.run_spwnet_v2_ssl import _resolve_dies_path, _select_amp_dtype, encode_spwnet
from scripts.run_wafer_dino_jepa import _mild_wafer_noise, _root_and_pair_metrics, _step_optim, finetune_config
from sp_wnet import optimize_class_scales
from sp_wnet.model import _estimate_die_scale
from wafer import augment as A
from wafer import models as wmodels
from wafer import selfsup
from wafer.data import NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed


def _build_resnet18_encoder(num_classes: int | None = None, arch: str = "resnet18") -> nn.Module:
    wmodels.USE_SA = False
    wmodels.SOFT_STEM = False
    wmodels.POOL_MODE = None
    wmodels.INPUT_DILATE = 0
    wmodels.IMAGENET = False
    model = wmodels.build_model(arch, NUM_CLASSES if num_classes is None else num_classes)
    if num_classes is None:
        model.fc = nn.Identity()
    return model


def _forward_resnet18_with_spatial(enc: nn.Module, x: torch.Tensor, backbone: str = "resnet18"):
    h = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
    h = enc.layer1(h)
    f12 = enc.layer2(h)  # (B, 128, 12, 12) for 96x96 input
    f3 = enc.layer3(f12)  # (B, 256, 6, 6)
    if backbone == "resnet18_l3":
        feat = torch.flatten(enc.avgpool(f3), 1)  # (B, 256)
    elif backbone.startswith("resnet18_l3_zpool"):
        feat = enc.zpool(f3, x)  # (B, out_dim)
    elif backbone == "resnet18_ms":
        f4 = enc.layer4(f3)  # (B, 512, 3, 3)
        feat = torch.cat([torch.flatten(enc.avgpool(f3), 1), torch.flatten(enc.avgpool(f4), 1)], dim=1)  # (B, 768)
    elif backbone == "resnet18_ms_zpool":
        f4 = enc.layer4(f3)  # (B, 512, 3, 3)
        feat = torch.cat([enc.zpool(f3, x), torch.flatten(enc.avgpool(f4), 1)], dim=1)  # (B, 768)
    elif backbone.startswith("resnet18_s16_zpool") or backbone.startswith("resnet18_zpool"):
        f4 = enc.layer4(f3)  # (B, 512, 6, 6) for s16 or (B, 512, 3, 3) for standard resnet18
        feat = enc.zpool(f4, x)  # (B, out_dim)
    else:
        f4 = enc.layer4(f3)
        feat = torch.flatten(enc.avgpool(f4), 1)  # (B, 512)
    v12 = (F.max_pool2d((x > 0.25).float(), 8) > 0.5).to(f12.dtype)
    return feat, f12, v12


def _forward_backbone_with_spatial(backbone: str, enc: nn.Module, x: torch.Tensor):
    if backbone.startswith("resnet18"):
        return _forward_resnet18_with_spatial(enc, x, backbone=backbone)
    return enc.encode_with_spatial(x)


@torch.no_grad()
def _encode_resnet18(enc: nn.Module, ds: WM811K, idx: np.ndarray, device: torch.device, bs: int = 512) -> torch.Tensor:
    enc.eval()
    feats = []
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    for i in range(0, len(idx), bs):
        xb = wmodels.to_input(ds.fetch(idx[i:i + bs], device))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            z = enc(xb).float()
        feats.append(F.normalize(z, dim=1))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def inject_wafer_residual(x_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU injection of realistic synthetic wafer residuals on {0, 1, 2} maps.

    Returns:
      x_plus:  (B, 1, H, W) float in {0, 1, 2} with residual defects painted on normal dies only.
      m12_res: (B, 1, 12, 12) float binary mask of tiles containing >=1 effective residual pixel.
    """
    b, _, h, w = x_base.shape
    dev = x_base.device
    x_in = wmodels.to_input(x_base)
    s_hat = _estimate_die_scale(x_in)  # (B, 1, 1, 1) in [1.0, 3.0]
    valid_normal = (x_base > 0.5) & (x_base < 1.5)

    # Normalized grid coordinates in [-1, 1]
    yy_1d = torch.linspace(-1.0, 1.0, h, device=dev)
    xx_1d = torch.linspace(-1.0, 1.0, w, device=dev)
    yy, xx = torch.meshgrid(yy_1d, xx_1d, indexing="ij")  # (H, W)
    yy = yy.unsqueeze(0)  # (1, H, W)
    xx = xx.unsqueeze(0)
    rr = torch.sqrt(xx * xx + yy * yy)
    ang = torch.atan2(yy, xx)  # [-pi, pi]

    u_type = torch.rand(b, device=dev)
    is_scratch = (u_type < 0.50).view(b, 1, 1, 1)
    is_cluster = ((u_type >= 0.50) & (u_type < 0.85)).view(b, 1, 1, 1)
    is_arc = (u_type >= 0.85).view(b, 1, 1, 1)

    # --- A. Quadratic Bezier scratch curve (50%) ---
    t_steps = 64
    t = torch.linspace(0.0, 1.0, t_steps, device=dev).view(1, t_steps)
    r_m = torch.empty(b, 1, device=dev).uniform_(0.10, 0.92)
    th_m = torch.empty(b, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    mx = r_m * torch.cos(th_m)
    my = r_m * torch.sin(th_m)
    phi = torch.empty(b, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    length = torch.empty(b, 1, device=dev).uniform_(0.30, 1.05)
    dx = 0.5 * length * torch.cos(phi)
    dy = 0.5 * length * torch.sin(phi)
    curv = torch.empty(b, 1, device=dev).uniform_(-0.35, 0.35)
    p0x, p0y = mx - dx, my - dy
    p2x, p2y = mx + dx, my + dy
    p1x = mx - curv * torch.sin(phi)
    p1y = my + curv * torch.cos(phi)
    omt = 1.0 - t
    px = omt * omt * p0x + 2.0 * omt * t * p1x + t * t * p2x
    py = omt * omt * p0y + 2.0 * omt * t * p1y + t * t * p2y
    ix = ((px + 1.0) * 0.5 * (w - 1)).round().long().clamp(0, w - 1)
    iy = ((py + 1.0) * 0.5 * (h - 1)).round().long().clamp(0, h - 1)
    flat_idx = iy * w + ix  # (B, T)
    raw_line = torch.zeros(b, h * w, device=dev, dtype=torch.float32)
    raw_line.scatter_(1, flat_idx, 1.0)
    raw_line = raw_line.view(b, 1, h, w)
    line_d3 = F.max_pool2d(raw_line, kernel_size=3, stride=1, padding=1)
    line_d2 = F.max_pool2d(F.pad(raw_line, (0, 1, 0, 1)), kernel_size=2, stride=1)
    line_dil = torch.where(s_hat >= 2.2, line_d3, torch.where(s_hat >= 1.6, line_d2, raw_line))
    p_keep_s = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.60, 0.95)
    mask_scratch = (line_dil > 0.5) & (torch.rand(b, 1, h, w, device=dev) < p_keep_s)

    # --- B. Rotated ellipse cluster (35%: 50% interior / 50% edge) ---
    is_edge = torch.rand(b, 1, device=dev) < 0.50
    r_in = torch.empty(b, 1, device=dev).uniform_(0.0, 0.68)
    r_ed = torch.empty(b, 1, device=dev).uniform_(0.68, 0.96)
    rc = torch.where(is_edge, r_ed, r_in)
    th_c = torch.empty(b, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    cx = (rc * torch.cos(th_c)).view(b, 1, 1)
    cy = (rc * torch.sin(th_c)).view(b, 1, 1)
    alpha = torch.empty(b, 1, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    a_ax = torch.empty(b, 1, 1, device=dev).uniform_(0.06, 0.20)
    b_ax = torch.empty(b, 1, 1, device=dev).uniform_(0.04, 0.14)
    ox, oy = xx - cx, yy - cy
    eu = ca * ox + sa * oy
    ev = -sa * ox + ca * oy
    d2 = (eu / a_ax) ** 2 + (ev / b_ax) ** 2
    fill_prob = (1.0 - (d2 - 0.5) / 1.7).clamp(0.0, 1.0)
    mask_cluster = ((d2 <= 2.2) & (torch.rand(b, h, w, device=dev) < fill_prob)).unsqueeze(1)

    # --- C. Partial radial arc (15%) ---
    r0 = torch.empty(b, 1, 1, device=dev).uniform_(0.35, 0.95)
    dr = torch.empty(b, 1, 1, device=dev).uniform_(0.03, 0.08)
    half_w = (0.5 * dr).clamp_min(1.0 / h)
    th0 = torch.empty(b, 1, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
    dth_span = torch.empty(b, 1, 1, device=dev).uniform_(0.4, 2.2)
    dth = torch.remainder(ang - th0, 2.0 * math.pi)
    p_keep_a = torch.empty(b, 1, 1, 1, device=dev).uniform_(0.55, 0.90)
    arc_geom = ((rr - r0).abs() <= half_w) & (dth <= dth_span)
    mask_arc = arc_geom.unsqueeze(1) & (torch.rand(b, 1, h, w, device=dev) < p_keep_a)

    res_mask = (is_scratch & mask_scratch) | (is_cluster & mask_cluster) | (is_arc & mask_arc)
    eff_res = res_mask & valid_normal

    # Guaranteed fallback segment for non-empty wafers with <4 effective residual pixels
    n_eff = eff_res.flatten(1).sum(dim=1)
    n_norm = valid_normal.flatten(1).sum(dim=1)
    need_fb = (n_eff < 4) & (n_norm > 0)
    if need_fb.any():
        fb_ids = need_fb.nonzero(as_tuple=False).squeeze(1)
        nb = fb_ids.numel()
        vn_sub = valid_normal[fb_ids, 0].reshape(nb, h * w)
        scores = torch.rand(nb, h * w, device=dev).masked_fill(~vn_sub, -1.0)
        seed_idx = scores.argmax(dim=1)
        sy = (seed_idx // w).float() / max(h - 1, 1) * 2.0 - 1.0
        sx = (seed_idx % w).float() / max(w - 1, 1) * 2.0 - 1.0
        f_ang = torch.empty(nb, 1, device=dev).uniform_(0.0, 2.0 * math.pi)
        f_t = torch.linspace(-0.25, 0.25, 32, device=dev).view(1, 32)
        fx = sx.unsqueeze(1) + f_t * torch.cos(f_ang)
        fy = sy.unsqueeze(1) + f_t * torch.sin(f_ang)
        fix = ((fx + 1.0) * 0.5 * (w - 1)).round().long().clamp(0, w - 1)
        fiy = ((fy + 1.0) * 0.5 * (h - 1)).round().long().clamp(0, h - 1)
        fb_canvas = torch.zeros(nb, h * w, device=dev, dtype=torch.float32)
        fb_canvas.scatter_(1, fiy * w + fix, 1.0)
        fb_dil = F.max_pool2d(fb_canvas.view(nb, 1, h, w), kernel_size=3, stride=1, padding=1) > 0.5
        fb_eff = eff_res[fb_ids] | (fb_dil & valid_normal[fb_ids])

        # Last-resort top-k valid normal dies if a wafer has tiny scattered normal dies (<4 on segment)
        still_low = (fb_eff.flatten(1).sum(dim=1) < 4) & (n_norm[fb_ids] > 0)
        if still_low.any():
            low_sub = still_low.nonzero(as_tuple=False).squeeze(1)
            k_pick = min(8, h * w)
            top_idx = scores[low_sub].topk(k_pick, dim=1).indices
            extra = torch.zeros(low_sub.numel(), h * w, device=dev, dtype=torch.bool)
            extra.scatter_(1, top_idx, True)
            fb_eff[low_sub] = fb_eff[low_sub] | (extra.view(-1, 1, h, w) & valid_normal[fb_ids[low_sub]])
        eff_res[fb_ids] = fb_eff

    x_plus = torch.where(eff_res, torch.full_like(x_base, 2.0), x_base)
    m12_res = (F.max_pool2d(eff_res.float(), kernel_size=8) > 0.5).float()
    return x_plus, m12_res


@torch.no_grad()
def _cmv_geom_pair(x: torch.Tensor, cell: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """Complementary cell=6 partition with exact shift=0, scale=1.0, mild noise, independent flip+rotate."""
    b, _, h, w = x.shape
    dev = x.device
    oy = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    ox = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    cy = (torch.arange(h, device=dev)[None, None, :, None] + oy) // cell
    cx = (torch.arange(w, device=dev)[None, None, None, :] + ox) // cell
    n = (max(h, w) + 2 * cell) // cell + 1
    pm = torch.empty(b, 1, 1, device=dev).uniform_(0.40, 0.60)
    keep = torch.rand(b, n, n, device=dev) < pm
    bi = torch.arange(b, device=dev)[:, None, None, None]
    m_patch = keep[bi, cy, cx]
    wafer = x > 0
    v1 = _mild_wafer_noise(x.masked_fill(m_patch & wafer, 0.0), p_min=0.002, p_max=0.012)
    v2 = _mild_wafer_noise(x.masked_fill((~m_patch) & wafer, 0.0), p_min=0.002, p_max=0.012)
    v1 = A.hflip(A.rotate(v1))
    v2 = A.hflip(A.rotate(v2))
    return v1, v2


def _print_topo_ch_norms(enc: nn.Module, label: str) -> None:
    if hasattr(enc, "stem") and hasattr(enc.stem, "topo_branch") and enc.stem.topo_branch is not None:
        w = enc.stem.topo_branch.s1_c1.weight.detach().float()
        norms = w.pow(2).sum(dim=(0, 2, 3)).sqrt().cpu().tolist()
        fmt = ",".join(f"{v:.3f}" for v in norms)
        if len(norms) >= 6:
            r_over_def = norms[3] / max(norms[0], 1e-6)
            print(
                f"[ch_norms:{label}] s1_c1 [def,val,anom,r,conn3,ringC]=[{fmt}] r/def={r_over_def:.3f}",
                flush=True,
            )
        else:
            print(f"[ch_norms:{label}] s1_c1 norms=[{fmt}]", flush=True)


def pretrain_wafer_recl(
    backbone: str,
    spec: dict,
    model_args,
    ds: WM811K,
    sub: np.ndarray,
    epochs: int,
    b_pair: int,
    lr: float,
    wd: float,
    temp: float,
    lam_loc: float,
    seed: int,
    device: torch.device,
    out_ckpt: str,
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
    preset: str = "r4d_topo_attn",
    ssl_loss: str = "infonce",
    save_milestones: tuple[int, ...] = (),
    view_mode: str = "6view",
    twin_mode: str = "3term",
):
    set_seed(seed)
    suffix = "Wafer-ReCL-NC" if ssl_loss == "vicreg_twin" else "Wafer-ReCL"
    if backbone == "resnet18":
        enc = _build_resnet18_encoder(num_classes=None).to(device)
        feat_dim = 512
        c12 = 128
        tag_name = f"resnet18+{suffix}"
    else:
        enc = build_model_from_spec(spec, model_args).to(device)
        feat_dim = enc.in_dim
        c12 = 56
        tag_name = f"{preset}+{suffix}"

    proj = nn.Sequential(
        nn.Linear(feat_dim, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Linear(256, 128),
    ).to(device)
    loc_head = nn.Conv2d(c12, 1, kernel_size=1).to(device)

    params = list(enc.parameters()) + list(proj.parameters()) + list(loc_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = max(1, len(sub) // (2 * b_pair))  # 390 steps at sub=100K, B_pair=128 (299,520 views/ep, parity w/ cmv_k11_3)
    total_steps = max(1, steps * epochs)
    sched = _make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    pos_weight = torch.tensor([4.0], device=device, dtype=torch.float32)
    labels_2b = torch.arange(2 * b_pair, device=device)
    target = torch.cat([labels_2b + 2 * b_pair, labels_2b], dim=0)
    rng = np.random.default_rng(seed)

    print(
        f"--- Wafer-ReCL SSL ({tag_name}, loss={ssl_loss}, views={view_mode}, twin={twin_mode}) "
        f"params={sum(p.numel() for p in enc.parameters()):,} "
        f"feat_dim={feat_dim} c12={c12} sub={len(sub):,} ep={epochs} B_pair={b_pair} steps={steps} "
        f"lr={lr:g} wd={wd:g} temp={temp:g} lam_loc={lam_loc:g} milestones={list(save_milestones)} "
        f"dtype={str(amp_dtype).split('.')[-1]} ---",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    perm = rng.permutation(sub)
    cursor = 0

    for ep in range(1, epochs + 1):
        enc.train()
        proj.train()
        loc_head.train()
        t0 = time.time()
        tot_loss = tot_con = tot_loc = tot_ah = tot_lf1 = 0.0
        tot_inv = tot_var = tot_cov = tot_twin = 0.0

        for s in range(steps):
            if cursor + b_pair > len(perm):
                perm = rng.permutation(sub)
                cursor = 0
            batch_idx = np.sort(perm[cursor:cursor + b_pair])
            cursor += b_pair
            with torch.no_grad():
                x = ds.fetch(batch_idx, device)
                x_base = A.hflip(A.rotate(x))
                x_plus, m12_res = inject_wafer_residual(x_base)
                v_c1_x, v_c2_x = _cmv_geom_pair(x_base, cell=6)
                v_c1_xp, v_c2_xp = _cmv_geom_pair(x_plus, cell=6)
                if view_mode == "4view":
                    v_all = wmodels.to_input(torch.cat([x_base, x_plus, v_c1_x, v_c1_xp], dim=0))
                else:
                    v_all = wmodels.to_input(torch.cat([x_base, x_plus, v_c1_x, v_c2_x, v_c1_xp, v_c2_xp], dim=0))

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                feat_all, f12_all, v12_all = _forward_backbone_with_spatial(backbone, enc, v_all)
                u_all = proj(feat_all).float()
                f12_bx, f12_bxp = f12_all[:b_pair], f12_all[b_pair:2 * b_pair]
                v12_bx = v12_all[:b_pair]
                loc_logits = loc_head(f12_bxp - f12_bx).float()

            if ssl_loss == "vicreg_twin":
                if view_mode == "4view":
                    u_bx, u_bxp, u_xb, u_xpb = u_all.chunk(4, dim=0)
                else:
                    u_bx, u_bxp, u_c1x, u_c2x, u_c1xp, u_c2xp = u_all.chunk(6, dim=0)
                    u_xb = 0.5 * (u_c1x + u_c2x)
                    u_xpb = 0.5 * (u_c1xp + u_c2xp)
                u_a = torch.cat([u_bx, u_bxp], dim=0)
                u_b = torch.cat([u_xb, u_xpb], dim=0)
                l_inv = F.mse_loss(u_a, u_b)
                std_a = torch.sqrt(u_a.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
                std_b = torch.sqrt(u_b.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
                l_var = 0.5 * (F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean())
                n_emb, d_emb = u_a.shape
                ua_c = u_a - u_a.mean(dim=0, keepdim=True)
                ub_c = u_b - u_b.mean(dim=0, keepdim=True)
                cov_a = (ua_c.T @ ua_c) / max(n_emb - 1, 1)
                cov_b = (ub_c.T @ ub_c) / max(n_emb - 1, 1)
                off_a = cov_a.pow(2).sum() - cov_a.diagonal().pow(2).sum()
                off_b = cov_b.pow(2).sum() - cov_b.diagonal().pow(2).sum()
                l_cov = 0.5 * (off_a + off_b) / d_emb

                z_bx = F.normalize(u_bx, dim=1, eps=1e-6)
                z_bxp = F.normalize(u_bxp, dim=1, eps=1e-6)
                z_xb = F.normalize(u_xb, dim=1, eps=1e-6)
                z_xpb = F.normalize(u_xpb, dim=1, eps=1e-6)
                pos_1 = (z_bx * z_xb).sum(dim=1)
                neg_1 = (z_bx * z_xpb).sum(dim=1)
                pos_2 = (z_bxp * z_xpb).sum(dim=1)
                neg_2 = (z_bxp * z_xb).sum(dim=1)
                neg_base = (z_bx * z_bxp).sum(dim=1)
                if twin_mode == "1term":
                    l_twin = F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp).mean()
                else:
                    l_twin = (
                        F.softplus((neg_1 - pos_1) / temp).mean()
                        + F.softplus((neg_2 - pos_2) / temp).mean()
                        + F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp).mean()
                    ) / 3.0
                loss_con = l_inv + l_var + 0.04 * l_cov + l_twin
                tot_inv += float(l_inv.item())
                tot_var += float(l_var.item())
                tot_cov += float(l_cov.item())
                tot_twin += float(l_twin.item())
            else:
                z_all = F.normalize(u_all, dim=1)
                if view_mode == "4view":
                    z_bx, z_bxp, z_xb, z_xpb = z_all.chunk(4, dim=0)
                else:
                    z_bx, z_bxp, z_c1x, z_c2x, z_c1xp, z_c2xp = z_all.chunk(6, dim=0)
                    z_xb = F.normalize(0.5 * (z_c1x + z_c2x), dim=1)
                    z_xpb = F.normalize(0.5 * (z_c1xp + z_c2xp), dim=1)
                z = torch.cat([z_bx, z_bxp, z_xb, z_xpb], dim=0)  # (4*B_pair, 128)
                sim = (z @ z.T) / temp
                sim.fill_diagonal_(-1e4)
                loss_con = F.cross_entropy(sim, target)

            valid_m = (v12_bx > 0.5).float()
            if lam_loc > 0.0:
                bce = F.binary_cross_entropy_with_logits(
                    loc_logits, m12_res, pos_weight=pos_weight, reduction="none"
                )
                loss_loc = (bce * valid_m).sum() / valid_m.sum().clamp_min(1.0)
                loss = loss_con + lam_loc * loss_loc
            else:
                loss_loc = torch.zeros((), device=device)
                loss = loss_con

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at ep={ep} step={s}: loss={loss.item()} "
                    f"con={loss_con.item()} loc={loss_loc.item()}"
                )

            opt.zero_grad(set_to_none=True)
            _step_optim(opt, sched, scaler, params, loss, grad_clip)

            with torch.no_grad():
                ah1 = ((z_bx * z_xb).sum(dim=1) > (z_bx * z_xpb).sum(dim=1)).float().mean()
                ah2 = ((z_bxp * z_xpb).sum(dim=1) > (z_bxp * z_xb).sum(dim=1)).float().mean()
                acc_hard = 0.5 * (ah1 + ah2)

                pred_m = (loc_logits > 0.0) & (valid_m > 0.5)
                true_m = (m12_res > 0.5) & (valid_m > 0.5)
                tp = (pred_m & true_m).sum().float()
                fp = (pred_m & (~true_m)).sum().float()
                fn = ((~pred_m) & true_m).sum().float()
                loc_f1 = (2.0 * tp) / (2.0 * tp + fp + fn).clamp_min(1.0)

            tot_loss += float(loss.item())
            tot_con += float(loss_con.item())
            tot_loc += float(loss_loc.item())
            tot_ah += float(acc_hard.item())
            tot_lf1 += float(loc_f1.item())

        denom = max(steps, 1)
        avg_loss = tot_loss / denom
        avg_con = tot_con / denom
        avg_loc = tot_loc / denom
        avg_ah = tot_ah / denom
        avg_lf1 = tot_lf1 / denom
        extra = ""
        if ssl_loss == "vicreg_twin":
            extra = (
                f" inv={tot_inv / denom:.4f} var={tot_var / denom:.4f} "
                f"cov={tot_cov / denom:.4f} twin={tot_twin / denom:.4f}"
            )
        print(
            f"ssl epoch={ep}/{epochs} loss={avg_loss:.4f} sec={time.time() - t0:.1f} "
            f"con={avg_con:.4f} loc={avg_loc:.4f} acc_hard={avg_ah:.3f} loc_f1={avg_lf1:.3f}{extra}",
            flush=True,
        )
        if backbone == "spwnet" and (ep in (3, 5, 10, 15, 20, 30, 40) or ep == epochs):
            _print_topo_ch_norms(enc, f"ep{ep}")
        if ep in save_milestones and ep != epochs:
            m_path = out_ckpt.replace(f"_e{epochs}.pt", f"_e{ep}.pt")
            if m_path == out_ckpt:
                root, ext = os.path.splitext(out_ckpt)
                m_path = f"{root}_ep{ep}{ext}"
            torch.save(enc.state_dict(), m_path)
            print(f"Saved milestone checkpoint -> {m_path}", flush=True)
        if ep % 10 == 0 or ep == epochs:
            torch.save(enc.state_dict(), out_ckpt)
        if live_progress_dir:
            _write_live_progress(
                live_progress_dir,
                {
                    "tag": f"{tag_name} SSL",
                    "preset_idx": 1,
                    "preset_total": 2,
                    "ep": ep,
                    "total_ep": epochs,
                    "loss": round(avg_loss, 4),
                    "val_macro": 0.0,
                    "best_val_macro": 0.0,
                    "s_f1": 0.0,
                    "status": "running",
                },
            )

    print(f"Saved SSL encoder checkpoint -> {out_ckpt}", flush=True)
    return enc


def resnet_finetune_config(
    cfg_name: str,
    enc_ckpt: str | None,
    ds: WM811K,
    lab_idx: np.ndarray,
    dies_val,
    dies_test,
    ft_epochs: int,
    lp_epochs: int,
    bb_lr_mult: float,
    batch_size: int,
    seed: int,
    device: torch.device,
    out_dir: str,
    tag_prefix: str,
    lr: float = 1.5e-3,
    wd: float = 3e-4,
    warmup_ep: int = 5,
    sample_pow: float = 0.35,
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
):
    set_seed(seed)
    model = _build_resnet18_encoder(num_classes=NUM_CLASSES).to(device)
    if enc_ckpt is not None:
        sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
        bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = model.load_state_dict(bb_sd, strict=False)
        print(
            f"[FT init:{cfg_name}] loaded {enc_ckpt} (missing={len(missing)} fc-only, unexpected={len(unexpected)})",
            flush=True,
        )

    steps = math.ceil(len(lab_idx) / batch_size)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    sampler = BalancedSampler(ds.labels[lab_idx], seed, power=sample_pow)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"resnet18_{tag_prefix}_{cfg_name}_ft{ft_epochs}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()

    if lp_epochs > 0:
        head_params = list(model.fc.parameters())
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("fc."))
        lp_opt = torch.optim.AdamW(head_params, lr=3e-3, weight_decay=1e-4)
        lp_sched = _make_scheduler(lp_opt, lp_epochs * steps, min(steps, lp_epochs * steps // 5))
        print(f"--- [{cfg_name}] LP warmup ep={lp_epochs} lr=3e-3 ---", flush=True)
        for ep in range(1, lp_epochs + 1):
            model.eval()
            model.fc.train()
            tot = 0.0
            for s in range(steps):
                idx = lab_idx[sampler(batch_size)]
                y = torch.from_numpy(ds.labels[idx]).to(device).long()
                with torch.no_grad():
                    x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
                lp_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss = criterion(model(x), y)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{cfg_name} LP] non-finite loss ep={ep} step={s}: {loss.item()}")
                _step_optim(lp_opt, lp_sched, scaler, head_params, loss, grad_clip)
                tot += float(loss.item())
            if ep == 1 or ep == lp_epochs or ep % 5 == 0:
                val_probs = predict_probs(model, ds, ds.val, device)
                val_m = compute_metrics(ds.labels[ds.val], val_probs)
                print(
                    f"[LP:{cfg_name}] ep={ep}/{lp_epochs} loss={tot / steps:.4f} "
                    f"val_macro={val_m['macro_f1']:.4f} S_F1={val_m['per_class_f1']['Scratch']:.4f}",
                    flush=True,
                )
        for p in model.parameters():
            p.requires_grad_(True)

    if lp_epochs > 0:
        head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
        bb_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        opt = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": lr * bb_lr_mult},
                {"params": head_params, "lr": lr},
            ],
            weight_decay=wd,
        )
        all_params = bb_params + head_params
    else:
        all_params = list(model.parameters())
        opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=wd)

    sched = _make_scheduler(opt, ft_epochs * steps, warmup_ep * steps)
    print(
        f"--- [{cfg_name}] FT backbone=resnet18 ep={ft_epochs} lr={lr} "
        f"bb_mult={bb_lr_mult if lp_epochs > 0 else 1.0} wd={wd} dtype={str(amp_dtype).split('.')[-1]} ---",
        flush=True,
    )
    for ep in range(1, ft_epochs + 1):
        model.train()
        tot = 0.0
        for s in range(steps):
            idx = lab_idx[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{cfg_name} FT] non-finite loss ep={ep} step={s}: {loss.item()}")
            _step_optim(opt, sched, scaler, all_params, loss, grad_clip)
            tot += float(loss.item())

        val_probs = predict_probs(model, ds, ds.val, device)
        val_m = compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if live_progress_dir:
            _write_live_progress(
                live_progress_dir,
                {
                    "tag": f"{cfg_name} FT",
                    "preset_idx": 2,
                    "preset_total": 2,
                    "ep": ep,
                    "total_ep": ft_epochs,
                    "loss": round(tot / steps, 4),
                    "val_macro": round(val_m["macro_f1"], 4),
                    "best_val_macro": round(best_val_f1, 4),
                    "s_f1": round(val_m["per_class_f1"]["Scratch"], 4),
                    "status": "done" if ep == ft_epochs else "running",
                },
            )
        if ep % 5 == 0 or ep == ft_epochs:
            cm = val_m["confusion"]
            print(
                f"[FT:{cfg_name}] ep={ep}/{ft_epochs} loss={tot / steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                f"S_F1={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_probs = predict_probs(model, ds, ds.val, device)
    test_probs = predict_probs(model, ds, ds.test, device)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    lat_ms = benchmark_latency_ms(model, device)

    val_s = _stratify(ds.labels[ds.val], val_probs, dies_val)
    val_ts = _stratify(ds.labels[ds.val], val_probs, dies_val, scales=scales)
    tst_s = _stratify(ds.labels[ds.test], test_probs, dies_test)
    tst_ts = _stratify(ds.labels[ds.test], test_probs, dies_test, scales=scales)
    val_root = _root_and_pair_metrics(ds.labels[ds.val], val_probs)
    tst_root = _root_and_pair_metrics(ds.labels[ds.test], test_probs)
    tst_t_root = _root_and_pair_metrics(ds.labels[ds.test], test_probs, scales=scales)

    va, vt, ta, tt = val_s["all"], val_ts["all"], tst_s["all"], tst_ts["all"]
    print(
        f"[DONE:{cfg_name}] Val={va['macro_f1']:.4f}(T={vt['macro_f1']:.4f},S={va['per_class_f1']['Scratch']:.4f}) | "
        f"Test={ta['macro_f1']:.4f}(T={tt['macro_f1']:.4f},S={ta['per_class_f1']['Scratch']:.4f},"
        f"S->n={ta['confusion'][SCRATCH_IDX][NONE_IDX]},n->S={ta['confusion'][NONE_IDX][SCRATCH_IDX]}) | "
        f"root={tst_root['root_acc']:.4f} L<->EL={tst_root['loc_edge_loc_swap']} S<->L={tst_root['scratch_loc_swap']} "
        f"D<->n={tst_root['defect_none_swap']}",
        flush=True,
    )
    return {
        "backbone": "resnet18",
        "params": sum(p.numel() for p in model.parameters()),
        "lp_epochs": lp_epochs,
        "bb_lr_mult": bb_lr_mult if lp_epochs > 0 else 1.0,
        "ft_ckpt": best_path,
        "best_epoch": best_ep,
        "ft_sec": round(time.time() - t0, 1),
        "ms_per_wafer": round(lat_ms, 5),
        "scales": scales.tolist(),
        "val": val_s,
        "val_tuned": val_ts,
        "test_argmax": tst_s,
        "test_tuned": tst_ts,
        "root_metrics_val": val_root,
        "root_metrics_test": tst_root,
        "root_metrics_test_tuned": tst_t_root,
    }


def main():
    p = argparse.ArgumentParser(description="Wafer-ReCL Dual-Backbone SSL + Frozen Probe + FT")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=None)
    p.add_argument("--backbone", default="spwnet", choices=["resnet18", "spwnet"])
    p.add_argument("--preset", default="r4d_topo_attn", choices=list(TOURNEY_PRESETS))
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
    p.add_argument("--lp_epochs", type=int, default=10)
    p.add_argument("--bb_lr_mult", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=128, help="SSL pair batch size B_pair (forward sees 6*B_pair views)")
    p.add_argument("--ft_batch_size", type=int, default=256)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--ssl_wd", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--lam_loc", type=float, default=1.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--polar_r", type=int, default=12)
    p.add_argument("--polar_t", type=int, default=24)
    p.add_argument("--ft_configs", default=None)
    p.add_argument("--enc_ckpt", default=None)
    p.add_argument("--skip_ssl_if_exists", action="store_true")
    p.add_argument("--skip_frozen", action="store_true")
    p.add_argument("--ssl_loss", default="infonce", choices=["infonce", "vicreg_twin"])
    p.add_argument("--view_mode", default="6view", choices=["6view", "4view"])
    p.add_argument("--twin_mode", default="3term", choices=["3term", "1term"])
    p.add_argument("--save_milestones", default="", help="Comma-separated epoch milestones to save separately, e.g. 15,30")
    p.add_argument("--tag_prefix", default="recl")
    p.add_argument("--live_progress_dir", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.ft_configs is None:
        args.ft_configs = "resnet_vanilla" if args.backbone == "resnet18" else "flat_vanilla"
    if args.out is None:
        args.out = (
            "results/track1_recl_resnet18_eval.json"
            if args.backbone == "resnet18"
            else "results/spwnet_v2_recl_eval.json"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, seed=args.seed)
    dies_path = _resolve_dies_path(args.cache, args.dies)
    dies_all = np.load(dies_path)[:, 2] if dies_path else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None

    sub_path = os.path.join(args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{args.seed}", "ssl_subset_random.npy")
    if os.path.exists(sub_path):
        sub = np.load(sub_path)
    else:
        os.makedirs(os.path.dirname(sub_path), exist_ok=True)
        sub, _ = selfsup.select_subset(ds, 0.0, selfsup.V3["n_sub"], args.seed)
        np.save(sub_path, sub)

    spec = TOURNEY_PRESETS[args.preset] if args.backbone == "spwnet" else TOURNEY_PRESETS["r0_cnn"]
    model_args = types.SimpleNamespace(
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        polar_r=args.polar_r,
        polar_t=args.polar_t,
    )
    recl_slug = "recl_nc" if args.ssl_loss == "vicreg_twin" else "recl"
    if args.backbone == "resnet18":
        default_enc = os.path.join(
            args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{args.seed}",
            f"{recl_slug}_resnet18_e{args.ssl_epochs}.pt",
        )
    else:
        default_enc = os.path.join(
            args.cache, "ver3", "runs", "spwnet_v2", "p0.05", f"seed{args.seed}",
            f"spwnet_v2_{args.preset}_{recl_slug}_e{args.ssl_epochs}.pt",
        )
    enc_ckpt = args.enc_ckpt or default_enc
    milestones = tuple(int(x.strip()) for x in args.save_milestones.split(",") if x.strip())

    if os.path.exists(enc_ckpt) and args.skip_ssl_if_exists:
        print(f"Reusing existing SSL encoder: {enc_ckpt}", flush=True)
        enc = _build_resnet18_encoder(num_classes=None).to(device) if args.backbone == "resnet18" else build_model_from_spec(spec, model_args).to(device)
        enc.load_state_dict(torch.load(enc_ckpt, map_location=device, weights_only=True))
    else:
        enc = pretrain_wafer_recl(
            args.backbone,
            spec,
            model_args,
            ds,
            sub,
            args.ssl_epochs,
            args.batch_size,
            args.ssl_lr,
            args.ssl_wd,
            args.temp,
            args.lam_loc,
            args.seed,
            device,
            enc_ckpt,
            grad_clip=args.grad_clip,
            live_progress_dir=args.live_progress_dir,
            preset=args.preset,
            ssl_loss=args.ssl_loss,
            save_milestones=milestones,
            view_mode=args.view_mode,
            twin_mode=args.twin_mode,
        )

    frozen_res = None
    if not args.skip_frozen:
        y_l = torch.as_tensor(ds.labels[lab_idx], device=device)
        y_v_np = ds.labels[ds.val]
        y_t_np = ds.labels[ds.test]
        enc_fn = _encode_resnet18 if args.backbone == "resnet18" else encode_spwnet
        fl = enc_fn(enc, ds, lab_idx, device)
        fv = enc_fn(enc, ds, ds.val, device)
        ft = enc_fn(enc, ds, ds.test, device)
        knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
        knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
        lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
        lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
        label = "resnet18" if args.backbone == "resnet18" else args.preset
        print(
            f"[Frozen {label}+Wafer-ReCL frac={args.frac:g}] "
            f"kNN Val/Tst={knn_val['macro_f1']:.4f}/{knn_tst['macro_f1']:.4f} (S={knn_val['scratch_f1']:.4f}/{knn_tst['scratch_f1']:.4f}) | "
            f"Lin(cw) Val/Tst={lin_cw['val_macro_mean']:.4f}/{lin_cw['test_macro_mean']:.4f} S={lin_cw['val_scratch_mean']:.4f} | "
            f"Lin(unw) Val/Tst={lin_unw['val_macro_mean']:.4f}/{lin_unw['test_macro_mean']:.4f} S={lin_unw['val_scratch_mean']:.4f}",
            flush=True,
        )
        frozen_res = {
            "knn_val": knn_val,
            "knn_test": knn_tst,
            "linear_cw_inv": lin_cw,
            "linear_unweighted": lin_unw,
        }

    ft_dir = os.path.dirname(os.path.abspath(args.out))
    ft_results = {}
    cfgs = [c.strip() for c in args.ft_configs.split(",") if c.strip()]
    if args.backbone == "resnet18":
        r_map = {
            "resnet_vanilla": (0, enc_ckpt),
            "resnet_lpft": (args.lp_epochs, enc_ckpt),
            "resnet_nossl": (0, None),
        }
        for cfg in cfgs:
            if cfg not in r_map:
                raise ValueError(f"Unknown resnet18 ft_config {cfg!r}, valid={list(r_map)}")
            c_lp, c_ckpt = r_map[cfg]
            ft_results[cfg] = resnet_finetune_config(
                cfg,
                c_ckpt,
                ds,
                lab_idx,
                dies_val,
                dies_test,
                args.ft_epochs,
                c_lp,
                args.bb_lr_mult,
                args.ft_batch_size,
                args.seed,
                device,
                ft_dir,
                args.tag_prefix,
                grad_clip=args.grad_clip,
                live_progress_dir=args.live_progress_dir,
            )
    else:
        flat_preset = args.preset[:-5] if args.preset.endswith("_hier") else args.preset
        hier_preset = f"{flat_preset}_hier" if f"{flat_preset}_hier" in TOURNEY_PRESETS else flat_preset
        cfg_map = {
            "flat_vanilla": (flat_preset, 0, enc_ckpt),
            "flat_lpft": (flat_preset, args.lp_epochs, enc_ckpt),
            "hier_vanilla": (hier_preset, 0, enc_ckpt),
            "hier_lpft": (hier_preset, args.lp_epochs, enc_ckpt),
            "flat_nossl": (flat_preset, 0, None),
            "hier_nossl": (hier_preset, 0, None),
        }
        for cfg in cfgs:
            if cfg not in cfg_map:
                raise ValueError(f"Unknown spwnet ft_config {cfg!r}, valid={list(cfg_map)}")
            c_preset, c_lp, c_ckpt = cfg_map[cfg]
            ft_results[cfg] = finetune_config(
                cfg,
                c_preset,
                TOURNEY_PRESETS[c_preset],
                model_args,
                c_ckpt,
                ds,
                lab_idx,
                dies_val,
                dies_test,
                args.ft_epochs,
                c_lp,
                args.bb_lr_mult,
                args.ft_batch_size,
                args.seed,
                device,
                ft_dir,
                args.tag_prefix,
                grad_clip=args.grad_clip,
                live_progress_dir=args.live_progress_dir,
            )

    payload = {
        "backbone": args.backbone,
        "preset": "resnet18" if args.backbone == "resnet18" else args.preset,
        "ssl_mode": "wafer_recl_nc" if args.ssl_loss == "vicreg_twin" else "wafer_recl",
        "ssl_loss": args.ssl_loss,
        "view_mode": args.view_mode,
        "twin_mode": args.twin_mode,
        "lam_loc": args.lam_loc,
        "frac": args.frac,
        "n_labeled": int(len(lab_idx)),
        "params": sum(p.numel() for p in enc.parameters()),
        "active_factors": f"{enc.active_factor_count()}/{enc.in_dim}" if args.backbone == "spwnet" else "n/a",
        "enc_ckpt": enc_ckpt,
        "frozen": frozen_res,
        "finetuned": ft_results,
    }
    os.makedirs(ft_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"=== {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
