"""Hybrid SSL (NC-min x K13.10) for WM-811K: Unified Non-Contrastive Twin + Grain-Matched HN + Loc + 7-Way Cls.

Combines the proven complementary strengths of Wafer-ReCL-NC-min and K13.10 with zero shortcuts:
  - From NC-min: VICReg (zero False-Negative repulsion) + 1-term Twin Margin + CMV 6x6 masking (zero crop/shift).
  - From K13.10: Erosion die-grain snapping (g in {1,2,3}) + grain-matched uniform 1->2 bg noise
                 + Hard-Negative Clean distractors (stubs / specks / parallel dashed scanline ticks)
                 + BCE+Dice spatial localization + 7-way synthetic defect classification.

Core geometric synergy (6-view parity with NC-min):
  - x_clean: rotate + hflip + grain-matched uniform 1->2 bg noise (0..4%)
  - x_hn:    x_clean + grain-snapped HN distractors on 60% of wafers (unmasked, y=0)
  - x_plus:  x_clean + grain-snapped 6-way defect (unmasked, y in 1..6, pixel-aligned with x_hn)
  - VICReg pulls (x_hn <-> CMV(x_clean)) [explicit HN invariance] and (x_plus <-> CMV(x_plus)).
  - 1-term Twin Margin pushes (x_hn <-> x_plus) apart.
  - Optional H2: 12x12 residual loc_head(f12(x_plus) - f12(x_hn)) with masked BCE + Dice.
  - Optional H3: 7-way cls_head on unmasked (feat(x_hn)->0 [25%], feat(x_plus)->1..6 [75%]).

Ladder modes:
  - h1 (ncmin_grain_hn):   VICReg + 1-term Twin + K13.10 Grain/BG/HN-invariance (lam_loc=0, lam_cls=0)
  - h2 (ncmin_grain_hn_loc): H1 + 12x12 BCE+Dice residual localization (lam_loc=1.0, lam_cls=0)
  - h3 (ncmin_k13_full):   H2 + 7-way synthetic defect classification (lam_loc=1.0, lam_cls=0.5)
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

from run_spwnet_v2_tournament import TOURNEY_PRESETS, _make_scheduler, build_model_from_spec
from scripts.eval_ver3_ft import run_ver3_ft_one
from scripts.run_k13_spwnet import evaluate_spwnet_frozen_and_geometry
from scripts.run_k13_ssl import (
    _dice_loss_from_logits,
    _get_grid_coords,
    add_grain_matched_noise,
    estimate_die_grain,
    evaluate_encoder_geometry,
    evaluate_frozen_encoder,
    snap_mask_to_grain,
)
from scripts.run_spwnet_v2_ssl import _resolve_dies_path, _select_amp_dtype
from scripts.run_wafer_dino_jepa import _step_optim
from scripts.run_wafer_recl import (
    _build_resnet18_encoder,
    _cmv_geom_pair,
    _forward_backbone_with_spatial,
    inject_wafer_residual,
)
from wafer import augment as A
from wafer import selfsup
from wafer.data import WM811K
from wafer.engine import set_seed
from wafer.models import to_input
from wafer.selfsup import V3

# K13.10 exact defect class proportions among the 6 defect types:
# 1:Scratch(25), 2:Loc(12), 3:Edge-Loc(12), 4:Center(9), 5:Donut(9), 6:Edge-Ring(8)
DEFECT_6_PROBS = torch.tensor([25.0, 12.0, 12.0, 9.0, 9.0, 8.0], dtype=torch.float32)

MODE_DEFAULTS = {
    "h1": dict(slug="hybrid_h1_grain_hn", lam_loc=0.0, lam_cls=0.0, use_h1=True, def_mode="k13_6", desc="NC-min + K13.10 Grain/BG/HN-Invariance"),
    "h2": dict(slug="hybrid_h2_grain_hn_loc", lam_loc=1.0, lam_cls=0.0, use_h1=True, def_mode="k13_6", desc="H1 + 12x12 BCE+Dice Residual Loc"),
    "h2_no_h1": dict(slug="hybrid_h2_loc_only", lam_loc=1.0, lam_cls=0.0, use_h1=False, def_mode="res3", desc="Pure NC-min + 12x12 BCE+Dice Residual Loc (No H1 Grain/BG/HN/6way)"),
    "h2_res3": dict(slug="hybrid_h2_res3", lam_loc=1.0, lam_cls=0.0, use_h1=True, def_mode="res3", desc="H2 with 6-way defect generator replaced by NC-min 3-way generic residuals"),
    "h3": dict(slug="hybrid_h3_full", lam_loc=1.0, lam_cls=0.5, use_h1=True, def_mode="k13_6", desc="H2 + 7-Way Synthetic Defect Cls"),
}


@torch.no_grad()
def _inject_6way_defects(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject K13.10's 6 grain-snapped synthetic defects onto x_clean (100% defect attempts).

    Returns:
        x_plus:      (B, 1, H, W) float in {0, 1, 2}
        y_syn:       (B,) long in {1..6} (0 if <4 pixels flipped, e.g. Near-full)
        actual_flip: (B, H, W) float binary mask of newly flipped pixels
        valid_twin:  (B,) bool, True iff >=4 pixels flipped
    """
    yy, xx, rr, theta = coords
    B, _, H, W = x_clean.shape
    device = x_clean.device

    y_syn = torch.multinomial(DEFECT_6_PROBS.to(device), num_samples=B, replacement=True) + 1  # 1..6
    raw_mask = torch.zeros((B, H, W), dtype=torch.float32, device=device)

    # --- 1: Scratch (curved & broken thin line) ---
    idx_s = (y_syn == 1).nonzero(as_tuple=True)[0]
    if len(idx_s) > 0:
        ns = len(idx_s)
        ang0 = torch.rand(ns, device=device) * (2.0 * math.pi)
        rad0 = torch.sqrt(torch.rand(ns, device=device)) * 0.78
        x0 = rad0 * torch.cos(ang0)
        y0 = rad0 * torch.sin(ang0)
        dir_ang = torch.rand(ns, device=device) * (2.0 * math.pi)
        length = 0.36 + torch.rand(ns, device=device) * 0.90
        x2 = (x0 + length * torch.cos(dir_ang)).clamp(-0.92, 0.92)
        y2 = (y0 + length * torch.sin(dir_ang)).clamp(-0.92, 0.92)
        bend = (torch.rand(ns, device=device) * 2.0 - 1.0) * 0.35
        xm = 0.5 * (x0 + x2) - bend * torch.sin(dir_ang)
        ym = 0.5 * (y0 + y2) + bend * torch.cos(dir_ang)

        t = torch.linspace(0.0, 1.0, 96, device=device).view(1, 96)
        om = 1.0 - t
        px = om * om * x0.view(ns, 1) + 2.0 * om * t * xm.view(ns, 1) + t * t * x2.view(ns, 1)
        py = om * om * y0.view(ns, 1) + 2.0 * om * t * ym.view(ns, 1) + t * t * y2.view(ns, 1)
        ix = ((px + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy = ((py + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)

        keep_prob = 0.55 + torch.rand(ns, 1, device=device) * 0.30
        keep_pts = torch.rand(ns, 96, device=device) < keep_prob
        gap_start = torch.randint(15, 70, (ns, 1), device=device)
        gap_len = torch.randint(5, 16, (ns, 1), device=device)
        t_idx = torch.arange(96, device=device).view(1, 96)
        has_gap = torch.rand(ns, 1, device=device) < 0.6
        keep_pts = keep_pts & (~(has_gap & (t_idx >= gap_start) & (t_idx < gap_start + gap_len)))

        s_mask = torch.zeros((ns, H, W), dtype=torch.float32, device=device)
        b_ar = torch.arange(ns, device=device).view(ns, 1).expand(ns, 96)
        s_mask[b_ar[keep_pts], iy[keep_pts], ix[keep_pts]] = 1.0
        raw_mask[idx_s] = s_mask

    # --- 2: Loc ---
    idx_l = (y_syn == 2).nonzero(as_tuple=True)[0]
    if len(idx_l) > 0:
        nl = len(idx_l)
        ang = torch.rand(nl, device=device) * (2.0 * math.pi)
        rad = 0.12 + torch.rand(nl, device=device) * 0.60
        cx = (rad * torch.cos(ang)).view(nl, 1, 1)
        cy = (rad * torch.sin(ang)).view(nl, 1, 1)
        rot_a = torch.rand(nl, device=device).view(nl, 1, 1) * math.pi
        sx = (0.10 + torch.rand(nl, device=device) * 0.20).view(nl, 1, 1)
        sy = (0.08 + torch.rand(nl, device=device) * 0.16).view(nl, 1, 1)
        dx, dy = xx.unsqueeze(0) - cx, yy.unsqueeze(0) - cy
        u = dx * torch.cos(rot_a) + dy * torch.sin(rot_a)
        v = -dx * torch.sin(rot_a) + dy * torch.cos(rot_a)
        ell = (u / sx) ** 2 + (v / sy) ** 2 <= 1.0
        fill = (0.35 + torch.rand(nl, device=device) * 0.40).view(nl, 1, 1)
        raw_mask[idx_l] = (ell & (torch.rand(nl, H, W, device=device) < fill)).float()

    # --- 3: Edge-Loc ---
    idx_el = (y_syn == 3).nonzero(as_tuple=True)[0]
    if len(idx_el) > 0:
        ne = len(idx_el)
        r_in = (0.72 + torch.rand(ne, device=device) * 0.14).view(ne, 1, 1)
        a_center = (torch.rand(ne, device=device) * 2.0 * math.pi - math.pi).view(ne, 1, 1)
        half_span = (0.22 + torch.rand(ne, device=device) * 0.60).view(ne, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        arc = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        fill = (0.35 + torch.rand(ne, device=device) * 0.40).view(ne, 1, 1)
        raw_mask[idx_el] = (arc & (torch.rand(ne, H, W, device=device) < fill)).float()

    # --- 4: Center ---
    idx_c = (y_syn == 4).nonzero(as_tuple=True)[0]
    if len(idx_c) > 0:
        nc = len(idx_c)
        cx = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        cy = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        r_max = (0.20 + torch.rand(nc, device=device) * 0.22).view(nc, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        fill = (0.35 + torch.rand(nc, device=device) * 0.40).view(nc, 1, 1)
        raw_mask[idx_c] = ((dist <= r_max) & (torch.rand(nc, H, W, device=device) < fill)).float()

    # --- 5: Donut ---
    idx_d = (y_syn == 5).nonzero(as_tuple=True)[0]
    if len(idx_d) > 0:
        nd = len(idx_d)
        cx = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        cy = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        r_in = (0.22 + torch.rand(nd, device=device) * 0.18).view(nd, 1, 1)
        r_w = (0.14 + torch.rand(nd, device=device) * 0.14).view(nd, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        ring = (dist >= r_in) & (dist <= r_in + r_w)
        fill = (0.35 + torch.rand(nd, device=device) * 0.40).view(nd, 1, 1)
        raw_mask[idx_d] = (ring & (torch.rand(nd, H, W, device=device) < fill)).float()

    # --- 6: Edge-Ring ---
    idx_er = (y_syn == 6).nonzero(as_tuple=True)[0]
    if len(idx_er) > 0:
        nr = len(idx_er)
        r_in = (0.78 + torch.rand(nr, device=device) * 0.12).view(nr, 1, 1)
        a_center = (torch.rand(nr, device=device) * 2.0 * math.pi - math.pi).view(nr, 1, 1)
        half_span = (2.15 + torch.rand(nr, device=device) * 1.05).view(nr, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        ring = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        fill = (0.35 + torch.rand(nr, device=device) * 0.40).view(nr, 1, 1)
        raw_mask[idx_er] = (ring & (torch.rand(nr, H, W, device=device) < fill)).float()

    snapped = snap_mask_to_grain(raw_mask, grain)
    base_pass = (x_clean[:, 0] > 0.5) & (x_clean[:, 0] < 1.5)
    actual_flip = snapped & base_pass
    x_plus = x_clean.clone()
    x_plus[:, 0][actual_flip] = 2.0

    n_flipped = actual_flip.sum(dim=(1, 2))
    valid_twin = n_flipped >= 4
    if (~valid_twin).any():
        y_syn = y_syn.clone()
        y_syn[~valid_twin] = 0
        actual_flip = actual_flip.clone()
        actual_flip[~valid_twin] = False

    return x_plus, y_syn, actual_flip.float(), valid_twin


@torch.no_grad()
def _inject_k13_10_hn(x_clean: torch.Tensor, grain: torch.Tensor, hn_prob: float = 0.60) -> torch.Tensor:
    """Inject K13.10 Hard-Negative Clean distractors (35% stubs, 35% specks, 30% scanline ticks) snapped to grain."""
    B, _, H, W = x_clean.shape
    device = x_clean.device
    x_hn = x_clean.clone()
    idx_hn = (torch.rand(B, device=device) < hn_prob).nonzero(as_tuple=True)[0]
    if len(idx_hn) == 0:
        return x_hn

    nh = len(idx_hn)
    hn_mask = torch.zeros((nh, H, W), dtype=torch.float32, device=device)
    u_hn = torch.rand(nh, device=device)
    is_stub = u_hn < 0.35
    is_speck = (u_hn >= 0.35) & (u_hn < 0.70)
    is_scan = u_hn >= 0.70

    # Micro-stubs (3-6px)
    idx_st = is_stub.nonzero(as_tuple=True)[0]
    if len(idx_st) > 0:
        nst = len(idx_st)
        t_s = torch.linspace(0.0, 1.0, 12, device=device).view(1, 1, 12)
        a0 = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nst, 2, 1, device=device)) * 0.78
        sx0, sy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        da = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        sl = 0.06 + torch.rand(nst, 2, 1, device=device) * 0.08
        px_s = (sx0 + sl * t_s * torch.cos(da)).clamp(-0.92, 0.92)
        py_s = (sy0 + sl * t_s * torch.sin(da)).clamp(-0.92, 0.92)
        ix_s = ((px_s + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_s = ((py_s + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        stub_on = torch.ones((nst, 2, 1), dtype=torch.bool, device=device)
        stub_on[:, 1, 0] = torch.rand(nst, device=device) < 0.5
        keep_s = stub_on & (torch.rand(nst, 2, 12, device=device) < 0.65)
        b_st = idx_st.view(nst, 1, 1).expand(nst, 2, 12)
        hn_mask[b_st[keep_s], iy_s[keep_s], ix_s[keep_s]] = 1.0

    # Scattered micro-specks + accidental 1px pairs
    idx_sp = is_speck.nonzero(as_tuple=True)[0]
    if len(idx_sp) > 0:
        nsp = len(idx_sp)
        max_sp = 8
        a_sp = torch.rand(nsp, max_sp, device=device) * (2.0 * math.pi)
        r_sp = torch.sqrt(torch.rand(nsp, max_sp, device=device)) * 0.85
        ix_sp = ((r_sp * torch.cos(a_sp) + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_sp = ((r_sp * torch.sin(a_sp) + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        n_each = torch.randint(4, max_sp + 1, (nsp, 1), device=device)
        sp_keep = torch.arange(max_sp, device=device).view(1, max_sp) < n_each
        b_sp = idx_sp.view(nsp, 1).expand(nsp, max_sp)
        hn_mask[b_sp[sp_keep], iy_sp[sp_keep], ix_sp[sp_keep]] = 1.0
        pair_m = sp_keep & (torch.rand(nsp, max_sp, device=device) < 0.5)
        dx_p = torch.randint(-1, 2, (nsp, max_sp), device=device)
        dy_p = torch.randint(-1, 2, (nsp, max_sp), device=device)
        hn_mask[
            b_sp[pair_m],
            (iy_sp[pair_m] + dy_p[pair_m]).clamp(0, H - 1),
            (ix_sp[pair_m] + dx_p[pair_m]).clamp(0, W - 1),
        ] = 1.0

    # Parallel short dashed scanline ticks (K13.10)
    idx_sc = is_scan.nonzero(as_tuple=True)[0]
    if len(idx_sc) > 0:
        nsc = len(idx_sc)
        max_ticks = 6
        n_ticks = torch.randint(3, max_ticks + 1, (nsc, 1, 1), device=device)
        tick_on = torch.arange(max_ticks, device=device).view(1, max_ticks, 1) < n_ticks
        shared_ang = torch.rand(nsc, 1, 1, device=device) * (2.0 * math.pi)
        ca, sa = torch.cos(shared_ang), torch.sin(shared_ang)
        a0 = torch.rand(nsc, max_ticks, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nsc, max_ticks, 1, device=device)) * 0.80
        cx0, cy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        t_sc = torch.linspace(-0.5, 0.5, 10, device=device).view(1, 1, 10)
        tl = 0.06 + torch.rand(nsc, max_ticks, 1, device=device) * 0.10
        px_sc = (cx0 + tl * t_sc * ca).clamp(-0.92, 0.92)
        py_sc = (cy0 + tl * t_sc * sa).clamp(-0.92, 0.92)
        ix_sc = ((px_sc + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_sc = ((py_sc + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        kp_sc = 0.40 + torch.rand(nsc, 1, 1, device=device) * 0.20
        keep_sc = tick_on & (torch.rand(nsc, max_ticks, 10, device=device) < kp_sc)
        b_sc = idx_sc.view(nsc, 1, 1).expand(nsc, max_ticks, 10)
        hn_mask[b_sc[keep_sc], iy_sc[keep_sc], ix_sc[keep_sc]] = 1.0

    snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
    pass_hn = (x_hn[idx_hn, 0] > 0.5) & (x_hn[idx_hn, 0] < 1.5)
    out_hn = x_hn[idx_hn]
    out_hn[:, 0][snapped_hn & pass_hn] = 2.0
    x_hn[idx_hn] = out_hn
    return x_hn


@torch.no_grad()
def make_hybrid_batch(
    x: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bg_noise_max: float = 0.04,
    hn_prob: float = 0.60,
    use_h1: bool = True,
    def_mode: str = "k13_6",
):
    """Build pixel-aligned (x_clean/x_hn, x_plus) + CMV 6x6 complementary views.

    When use_h1=False, reproduces pure NC-min inputs (no K13.10 bg noise, no HN distractors,
    no grain-snapped 6-way defect generator; uses inject_wafer_residual directly).
    When use_h1=True and def_mode='res3', keeps K13.10 grain/BG/HN distractors on x_hn
    while replacing the 6-way class-shaped generator with NC-min's 3-way generic residuals.
    """
    B = x.shape[0]
    device = x.device
    x_rot = A.hflip(A.rotate(x))
    if not use_h1:
        x_plus, m12_res = inject_wafer_residual(x_rot)
        v_c1_clean, v_c2_clean = _cmv_geom_pair(x_rot, cell=6)
        v_c1_plus, v_c2_plus = _cmv_geom_pair(x_plus, cell=6)
        v_all = to_input(torch.cat([x_rot, x_plus, v_c1_clean, v_c2_clean, v_c1_plus, v_c2_plus], dim=0))
        y_syn = torch.zeros(B, dtype=torch.long, device=device)
        valid_twin = m12_res.flatten(1).sum(dim=1) > 0.5
        return v_all, y_syn, m12_res.squeeze(1), valid_twin

    grain = estimate_die_grain(x_rot)
    if bg_noise_max > 0.0:
        x_clean = add_grain_matched_noise(x_rot, grain, torch.rand(B, device=device) * bg_noise_max)
    else:
        x_clean = x_rot.clone()

    x_hn = _inject_k13_10_hn(x_clean, grain, hn_prob=hn_prob)
    if def_mode == "res3":
        x_plus, m12_res_4d = inject_wafer_residual(x_clean)
        m12_res = m12_res_4d.squeeze(1)
        y_syn = torch.zeros(B, dtype=torch.long, device=device)
        valid_twin = m12_res.flatten(1).sum(dim=1) > 0.5
    else:
        x_plus, y_syn, actual_flip, valid_twin = _inject_6way_defects(x_clean, grain, coords)
        m12_res = (F.max_pool2d(actual_flip.unsqueeze(1), kernel_size=8, stride=8).squeeze(1) > 0.5).float()

    v_c1_clean, v_c2_clean = _cmv_geom_pair(x_clean, cell=6)
    v_c1_plus, v_c2_plus = _cmv_geom_pair(x_plus, cell=6)
    v_all = to_input(torch.cat([x_hn, x_plus, v_c1_clean, v_c2_clean, v_c1_plus, v_c2_plus], dim=0))
    return v_all, y_syn, m12_res, valid_twin


class HybridSSLHeads(nn.Module):
    """SSL-only heads: VICReg projector + optional 12x12 Conv3x3 loc_head + optional 7-way cls_head."""

    def __init__(self, feat_dim: int, c12: int, use_loc: bool, use_cls: bool):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )
        self.loc_head = (
            nn.Sequential(
                nn.Conv2d(c12, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, kernel_size=1),
            )
            if use_loc
            else None
        )
        self.cls_head = (
            nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 7),
            )
            if use_cls
            else None
        )


def _build_encoder(backbone: str, preset: str):
    if backbone == "resnet18":
        enc = _build_resnet18_encoder(num_classes=None)
        return enc, 512, 128
    spec = dict(TOURNEY_PRESETS[preset])
    spec["hier_head"] = False
    margs = types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24)
    enc = build_model_from_spec(spec, margs)
    return enc, enc.in_dim, 56


def compute_hybrid_loss(
    backbone: str,
    enc: nn.Module,
    heads: HybridSSLHeads,
    v_all: torch.Tensor,
    y_syn: torch.Tensor,
    m12_res: torch.Tensor,
    valid_twin: torch.Tensor,
    b_pair: int,
    temp: float,
    lam_loc: float,
    lam_cls: float,
    use_amp: bool,
    amp_dtype: torch.dtype,
):
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        feat_all, f12_all, v12_all = _forward_backbone_with_spatial(backbone, enc, v_all)
        u_all = heads.proj(feat_all).float()
        f12_hn, f12_plus = f12_all[:b_pair], f12_all[b_pair : 2 * b_pair]
        v12_hn = v12_all[:b_pair, 0]
        loc_logits = heads.loc_head(f12_plus - f12_hn).squeeze(1).float() if heads.loc_head is not None else None
        if heads.cls_head is not None:
            cls_hn = heads.cls_head(feat_all[:b_pair]).float()
            cls_plus = heads.cls_head(feat_all[b_pair : 2 * b_pair]).float()
        else:
            cls_hn = cls_plus = None

    # --- VICReg (NC-min) + 1-Term Twin Margin (x_hn vs x_plus) ---
    u_hn, u_plus, u_c1c, u_c2c, u_c1p, u_c2p = u_all.chunk(6, dim=0)
    u_cb = 0.5 * (u_c1c + u_c2c)
    u_pb = 0.5 * (u_c1p + u_c2p)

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

    loss_con = l_inv + l_var + 0.04 * l_cov + l_twin

    # --- Optional H2: Masked BCE + Dice 12x12 Residual Localization ---
    if lam_loc > 0.0 and loc_logits is not None:
        valid_m = (v12_hn > 0.5).float()
        bce_map = F.binary_cross_entropy_with_logits(loc_logits, m12_res, reduction="none")
        l_bce = (bce_map * valid_m).sum() / valid_m.sum().clamp_min(1.0)
        l_dice = _dice_loss_from_logits(loc_logits.masked_fill(valid_m < 0.5, -20.0), m12_res * valid_m)
        loss_loc = l_bce + l_dice
    else:
        loss_loc = torch.zeros((), device=v_all.device)

    # --- Optional H3: 7-Way Synthetic Classification (25% Clean+HN, 75% 6 Defects) ---
    if lam_cls > 0.0 and cls_hn is not None and cls_plus is not None:
        zeros = torch.zeros(b_pair, dtype=torch.long, device=v_all.device)
        l_cls_hn = F.cross_entropy(cls_hn, zeros)
        l_cls_pos = F.cross_entropy(cls_plus[valid_twin], y_syn[valid_twin]) if valid_twin.any() else l_cls_hn * 0.0
        loss_cls = 0.25 * l_cls_hn + 0.75 * l_cls_pos
    else:
        loss_cls = torch.zeros((), device=v_all.device)

    loss = loss_con + lam_loc * loss_loc + lam_cls * loss_cls

    with torch.no_grad():
        ah1 = (pos_1 > (z_hn * z_pb).sum(dim=1)).float().mean()
        ah2 = (pos_2 > (z_plus * z_cb).sum(dim=1)).float().mean()
        acc_hard = float(0.5 * (ah1 + ah2))
        cls_acc = 0.0
        if cls_hn is not None and valid_twin.any():
            c0 = (cls_hn.argmax(dim=1) == 0).float().mean()
            cp = (cls_plus[valid_twin].argmax(dim=1) == y_syn[valid_twin]).float().mean()
            cls_acc = float(0.25 * c0 + 0.75 * cp)
    return loss, {
        "loss": float(loss.item()),
        "con": float(loss_con.item()),
        "inv": float(l_inv.item()),
        "var": float(l_var.item()),
        "twin": float(l_twin.item()),
        "loc": float(loss_loc.item()),
        "cls": float(loss_cls.item()),
        "acc_hard": acc_hard,
        "cls_acc": cls_acc,
    }


def pretrain_hybrid(
    backbone: str,
    preset: str,
    ds: WM811K,
    sub: np.ndarray,
    args,
    lam_loc: float,
    lam_cls: float,
    use_h1: bool,
    def_mode: str,
    device: torch.device,
    out_ckpt: str,
) -> dict:
    set_seed(args.seed)
    enc, feat_dim, c12 = _build_encoder(backbone, preset)
    enc = enc.to(device)
    heads = HybridSSLHeads(feat_dim, c12, use_loc=(lam_loc > 0.0), use_cls=(lam_cls > 0.0)).to(device)

    params = list(enc.parameters()) + list(heads.parameters())
    opt = torch.optim.AdamW(params, lr=args.ssl_lr, weight_decay=args.ssl_wd)
    b_pair = args.batch_size
    steps = max(1, len(sub) // (2 * b_pair))  # 390 steps at 100K, B_pair=128 (exact parity with NC-min)
    total_steps = max(1, steps * args.ssl_epochs)
    sched = _make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device) if use_amp else torch.float32
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_path = out_ckpt + ".ckpt"
    start_ep = 1
    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        enc.load_state_dict(ck["enc"])
        heads.load_state_dict(ck["heads"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler.is_enabled() and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        print(f"--- Resuming {args.mode} from ep {start_ep}/{args.ssl_epochs} ---", flush=True)

    coords = _get_grid_coords(ds.size, device)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(sub)
    cursor = 0
    for _ in range((start_ep - 1) * steps):
        if cursor + b_pair > len(perm):
            perm = rng.permutation(sub)
            cursor = 0
        cursor += b_pair

    label = "resnet18" if backbone == "resnet18" else preset
    print(
        f"=== Hybrid SSL [{args.mode}] {label} (params={sum(p.numel() for p in enc.parameters()):,}, "
        f"dim={feat_dim}, ep={args.ssl_epochs}, B_pair={b_pair}, steps={steps}, "
        f"use_h1={use_h1}, def_mode={def_mode}, lam_loc={lam_loc:g}, lam_cls={lam_cls:g}, dtype={str(amp_dtype).split('.')[-1]}) ===",
        flush=True,
    )

    last_stats = {}
    for ep in range(start_ep, args.ssl_epochs + 1):
        enc.train()
        heads.train()
        t0 = time.time()
        acc = {k: 0.0 for k in ("loss", "con", "inv", "var", "twin", "loc", "cls", "acc_hard", "cls_acc")}

        for s in range(steps):
            if cursor + b_pair > len(perm):
                perm = rng.permutation(sub)
                cursor = 0
            batch_idx = np.sort(perm[cursor : cursor + b_pair])
            cursor += b_pair

            x = ds.fetch(batch_idx, device)
            v_all, y_syn, m12_res, valid_twin = make_hybrid_batch(
                x, coords, bg_noise_max=args.bg_noise_max, hn_prob=args.hn_prob, use_h1=use_h1, def_mode=def_mode
            )
            loss, st = compute_hybrid_loss(
                backbone, enc, heads, v_all, y_syn, m12_res, valid_twin,
                b_pair, args.temp, lam_loc, lam_cls, use_amp, amp_dtype,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s}: {st}")

            opt.zero_grad(set_to_none=True)
            _step_optim(opt, sched, scaler, params, loss, args.grad_clip)
            for k in acc:
                acc[k] += st[k]

        dt = time.time() - t0
        last_stats = {k: round(v / steps, 4) for k, v in acc.items()}
        last_stats["epoch"] = ep
        last_stats["sec"] = round(dt, 1)
        print(
            f"[{args.mode} {label}] ep {ep:02d}/{args.ssl_epochs} loss={last_stats['loss']:.4f} "
            f"(con={last_stats['con']:.4f} twin={last_stats['twin']:.4f} loc={last_stats['loc']:.4f} "
            f"cls={last_stats['cls']:.4f}) ah={last_stats['acc_hard']:.3f} cls_acc={last_stats['cls_acc']:.3f} {dt:.1f}s",
            flush=True,
        )

        os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
        tmp_ck = ckpt_path + ".tmp"
        torch.save(
            {
                "epoch": ep,
                "enc": enc.state_dict(),
                "heads": heads.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "stats": last_stats,
            },
            tmp_ck,
        )
        os.replace(tmp_ck, ckpt_path)

    enc_sd = {k: v.cpu() for k, v in enc.state_dict().items()}
    tmp_out = out_ckpt + ".tmp"
    torch.save(enc_sd, tmp_out)
    os.replace(tmp_out, out_ckpt)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"--- Saved hybrid encoder -> {out_ckpt} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats


def run_smoke_test(args, device: torch.device) -> None:
    print(f"=== Hybrid SSL Smoke Test (device={device}) ===", flush=True)
    set_seed(args.seed)
    B, H, W = 16, 96, 96
    coords = _get_grid_coords(H, device)
    _, _, rr, _ = coords
    disk = rr <= 0.95
    x = torch.zeros((B, 1, H, W), dtype=torch.float32, device=device)
    x[:, 0, disk] = 1.0
    x[(torch.rand(B, 1, H, W, device=device) < 0.06) & disk.view(1, 1, H, W)] = 2.0

    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device) if use_amp else torch.float32

    for bb, preset in [("spwnet", args.preset), ("resnet18", args.preset)]:
        for mode in ("h1", "h2", "h2_no_h1", "h2_res3", "h3"):
            cfg = MODE_DEFAULTS[mode]
            enc, feat_dim, c12 = _build_encoder(bb, preset)
            enc = enc.to(device)
            heads = HybridSSLHeads(feat_dim, c12, use_loc=(cfg["lam_loc"] > 0), use_cls=(cfg["lam_cls"] > 0)).to(device)
            v_all, y_syn, m12_res, valid_twin = make_hybrid_batch(x, coords, args.bg_noise_max, args.hn_prob, use_h1=cfg["use_h1"], def_mode=cfg["def_mode"])
            # Verify no injection outside wafer
            x_hn_raw = v_all[:B, 0]
            x_pl_raw = v_all[B : 2 * B, 0]
            assert (x_pl_raw[x_hn_raw < 0.25] > 0.25).sum().item() == 0, "Defect leaked outside wafer!"
            loss, st = compute_hybrid_loss(
                bb, enc, heads, v_all, y_syn, m12_res, valid_twin,
                B, args.temp, cfg["lam_loc"], cfg["lam_cls"], use_amp, amp_dtype,
            )
            assert torch.isfinite(loss), f"Non-finite loss in {bb}/{mode}: {st}"
            loss.backward()
            g_norm = sum(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
            assert g_norm > 0.0, f"Zero encoder grad in {bb}/{mode}!"
            # Verify clean state_dict load into fresh FT model
            if bb == "resnet18":
                ft_m = _build_resnet18_encoder(num_classes=9)
                bb_sd = {k: v for k, v in enc.state_dict().items() if not k.startswith("fc.")}
                miss, unexp = ft_m.load_state_dict(bb_sd, strict=False)
                assert len(unexp) == 0 and set(miss) == {"fc.weight", "fc.bias"}
            else:
                spec = dict(TOURNEY_PRESETS[preset])
                spec["hier_head"] = False
                ft_m = build_model_from_spec(spec, types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24))
                bb_sd = {k: v for k, v in enc.state_dict().items() if not k.startswith("head.")}
                miss, unexp = ft_m.load_state_dict(bb_sd, strict=False)
                assert len(unexp) == 0 and all(k.startswith("head.") for k in miss)
            print(f"[smoke {bb:8s}/{mode}] loss={st['loss']:.4f} ah={st['acc_hard']:.3f} g_norm={g_norm:.3f} compat=OK", flush=True)
    print("=== All Hybrid SSL smoke checks PASSED ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid NC-min x K13.10 SSL + Frozen Probe + Exact ver3 FT")
    p.add_argument("--mode", choices=["h1", "h2", "h2_no_h1", "h2_res3", "h3"], default="h1")
    p.add_argument("--backbone", choices=["spwnet", "resnet18"], default="spwnet")
    p.add_argument("--preset", default="topo_min_avg_nof12", choices=list(TOURNEY_PRESETS))
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--enc_seed", type=int, default=None, help="Seed for SSL encoder (defaults to --seed)")
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--ssl_wd", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--bg_noise_max", type=float, default=0.04)
    p.add_argument("--hn_prob", type=float, default=0.60)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--lam_loc", type=float, default=None)
    p.add_argument("--lam_cls", type=float, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if args.smoke_test:
        run_smoke_test(args, device)
        return

    cfg = MODE_DEFAULTS[args.mode]
    lam_loc = cfg["lam_loc"] if args.lam_loc is None else args.lam_loc
    lam_cls = cfg["lam_cls"] if args.lam_cls is None else args.lam_cls
    use_h1 = cfg["use_h1"]
    def_mode = cfg["def_mode"]
    slug = args.tag or cfg["slug"]

    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, args.seed)

    enc_seed = args.seed if args.enc_seed is None else args.enc_seed
    sub_path = os.path.join(args.cache, "ver3", "ssl_subset_random.npy") if enc_seed == 0 else os.path.join(
        args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{enc_seed}", "ssl_subset_random.npy"
    )
    if os.path.exists(sub_path):
        sub = np.load(sub_path)
    else:
        sub, _ = selfsup.select_subset(ds, V3["r0"], V3["n_sub"], enc_seed)
        os.makedirs(os.path.dirname(sub_path), exist_ok=True)
        np.save(sub_path, sub)

    dies_path = _resolve_dies_path(args.cache, args.dies)
    dies_all = np.load(dies_path)[:, 2] if dies_path else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None

    if args.backbone == "resnet18":
        enc_path = os.path.join(
            args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{enc_seed}",
            f"{slug}_resnet18_e{args.ssl_epochs}.pt",
        )
        default_out = os.path.join(REPO_ROOT, "results", f"{slug}_resnet18_p{args.frac:g}_s{args.seed}_eval.json")
        run_name = f"resnet18_{slug}"
    else:
        enc_path = os.path.join(
            args.cache, "ver3", "runs", "spwnet_v2", "p0.05", f"seed{enc_seed}",
            f"spwnet_v2_{args.preset}_{slug}_e{args.ssl_epochs}.pt",
        )
        default_out = os.path.join(REPO_ROOT, "results", f"{slug}_{args.preset}_p{args.frac:g}_s{args.seed}_eval.json")
        run_name = f"{args.preset}_{slug}"

    out_json = args.out or default_out
    out_dir = os.path.dirname(os.path.abspath(out_json))

    t_start = time.time()
    ssl_stats = {}
    if not os.path.exists(enc_path):
        ssl_stats = pretrain_hybrid(args.backbone, args.preset, ds, sub, args, lam_loc, lam_cls, use_h1, def_mode, device, enc_path)
    else:
        print(f"=== Reusing existing SSL encoder: {enc_path} ===", flush=True)

    if args.backbone == "resnet18":
        frozen = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch="resnet18", tag=slug)
        geometry = evaluate_encoder_geometry(enc_path, ds, device, arch="resnet18", tag=slug)
    else:
        frozen, geometry = evaluate_spwnet_frozen_and_geometry(args.preset, enc_path, ds, lab_idx, device)

    ft_res = run_ver3_ft_one(
        name=run_name,
        backbone=args.backbone,
        preset=args.preset if args.backbone == "spwnet" else None,
        enc_ckpt=enc_path,
        ds=ds,
        lab_idx=lab_idx,
        dies_val=dies_val,
        dies_test=dies_test,
        device=device,
        out_dir=out_dir,
        epochs=args.ft_epochs,
        batch_size=256,
        lr=1e-3,
        wd=3e-4,
        seed=args.seed,
    )

    os.makedirs(out_dir, exist_ok=True)
    summary = {
        "mode": args.mode,
        "slug": slug,
        "desc": cfg["desc"],
        "backbone": args.backbone,
        "preset": "resnet18" if args.backbone == "resnet18" else args.preset,
        "ft_recipe": "exact_ver3_simclr_ft",
        "frac": args.frac,
        "seed": args.seed,
        "enc_seed": enc_seed,
        "ssl_epochs": args.ssl_epochs,
        "ft_epochs": args.ft_epochs,
        "use_h1": use_h1,
        "def_mode": def_mode,
        "lam_loc": lam_loc,
        "lam_cls": lam_cls,
        "bg_noise_max": args.bg_noise_max if use_h1 else 0.0,
        "hn_prob": args.hn_prob if use_h1 else 0.0,
        "enc_ckpt": enc_path,
        "ssl_stats": ssl_stats,
        "frozen": frozen,
        "geometry": geometry,
        "ver3_ft": ft_res,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved -> {out_json} (total {summary['elapsed_min']} min) ===", flush=True)


if __name__ == "__main__":
    main()
