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
    _mild_wafer_noise,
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
DEFECT_6_SB_PROBS = torch.tensor([40.0, 12.0, 12.0, 9.0, 9.0, 8.0], dtype=torch.float32)

MODE_DEFAULTS = {
    "h1": dict(slug="hybrid_h1_grain_hn", lam_loc=0.0, lam_cls=0.0, use_h1=True, def_mode="k13_6", desc="NC-min + K13.10 Grain/BG/HN-Invariance"),
    "h2": dict(slug="hybrid_h2_grain_hn_loc", lam_loc=1.0, lam_cls=0.0, use_h1=True, def_mode="k13_6", desc="H1 + 12x12 BCE+Dice Residual Loc"),
    "h2_no_h1": dict(slug="hybrid_h2_loc_only", lam_loc=1.0, lam_cls=0.0, use_h1=False, def_mode="res3", desc="Pure NC-min + 12x12 BCE+Dice Residual Loc (No H1 Grain/BG/HN/6way)"),
    "h2_res3": dict(slug="hybrid_h2_res3", lam_loc=1.0, lam_cls=0.0, use_h1=True, def_mode="res3", desc="H2 with 6-way defect generator replaced by NC-min 3-way generic residuals"),
    "h3": dict(slug="hybrid_h3_full", lam_loc=1.0, lam_cls=0.5, use_h1=True, def_mode="k13_6", desc="H2 + 7-Way Synthetic Defect Cls"),
    "symtwin_rzp": dict(
        slug="symtwin_rzp", lam_loc=0.0, lam_cls=0.0, use_h1=True, def_mode="k13_6",
        hn_mode="linear_sym", hn_prob=0.80, use_cmv=False, attach_rzp=True,
        desc="SymTwin-RZP (Symmetric Linear HN + VICReg Twin + Shared RadialZonePool2d)",
    ),
}

RZP_BACKBONE_MAP = {
    "wmr131k": "wmr131k_rzp",
    "resnet18": "resnet18_s16_zpool_b128",
    "resnet18_s16": "resnet18_s16_zpool_b128",
}


@torch.no_grad()
def _inject_6way_defects(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    scratch_boost: bool = False,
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

    probs = DEFECT_6_SB_PROBS if scratch_boost else DEFECT_6_PROBS
    y_syn = torch.multinomial(probs.to(device), num_samples=B, replacement=True) + 1  # 1..6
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
def _inject_6way_defects_v2(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Realistic 6-way defect generator (M3): sparse/chord/ribbon Scratch + soft Gaussian-falloff 2D defects."""
    yy, xx, rr, theta = coords
    B, _, H, W = x_clean.shape
    device = x_clean.device

    y_syn = torch.multinomial(DEFECT_6_PROBS.to(device), num_samples=B, replacement=True) + 1  # 1..6
    raw_mask = torch.zeros((B, H, W), dtype=torch.float32, device=device)

    # --- 1: Scratch (broader sparsity [0.34..0.86], rim/chord starts, curvature, 35% parallel ribbon track) ---
    idx_s = (y_syn == 1).nonzero(as_tuple=True)[0]
    if len(idx_s) > 0:
        ns = len(idx_s)
        ang0 = torch.rand(ns, device=device) * (2.0 * math.pi)
        rad0 = torch.sqrt(torch.rand(ns, device=device)) * 0.88
        x0 = rad0 * torch.cos(ang0)
        y0 = rad0 * torch.sin(ang0)
        dir_ang = torch.rand(ns, device=device) * (2.0 * math.pi)
        length = 0.28 + torch.rand(ns, device=device) * 0.98
        x2 = (x0 + length * torch.cos(dir_ang)).clamp(-0.94, 0.94)
        y2 = (y0 + length * torch.sin(dir_ang)).clamp(-0.94, 0.94)
        bend = (torch.rand(ns, device=device) * 2.0 - 1.0) * 0.48
        xm = 0.5 * (x0 + x2) - bend * torch.sin(dir_ang)
        ym = 0.5 * (y0 + y2) + bend * torch.cos(dir_ang)

        t = torch.linspace(0.0, 1.0, 96, device=device).view(1, 96)
        om = 1.0 - t
        px = om * om * x0.view(ns, 1) + 2.0 * om * t * xm.view(ns, 1) + t * t * x2.view(ns, 1)
        py = om * om * y0.view(ns, 1) + 2.0 * om * t * ym.view(ns, 1) + t * t * y2.view(ns, 1)
        ix = ((px + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy = ((py + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)

        keep_prob = 0.34 + torch.rand(ns, 1, device=device) * 0.52
        keep_pts = torch.rand(ns, 96, device=device) < keep_prob
        gap_start = torch.randint(15, 70, (ns, 1), device=device)
        gap_len = torch.randint(5, 15, (ns, 1), device=device)
        t_idx = torch.arange(96, device=device).view(1, 96)
        has_gap = torch.rand(ns, 1, device=device) < 0.55
        no_gap_zone = ~(has_gap & (t_idx >= gap_start) & (t_idx < gap_start + gap_len))
        keep_pts = keep_pts & no_gap_zone

        s_mask = torch.zeros((ns, H, W), dtype=torch.float32, device=device)
        b_ar = torch.arange(ns, device=device).view(ns, 1).expand(ns, 96)
        s_mask[b_ar[keep_pts], iy[keep_pts], ix[keep_pts]] = 1.0

        # Optional 1-die offset parallel ribbon track on 35% of scratches (targets S->Loc)
        has_rib = torch.rand(ns, 1, device=device) < 0.35
        off_sign = torch.where(torch.rand(ns, 1, device=device) < 0.5, -1.0, 1.0)
        off_mag = (grain[idx_s].float().view(ns, 1) + 0.35) * (2.0 / max(W - 1, 1)) * off_sign
        px2 = (px - off_mag * torch.sin(dir_ang).view(ns, 1)).clamp(-0.95, 0.95)
        py2 = (py + off_mag * torch.cos(dir_ang).view(ns, 1)).clamp(-0.95, 0.95)
        ix2 = ((px2 + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy2 = ((py2 + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        keep_rib = has_rib & no_gap_zone & (torch.rand(ns, 96, device=device) < (0.42 * keep_prob))
        s_mask[b_ar[keep_rib], iy2[keep_rib], ix2[keep_rib]] = 1.0
        raw_mask[idx_s] = s_mask

    # --- 2: Loc (soft elliptical Gaussian falloff + 30% nearby satellite lobe) ---
    idx_l = (y_syn == 2).nonzero(as_tuple=True)[0]
    if len(idx_l) > 0:
        nl = len(idx_l)
        ang = torch.rand(nl, device=device) * (2.0 * math.pi)
        rad = 0.12 + torch.rand(nl, device=device) * 0.58
        cx = (rad * torch.cos(ang)).view(nl, 1, 1)
        cy = (rad * torch.sin(ang)).view(nl, 1, 1)
        rot_a = torch.rand(nl, device=device).view(nl, 1, 1) * math.pi
        sx = (0.10 + torch.rand(nl, device=device) * 0.19).view(nl, 1, 1)
        sy = (0.08 + torch.rand(nl, device=device) * 0.15).view(nl, 1, 1)
        dx, dy = xx.unsqueeze(0) - cx, yy.unsqueeze(0) - cy
        u = dx * torch.cos(rot_a) + dy * torch.sin(rot_a)
        v = -dx * torch.sin(rot_a) + dy * torch.cos(rot_a)
        d2 = (u / sx) ** 2 + (v / sy) ** 2
        peak = (0.48 + torch.rand(nl, device=device) * 0.42).view(nl, 1, 1)
        prob = peak * torch.exp(-1.15 * d2) * (d2 <= 1.75).float()

        has2 = (torch.rand(nl, device=device) < 0.30).view(nl, 1, 1).float()
        ang2 = ang + (torch.rand(nl, device=device) * 1.2 - 0.6)
        rad2 = (rad + (torch.rand(nl, device=device) * 0.22 - 0.11)).clamp(0.08, 0.74)
        dx2 = xx.unsqueeze(0) - (rad2 * torch.cos(ang2)).view(nl, 1, 1)
        dy2 = yy.unsqueeze(0) - (rad2 * torch.sin(ang2)).view(nl, 1, 1)
        r2 = (0.07 + torch.rand(nl, device=device) * 0.09).view(nl, 1, 1)
        d2_b = (dx2 / r2) ** 2 + (dy2 / r2) ** 2
        prob2 = has2 * peak * 0.85 * torch.exp(-1.20 * d2_b) * (d2_b <= 1.65).float()
        raw_mask[idx_l] = (torch.rand(nl, H, W, device=device) < torch.maximum(prob, prob2)).float()

    # --- 3: Edge-Loc (soft rim-inward & angular Gaussian falloff) ---
    idx_el = (y_syn == 3).nonzero(as_tuple=True)[0]
    if len(idx_el) > 0:
        ne = len(idx_el)
        depth = (0.14 + torch.rand(ne, device=device) * 0.17).view(ne, 1, 1)
        a_center = (torch.rand(ne, device=device) * 2.0 * math.pi - math.pi).view(ne, 1, 1)
        half_span = (0.22 + torch.rand(ne, device=device) * 0.58).view(ne, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        r_norm = (1.0 - rr.unsqueeze(0)).clamp_min(0.0) / depth
        a_norm = d_ang / half_span
        d2_el = 0.85 * (r_norm ** 2) + 0.85 * (a_norm ** 2)
        peak = (0.48 + torch.rand(ne, device=device) * 0.42).view(ne, 1, 1)
        prob = peak * torch.exp(-1.0 * d2_el) * ((r_norm <= 1.45) & (a_norm <= 1.35)).float()
        raw_mask[idx_el] = (torch.rand(ne, H, W, device=device) < prob).float()

    # --- 4: Center (soft radial Gaussian falloff) ---
    idx_c = (y_syn == 4).nonzero(as_tuple=True)[0]
    if len(idx_c) > 0:
        nc = len(idx_c)
        cx = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        cy = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        r_max = (0.19 + torch.rand(nc, device=device) * 0.21).view(nc, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        d2_c = (dist / r_max) ** 2
        peak = (0.48 + torch.rand(nc, device=device) * 0.42).view(nc, 1, 1)
        prob = peak * torch.exp(-1.15 * d2_c) * (d2_c <= 1.65).float()
        raw_mask[idx_c] = (torch.rand(nc, H, W, device=device) < prob).float()

    # --- 5: Donut (soft radial Gaussian ring + mild angular modulation) ---
    idx_d = (y_syn == 5).nonzero(as_tuple=True)[0]
    if len(idx_d) > 0:
        nd = len(idx_d)
        cx = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        cy = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        r_in = (0.22 + torch.rand(nd, device=device) * 0.18).view(nd, 1, 1)
        r_w = (0.14 + torch.rand(nd, device=device) * 0.14).view(nd, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        r_mid = r_in + 0.5 * r_w
        sig_r = (0.42 * r_w).clamp_min(0.04)
        rad_prof = torch.exp(-0.5 * ((dist - r_mid) / sig_r) ** 2) * ((dist - r_mid).abs() <= 1.6 * r_w).float()
        ang_0 = (torch.rand(nd, device=device) * 2.0 * math.pi - math.pi).view(nd, 1, 1)
        asym = (torch.rand(nd, device=device) * 0.35).view(nd, 1, 1)
        ang_mod = 1.0 - asym * 0.5 * (1.0 + torch.cos(theta.unsqueeze(0) - ang_0))
        peak = (0.50 + torch.rand(nd, device=device) * 0.42).view(nd, 1, 1)
        prob = peak * rad_prof * ang_mod
        raw_mask[idx_d] = (torch.rand(nd, H, W, device=device) < prob).float()

    # --- 6: Edge-Ring (soft bevel decay) ---
    idx_er = (y_syn == 6).nonzero(as_tuple=True)[0]
    if len(idx_er) > 0:
        nr = len(idx_er)
        r_in = (0.78 + torch.rand(nr, device=device) * 0.12).view(nr, 1, 1)
        a_center = (torch.rand(nr, device=device) * 2.0 * math.pi - math.pi).view(nr, 1, 1)
        half_span = (2.15 + torch.rand(nr, device=device) * 1.05).view(nr, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        w_er = (1.0 - r_in).clamp_min(0.06)
        r_norm = (1.0 - rr.unsqueeze(0)).clamp_min(0.0) / w_er
        peak = (0.50 + torch.rand(nr, device=device) * 0.42).view(nr, 1, 1)
        prob = peak * torch.exp(-0.85 * (r_norm ** 2)) * ((rr.unsqueeze(0) >= r_in - 0.03) & (d_ang <= half_span)).float()
        raw_mask[idx_er] = (torch.rand(nr, H, W, device=device) < prob).float()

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
def _inject_die_v2_hn(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    hn_prob: float = 0.75,
) -> torch.Tensor:
    """Die-scaled & physical wafer artifact Hard-Negatives (M2):
      - 25% die-scaled short stubs (2..4 dies on g=1,2,3)
      - 30% compact isotropic mini-smudges (4..8 coarse dies, non-elongated, strictly < Loc size)
      - 25% outer-bevel sparse rim chatter (r >= 0.88, narrow arc)
      - 20% die-scaled parallel scanline ticks + scattered pairs
    """
    yy, xx, rr, theta = coords
    B, _, H, W = x_clean.shape
    device = x_clean.device
    x_hn = x_clean.clone()
    idx_hn = (torch.rand(B, device=device) < hn_prob).nonzero(as_tuple=True)[0]
    if len(idx_hn) == 0:
        return x_hn

    nh = len(idx_hn)
    g_sub = grain[idx_hn].float()
    g_mult = 1.0 + 0.45 * (g_sub - 1.0)  # 1.0 (g=1), 1.45 (g=2), 1.90 (g=3)
    hn_mask = torch.zeros((nh, H, W), dtype=torch.float32, device=device)
    u_hn = torch.rand(nh, device=device)

    is_stub = u_hn < 0.25
    is_smudge = (u_hn >= 0.25) & (u_hn < 0.55)
    is_rim = (u_hn >= 0.55) & (u_hn < 0.80)
    is_scan = u_hn >= 0.80

    # 1) Die-scaled short stubs (2..4 dies)
    idx_st = is_stub.nonzero(as_tuple=True)[0]
    if len(idx_st) > 0:
        nst = len(idx_st)
        gm = g_mult[idx_st].view(nst, 1, 1)
        t_s = torch.linspace(0.0, 1.0, 14, device=device).view(1, 1, 14)
        a0 = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nst, 2, 1, device=device)) * 0.82
        sx0, sy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        da = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        sl = (0.055 + torch.rand(nst, 2, 1, device=device) * 0.065) * gm
        px_s = (sx0 + sl * t_s * torch.cos(da)).clamp(-0.93, 0.93)
        py_s = (sy0 + sl * t_s * torch.sin(da)).clamp(-0.93, 0.93)
        ix_s = ((px_s + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_s = ((py_s + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        stub_on = torch.ones((nst, 2, 1), dtype=torch.bool, device=device)
        stub_on[:, 1, 0] = torch.rand(nst, device=device) < 0.55
        keep_s = stub_on & (torch.rand(nst, 2, 14, device=device) < 0.65)
        b_st = idx_st.view(nst, 1, 1).expand(nst, 2, 14)
        hn_mask[b_st[keep_s], iy_s[keep_s], ix_s[keep_s]] = 1.0

    # 2) Compact isotropic mini-smudges (targets g=2,3 amorphous mini-clumps misclassified as Scratch)
    idx_sm = is_smudge.nonzero(as_tuple=True)[0]
    if len(idx_sm) > 0:
        nsm = len(idx_sm)
        gm = g_mult[idx_sm].view(nsm, 1, 1)
        sm_map = torch.zeros((nsm, H, W), dtype=torch.bool, device=device)
        for k_lobe in range(2):
            active = (torch.ones(nsm, device=device) > 0) if k_lobe == 0 else (torch.rand(nsm, device=device) < 0.45)
            ang = torch.rand(nsm, device=device) * (2.0 * math.pi)
            rad = torch.sqrt(torch.rand(nsm, device=device)) * 0.82
            cx = (rad * torch.cos(ang)).view(nsm, 1, 1)
            cy = (rad * torch.sin(ang)).view(nsm, 1, 1)
            rx = (0.030 + torch.rand(nsm, device=device) * 0.026).view(nsm, 1, 1) * gm
            ry = rx * (0.82 + torch.rand(nsm, device=device) * 0.36).view(nsm, 1, 1)
            d2 = ((xx.unsqueeze(0) - cx) / rx) ** 2 + ((yy.unsqueeze(0) - cy) / ry) ** 2
            fill = (0.42 + torch.rand(nsm, device=device) * 0.33).view(nsm, 1, 1)
            lobe = active.view(nsm, 1, 1) & (d2 <= 1.0) & (torch.rand(nsm, H, W, device=device) < fill)
            sm_map = sm_map | lobe
        hn_mask[idx_sm] = sm_map.float()

    # 3) Sparse outer-bevel rim chatter (r >= 0.88, narrow span)
    idx_rm = is_rim.nonzero(as_tuple=True)[0]
    if len(idx_rm) > 0:
        nrm = len(idx_rm)
        r_in = (0.88 + torch.rand(nrm, device=device) * 0.05).view(nrm, 1, 1)
        a_c = (torch.rand(nrm, device=device) * 2.0 * math.pi - math.pi).view(nrm, 1, 1)
        h_sp = (0.14 + torch.rand(nrm, device=device) * 0.24).view(nrm, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_c), torch.cos(theta.unsqueeze(0) - a_c)).abs()
        fill = (0.25 + torch.rand(nrm, device=device) * 0.25).view(nrm, 1, 1)
        rim_m = (rr.unsqueeze(0) >= r_in) & (d_ang <= h_sp) & (torch.rand(nrm, H, W, device=device) < fill)
        hn_mask[idx_rm] = rim_m.float()

    # 4) Die-scaled parallel scanline ticks + scattered pairs
    idx_sc = is_scan.nonzero(as_tuple=True)[0]
    if len(idx_sc) > 0:
        nsc = len(idx_sc)
        gm = g_mult[idx_sc].view(nsc, 1, 1)
        max_ticks = 5
        n_ticks = torch.randint(3, max_ticks + 1, (nsc, 1, 1), device=device)
        tick_on = torch.arange(max_ticks, device=device).view(1, max_ticks, 1) < n_ticks
        shared_ang = torch.rand(nsc, 1, 1, device=device) * (2.0 * math.pi)
        ca, sa = torch.cos(shared_ang), torch.sin(shared_ang)
        a0 = torch.rand(nsc, max_ticks, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nsc, max_ticks, 1, device=device)) * 0.80
        cx0, cy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        t_sc = torch.linspace(-0.5, 0.5, 12, device=device).view(1, 1, 12)
        tl = (0.055 + torch.rand(nsc, max_ticks, 1, device=device) * 0.075) * gm
        px_sc = (cx0 + tl * t_sc * ca).clamp(-0.93, 0.93)
        py_sc = (cy0 + tl * t_sc * sa).clamp(-0.93, 0.93)
        ix_sc = ((px_sc + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_sc = ((py_sc + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        kp_sc = 0.40 + torch.rand(nsc, 1, 1, device=device) * 0.20
        keep_sc = tick_on & (torch.rand(nsc, max_ticks, 12, device=device) < kp_sc)
        b_sc = idx_sc.view(nsc, 1, 1).expand(nsc, max_ticks, 12)
        hn_mask[b_sc[keep_sc], iy_sc[keep_sc], ix_sc[keep_sc]] = 1.0

    snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
    pass_hn = (x_hn[idx_hn, 0] > 0.5) & (x_hn[idx_hn, 0] < 1.5)
    out_hn = x_hn[idx_hn]
    out_hn[:, 0][snapped_hn & pass_hn] = 2.0
    x_hn[idx_hn] = out_hn
    return x_hn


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
def _inject_linear_sym_hn(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    hn_prob: float = 0.80,
) -> torch.Tensor:
    """Symmetric die-scaled 1D/0D linear-clutter Hard-Negatives (M6):
      - 30% die-scaled short stubs (2..3 dies on g=1,2,3)
      - 30% die-scaled sparse collinear isolated dots (3..4 single dies separated by >=3..6 die gaps along a chord)
      - 25% die-scaled parallel dashed scanline ticks
      - 15% ultra-sparse 360-deg rim speckles (2..5.5% uniform scatter, zero localized Edge-Loc arcs, zero 2D blobs)
    """
    _, _, rr, _ = coords
    B, _, H, W = x_clean.shape
    device = x_clean.device
    x_hn = x_clean.clone()
    idx_hn = (torch.rand(B, device=device) < hn_prob).nonzero(as_tuple=True)[0]
    if len(idx_hn) == 0:
        return x_hn

    nh = len(idx_hn)
    g_sub = grain[idx_hn].float()
    g_mult = 1.0 + 0.40 * (g_sub - 1.0)  # 1.0 (g=1), 1.40 (g=2), 1.80 (g=3)
    hn_mask = torch.zeros((nh, H, W), dtype=torch.float32, device=device)
    u_hn = torch.rand(nh, device=device)

    is_stub = u_hn < 0.30
    is_coll = (u_hn >= 0.30) & (u_hn < 0.60)
    is_scan = (u_hn >= 0.60) & (u_hn < 0.85)
    is_rim = u_hn >= 0.85

    # 1) Die-scaled short micro-stubs (2..3 dies)
    idx_st = is_stub.nonzero(as_tuple=True)[0]
    if len(idx_st) > 0:
        nst = len(idx_st)
        gm = g_mult[idx_st].view(nst, 1, 1)
        t_s = torch.linspace(0.0, 1.0, 12, device=device).view(1, 1, 12)
        a0 = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nst, 2, 1, device=device)) * 0.80
        sx0, sy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        da = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
        sl = (0.050 + torch.rand(nst, 2, 1, device=device) * 0.060) * gm
        px_s = (sx0 + sl * t_s * torch.cos(da)).clamp(-0.92, 0.92)
        py_s = (sy0 + sl * t_s * torch.sin(da)).clamp(-0.92, 0.92)
        ix_s = ((px_s + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_s = ((py_s + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        stub_on = torch.ones((nst, 2, 1), dtype=torch.bool, device=device)
        stub_on[:, 1, 0] = torch.rand(nst, device=device) < 0.50
        keep_s = stub_on & (torch.rand(nst, 2, 12, device=device) < 0.62)
        b_st = idx_st.view(nst, 1, 1).expand(nst, 2, 12)
        hn_mask[b_st[keep_s], iy_s[keep_s], ix_s[keep_s]] = 1.0

    # 2) Die-scaled sparse collinear isolated dots (3..4 single dies separated by wide gaps along 1..2 chords)
    idx_cl = is_coll.nonzero(as_tuple=True)[0]
    if len(idx_cl) > 0:
        ncl = len(idx_cl)
        die_step = g_sub[idx_cl].view(ncl, 1, 1) * (2.0 / max(W - 1, 1))
        a_m = torch.rand(ncl, 2, 1, device=device) * (2.0 * math.pi)
        r_m = torch.sqrt(torch.rand(ncl, 2, 1, device=device)) * 0.55
        mx, my = r_m * torch.cos(a_m), r_m * torch.sin(a_m)
        phi = torch.rand(ncl, 2, 1, device=device) * (2.0 * math.pi)
        cl_len = 0.42 + torch.rand(ncl, 2, 1, device=device) * 0.52
        # 4 stratified well-separated intervals in [-0.46, 0.46] so adjacent dots never touch
        centers = torch.tensor([-0.39, -0.13, 0.13, 0.39], device=device).view(1, 1, 4)
        t_pts = centers + (torch.rand(ncl, 2, 4, device=device) - 0.5) * 0.10
        lat_j = (torch.rand(ncl, 2, 4, device=device) - 0.5) * 1.4 * die_step
        px_c = (mx + cl_len * t_pts * torch.cos(phi) - lat_j * torch.sin(phi)).clamp(-0.92, 0.92)
        py_c = (my + cl_len * t_pts * torch.sin(phi) + lat_j * torch.cos(phi)).clamp(-0.92, 0.92)
        ix_c = ((px_c + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_c = ((py_c + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        chord_on = torch.ones((ncl, 2, 1), dtype=torch.bool, device=device)
        chord_on[:, 1, 0] = torch.rand(ncl, device=device) < 0.35
        keep_c = chord_on & (torch.rand(ncl, 2, 4, device=device) < 0.85)
        b_cl = idx_cl.view(ncl, 1, 1).expand(ncl, 2, 4)
        hn_mask[b_cl[keep_c], iy_c[keep_c], ix_c[keep_c]] = 1.0

    # 3) Die-scaled parallel short dashed scanline ticks
    idx_sc = is_scan.nonzero(as_tuple=True)[0]
    if len(idx_sc) > 0:
        nsc = len(idx_sc)
        gm = g_mult[idx_sc].view(nsc, 1, 1)
        max_ticks = 5
        n_ticks = torch.randint(3, max_ticks + 1, (nsc, 1, 1), device=device)
        tick_on = torch.arange(max_ticks, device=device).view(1, max_ticks, 1) < n_ticks
        shared_ang = torch.rand(nsc, 1, 1, device=device) * (2.0 * math.pi)
        ca, sa = torch.cos(shared_ang), torch.sin(shared_ang)
        a0 = torch.rand(nsc, max_ticks, 1, device=device) * (2.0 * math.pi)
        r0 = torch.sqrt(torch.rand(nsc, max_ticks, 1, device=device)) * 0.80
        cx0, cy0 = r0 * torch.cos(a0), r0 * torch.sin(a0)
        t_sc = torch.linspace(-0.5, 0.5, 11, device=device).view(1, 1, 11)
        tl = (0.055 + torch.rand(nsc, max_ticks, 1, device=device) * 0.070) * gm
        px_sc = (cx0 + tl * t_sc * ca).clamp(-0.92, 0.92)
        py_sc = (cy0 + tl * t_sc * sa).clamp(-0.92, 0.92)
        ix_sc = ((px_sc + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy_sc = ((py_sc + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
        kp_sc = 0.40 + torch.rand(nsc, 1, 1, device=device) * 0.18
        keep_sc = tick_on & (torch.rand(nsc, max_ticks, 11, device=device) < kp_sc)
        b_sc = idx_sc.view(nsc, 1, 1).expand(nsc, max_ticks, 11)
        hn_mask[b_sc[keep_sc], iy_sc[keep_sc], ix_sc[keep_sc]] = 1.0

    # 4) Ultra-sparse full-circle 360-deg rim speckles (2..5.5%, never a localized Edge-Loc arc)
    idx_rm = is_rim.nonzero(as_tuple=True)[0]
    if len(idx_rm) > 0:
        nrm = len(idx_rm)
        r_rim = (0.78 + torch.rand(nrm, device=device) * 0.12).view(nrm, 1, 1)
        p_rim = (0.020 + torch.rand(nrm, device=device) * 0.035).view(nrm, 1, 1)
        rim_noise = (rr.unsqueeze(0) >= r_rim) & (torch.rand(nrm, H, W, device=device) < p_rim)
        hn_mask[idx_rm] = rim_noise.float()

    snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
    pass_hn = (x_hn[idx_hn, 0] > 0.5) & (x_hn[idx_hn, 0] < 1.5)
    out_hn = x_hn[idx_hn]
    out_hn[:, 0][snapped_hn & pass_hn] = 2.0
    x_hn[idx_hn] = out_hn
    return x_hn


@torch.no_grad()
def _inject_compact_grain_defects(
    x_clean: torch.Tensor,
    grain: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Low-area grain-snapped defect spectrum (M7):
      - 45% crisp 1-die-thin Scratch (high linear focus, keeps S->n low)
      - 35% compact localized cluster (center / interior Loc / rim Edge-Loc, capped area so |corr(PC1,fr)| stays low)
      - 20% thin ring/arc (Donut / bevel Edge-Ring, thin radial width dr=0.04..0.10 so no 800px fail-count shortcut)
    """
    yy, xx, rr, theta = coords
    B, _, H, W = x_clean.shape
    device = x_clean.device

    probs = torch.tensor([45.0, 22.0, 13.0, 10.0, 10.0], dtype=torch.float32, device=device)
    y_syn = torch.multinomial(probs, num_samples=B, replacement=True) + 1  # 1..5
    raw_mask = torch.zeros((B, H, W), dtype=torch.float32, device=device)

    # 1: Crisp Scratch (45%)
    idx_s = (y_syn == 1).nonzero(as_tuple=True)[0]
    if len(idx_s) > 0:
        ns = len(idx_s)
        ang0 = torch.rand(ns, device=device) * (2.0 * math.pi)
        rad0 = torch.sqrt(torch.rand(ns, device=device)) * 0.80
        x0, y0 = rad0 * torch.cos(ang0), rad0 * torch.sin(ang0)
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
        keep_prob = 0.56 + torch.rand(ns, 1, device=device) * 0.30
        keep_pts = torch.rand(ns, 96, device=device) < keep_prob
        gap_start = torch.randint(15, 70, (ns, 1), device=device)
        gap_len = torch.randint(5, 15, (ns, 1), device=device)
        t_idx = torch.arange(96, device=device).view(1, 96)
        has_gap = torch.rand(ns, 1, device=device) < 0.55
        keep_pts = keep_pts & (~(has_gap & (t_idx >= gap_start) & (t_idx < gap_start + gap_len)))
        s_mask = torch.zeros((ns, H, W), dtype=torch.float32, device=device)
        b_ar = torch.arange(ns, device=device).view(ns, 1).expand(ns, 96)
        s_mask[b_ar[keep_pts], iy[keep_pts], ix[keep_pts]] = 1.0
        raw_mask[idx_s] = s_mask

    # 2: Compact interior/center Loc cluster (22%)
    idx_l = (y_syn == 2).nonzero(as_tuple=True)[0]
    if len(idx_l) > 0:
        nl = len(idx_l)
        ang = torch.rand(nl, device=device) * (2.0 * math.pi)
        rad = torch.where(torch.rand(nl, device=device) < 0.25, torch.rand(nl, device=device) * 0.12, 0.12 + torch.rand(nl, device=device) * 0.58)
        cx, cy = (rad * torch.cos(ang)).view(nl, 1, 1), (rad * torch.sin(ang)).view(nl, 1, 1)
        rot_a = torch.rand(nl, device=device).view(nl, 1, 1) * math.pi
        sx = (0.08 + torch.rand(nl, device=device) * 0.13).view(nl, 1, 1)
        sy = (0.06 + torch.rand(nl, device=device) * 0.11).view(nl, 1, 1)
        dx, dy = xx.unsqueeze(0) - cx, yy.unsqueeze(0) - cy
        u = dx * torch.cos(rot_a) + dy * torch.sin(rot_a)
        v = -dx * torch.sin(rot_a) + dy * torch.cos(rot_a)
        ell = (u / sx) ** 2 + (v / sy) ** 2 <= 1.0
        fill = (0.35 + torch.rand(nl, device=device) * 0.35).view(nl, 1, 1)
        raw_mask[idx_l] = (ell & (torch.rand(nl, H, W, device=device) < fill)).float()

    # 3: Compact Edge-Loc arc (13%)
    idx_el = (y_syn == 3).nonzero(as_tuple=True)[0]
    if len(idx_el) > 0:
        ne = len(idx_el)
        r_in = (0.76 + torch.rand(ne, device=device) * 0.12).view(ne, 1, 1)
        a_center = (torch.rand(ne, device=device) * 2.0 * math.pi - math.pi).view(ne, 1, 1)
        half_span = (0.18 + torch.rand(ne, device=device) * 0.40).view(ne, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        arc = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        fill = (0.35 + torch.rand(ne, device=device) * 0.35).view(ne, 1, 1)
        raw_mask[idx_el] = (arc & (torch.rand(ne, H, W, device=device) < fill)).float()

    # 4: Thin Donut ring (10%)
    idx_d = (y_syn == 4).nonzero(as_tuple=True)[0]
    if len(idx_d) > 0:
        nd = len(idx_d)
        cx = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        cy = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        r_in = (0.22 + torch.rand(nd, device=device) * 0.20).view(nd, 1, 1)
        r_w = (0.07 + torch.rand(nd, device=device) * 0.08).view(nd, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        ring = (dist >= r_in) & (dist <= r_in + r_w)
        fill = (0.35 + torch.rand(nd, device=device) * 0.35).view(nd, 1, 1)
        raw_mask[idx_d] = (ring & (torch.rand(nd, H, W, device=device) < fill)).float()

    # 5: Thin Edge-Ring (10%)
    idx_er = (y_syn == 5).nonzero(as_tuple=True)[0]
    if len(idx_er) > 0:
        nr = len(idx_er)
        r_in = (0.83 + torch.rand(nr, device=device) * 0.08).view(nr, 1, 1)
        a_center = (torch.rand(nr, device=device) * 2.0 * math.pi - math.pi).view(nr, 1, 1)
        half_span = (1.80 + torch.rand(nr, device=device) * 1.34).view(nr, 1, 1)
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        ring = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        fill = (0.35 + torch.rand(nr, device=device) * 0.35).view(nr, 1, 1)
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
def _unmasked_geom_view(x: torch.Tensor) -> torch.Tensor:
    """Unmasked counterpart of _cmv_geom_pair: exact shift=0, scale=1.0, mild noise, independent flip+rotate (0% grid mask)."""
    return A.hflip(A.rotate(_mild_wafer_noise(x, p_min=0.002, p_max=0.012)))


@torch.no_grad()
def _apply_count_matched_csr_hn(
    x_hn: torch.Tensor,
    x_clean: torch.Tensor,
    actual_flip: torch.Tensor,
    grain: torch.Tensor,
    apply_prob: float = 0.85,
    max_budget: float = 96.0,
) -> torch.Tensor:
    """Pad x_hn with grain-snapped i.i.d. CSR dies so added fail-pixel count matches actual_flip (up to max_budget)."""
    B, _, H, W = x_hn.shape
    device = x_hn.device
    n_pos = actual_flip.sum(dim=(1, 2)).float()
    n_cur = ((x_hn[:, 0] > 1.5) & (x_clean[:, 0] < 1.5)).sum(dim=(1, 2)).float()
    do_cm = (torch.rand(B, device=device) < apply_prob).float()
    target = n_pos.clamp(min=8.0, max=max_budget)
    deficit = ((target - n_cur).clamp_min(0.0) * do_cm).round().long()  # (B,)
    if int(deficit.max().item()) <= 0:
        return x_hn

    u = torch.rand((B, 1, H, W), device=device)
    u2 = F.interpolate(F.max_pool2d(u, kernel_size=2, stride=2), size=(H, W), mode="nearest")
    u3 = F.interpolate(F.max_pool2d(u, kernel_size=3, stride=3), size=(H, W), mode="nearest")
    g_view = grain.view(B, 1, 1, 1)
    score = torch.where(g_view == 3, u3, torch.where(g_view == 2, u2, u)).squeeze(1)
    # Add tiny jitter 1e-5 so ties inside a g x g block stay contiguous in argsort
    score = score + torch.rand((B, H, W), device=device) * 1e-5
    avail = (x_hn[:, 0] > 0.5) & (x_hn[:, 0] < 1.5)
    score = torch.where(avail, score, torch.full_like(score, 2.0))

    flat_score = score.view(B, H * W)
    order = flat_score.argsort(dim=1)
    ranks = torch.empty_like(order)
    ar = torch.arange(H * W, device=device).unsqueeze(0).expand(B, H * W)
    ranks.scatter_(1, order, ar)
    pick = (ranks < deficit.view(B, 1)) & avail.view(B, H * W)

    out = x_hn.clone()
    out[:, 0][pick.view(B, H, W)] = 2.0
    return out


@torch.no_grad()
def make_hybrid_batch(
    x: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bg_noise_max: float = 0.04,
    hn_prob: float = 0.60,
    use_h1: bool = True,
    def_mode: str = "k13_6",
    use_grain: bool = True,
    use_cmv: bool = True,
    two_view_cd: bool = False,
    hn_mode: str = "k13_10",
    nested_hn: bool = False,
    count_match_hn: bool = False,
):
    """Build pixel-aligned (x_clean/x_hn, x_plus) + optional CMV 6x6 / unmasked / 2-view batch."""
    B = x.shape[0]
    device = x.device
    x_rot = A.hflip(A.rotate(x))
    if not use_h1:
        x_plus, m12_res = inject_wafer_residual(x_rot)
        if two_view_cd:
            v_all = to_input(torch.cat([x_rot, x_plus], dim=0))
        elif use_cmv:
            v_c1_clean, v_c2_clean = _cmv_geom_pair(x_rot, cell=6)
            v_c1_plus, v_c2_plus = _cmv_geom_pair(x_plus, cell=6)
            v_all = to_input(torch.cat([x_rot, x_plus, v_c1_clean, v_c2_clean, v_c1_plus, v_c2_plus], dim=0))
        else:
            v_clean = _unmasked_geom_view(x_rot)
            v_plus = _unmasked_geom_view(x_plus)
            v_all = to_input(torch.cat([x_rot, x_plus, v_clean, v_plus], dim=0))
        y_syn = torch.zeros(B, dtype=torch.long, device=device)
        valid_twin = m12_res.flatten(1).sum(dim=1) > 0.5
        return v_all, y_syn, m12_res.squeeze(1), valid_twin

    grain = estimate_die_grain(x_rot) if use_grain else torch.ones(B, dtype=torch.long, device=device)
    if bg_noise_max > 0.0:
        x_clean = add_grain_matched_noise(x_rot, grain, torch.rand(B, device=device) * bg_noise_max)
    else:
        x_clean = x_rot.clone()

    if hn_prob > 0.0:
        if hn_mode == "die_v2":
            x_hn = _inject_die_v2_hn(x_clean, grain, coords, hn_prob=hn_prob)
        elif hn_mode in ("linear_sym", "linear_x1"):
            x_hn = _inject_linear_sym_hn(x_clean, grain, coords, hn_prob=hn_prob)
        else:
            x_hn = _inject_k13_10_hn(x_clean, grain, hn_prob=hn_prob)
    else:
        x_hn = x_clean.clone()

    if def_mode == "res3":
        x_def_clean, m12_res_4d = inject_wafer_residual(x_clean)
        m12_res = m12_res_4d.squeeze(1)
        y_syn = torch.zeros(B, dtype=torch.long, device=device)
        valid_twin = m12_res.flatten(1).sum(dim=1) > 0.5
        x_plus = torch.maximum(x_hn, x_def_clean) if nested_hn else x_def_clean
    elif def_mode in ("k13_6_v2", "compact_g"):
        inj_fn = _inject_compact_grain_defects if def_mode == "compact_g" else _inject_6way_defects_v2
        x_def_clean, y_syn, actual_flip, valid_twin = inj_fn(x_clean, grain, coords)
        if nested_hn:
            x_plus = torch.maximum(x_hn, x_def_clean)
            actual_flip = ((x_plus[:, 0] > 1.5) & (x_hn[:, 0] < 1.5)).float()
            valid_twin = actual_flip.sum(dim=(1, 2)) >= 4
            if (~valid_twin).any():
                y_syn = y_syn.clone()
                y_syn[~valid_twin] = 0
                actual_flip = actual_flip.clone()
                actual_flip[~valid_twin] = 0.0
        else:
            x_plus = x_def_clean
        m12_res = (F.max_pool2d(actual_flip.unsqueeze(1), kernel_size=8, stride=8).squeeze(1) > 0.5).float()
    else:
        x_def_clean, y_syn, actual_flip, valid_twin = _inject_6way_defects(
            x_clean, grain, coords, scratch_boost=(def_mode == "k13_6_sb")
        )
        if nested_hn:
            x_plus = torch.maximum(x_hn, x_def_clean)
            actual_flip = ((x_plus[:, 0] > 1.5) & (x_hn[:, 0] < 1.5)).float()
            valid_twin = actual_flip.sum(dim=(1, 2)) >= 4
            if (~valid_twin).any():
                y_syn = y_syn.clone()
                y_syn[~valid_twin] = 0
                actual_flip = actual_flip.clone()
                actual_flip[~valid_twin] = 0.0
        else:
            x_plus = x_def_clean
        m12_res = (F.max_pool2d(actual_flip.unsqueeze(1), kernel_size=8, stride=8).squeeze(1) > 0.5).float()

    if count_match_hn and not nested_hn:
        x_hn = _apply_count_matched_csr_hn(x_hn, x_clean, actual_flip, grain)

    x_plus_view_src = x_def_clean if nested_hn else x_plus
    if hn_mode == "linear_sym" and hn_prob > 0.0:
        x_clean_v2 = add_grain_matched_noise(x_clean, grain, 0.002 + torch.rand(B, device=device) * 0.010)
        x_clean_view_src = _inject_linear_sym_hn(x_clean_v2, grain, coords, hn_prob=hn_prob)
    else:
        x_clean_view_src = x_clean
    if two_view_cd:
        v_all = to_input(torch.cat([x_hn, x_plus], dim=0))
    elif use_cmv:
        v_c1_clean, v_c2_clean = _cmv_geom_pair(x_clean_view_src, cell=6)
        v_c1_plus, v_c2_plus = _cmv_geom_pair(x_plus_view_src, cell=6)
        v_all = to_input(torch.cat([x_hn, x_plus, v_c1_clean, v_c2_clean, v_c1_plus, v_c2_plus], dim=0))
    else:
        if hn_mode == "linear_sym" and hn_prob > 0.0:
            v_clean = A.hflip(A.rotate(x_clean_view_src))
        else:
            v_clean = _unmasked_geom_view(x_clean_view_src)
        v_plus = _unmasked_geom_view(x_plus_view_src)
        v_all = to_input(torch.cat([x_hn, x_plus, v_clean, v_plus], dim=0))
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
    if backbone.startswith(("resnet18", "wmr131k")):
        enc = _build_resnet18_encoder(num_classes=None, arch=backbone)
        dim_map = {
            "resnet18": (512, 128),
            "resnet18_zpool": (512, 128),
            "resnet18_zpool_b128": (128, 128),
            "resnet18_zpool_b256": (256, 128),
            "resnet18_l3": (256, 128),
            "resnet18_s16": (512, 128),
            "resnet18_l3_zpool": (256, 128),
            "resnet18_l3_zpool_b128": (128, 128),
            "resnet18_ms": (768, 128),
            "resnet18_ms_zpool": (768, 128),
            "resnet18_s16_zpool": (512, 128),
            "resnet18_s16_zpool_b128": (128, 128),
            "resnet18_s16_zpool_b256": (256, 128),
            "wmr131k": (72, 56),
            "wmr131k_rzp": (36, 56),
        }
        feat_dim, c12 = dim_map[backbone]
        return enc, feat_dim, c12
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
    use_cmv: bool = True,
    two_view_cd: bool = False,
    lam_vicreg: float = 1.0,
    lam_twin: float = 1.0,
    cross_twin: bool = False,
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
    if two_view_cd:
        u_hn, u_plus = u_all.chunk(2, dim=0)
        l_inv = torch.zeros((), device=v_all.device)
        l_var = torch.zeros((), device=v_all.device)
        l_cov = torch.zeros((), device=v_all.device)
        z_hn = F.normalize(u_hn, dim=1, eps=1e-6)
        z_plus = F.normalize(u_plus, dim=1, eps=1e-6)
        neg_base = (z_hn * z_plus).sum(dim=1)
        twin_vec = F.softplus(neg_base / temp)
        l_twin = twin_vec[valid_twin].mean() if valid_twin.any() else twin_vec.mean() * 0.0
        pos_1 = pos_2 = None
    else:
        if use_cmv:
            u_hn, u_plus, u_c1c, u_c2c, u_c1p, u_c2p = u_all.chunk(6, dim=0)
            u_cb = 0.5 * (u_c1c + u_c2c)
            u_pb = 0.5 * (u_c1p + u_c2p)
        else:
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
        if cross_twin:
            neg_cross = 0.5 * ((z_hn * z_pb).sum(dim=1) + (z_plus * z_cb).sum(dim=1))
            t1 = F.softplus((neg_cross - pos_1) / temp)
            t2 = F.softplus((neg_cross - pos_2) / temp)
            tb = F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp)
            twin_vec = (t1 + t2 + tb) / 3.0
        else:
            twin_vec = F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp)
        l_twin = twin_vec[valid_twin].mean() if valid_twin.any() else twin_vec.mean() * 0.0

    loss_con = lam_vicreg * (l_inv + l_var + 0.04 * l_cov) + lam_twin * l_twin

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
        if two_view_cd:
            acc_hard = float((neg_base < 0.0).float().mean().item())
        else:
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

    use_grain = not args.no_grain
    use_cmv = (not args.no_cmv) and (not args.two_view_cd)
    two_view_cd = args.two_view_cd
    lam_vicreg = 0.0 if two_view_cd else args.lam_vicreg
    lam_twin = args.lam_twin

    hn_mode = args.hn_mode
    nested_hn = args.nested_hn
    count_match_hn = args.count_match_hn
    cross_twin = args.cross_twin

    label = backbone if backbone.startswith(("resnet18", "wmr131k")) else preset
    print(
        f"=== Hybrid SSL [{args.mode}] {label} (params={sum(p.numel() for p in enc.parameters()):,}, "
        f"dim={feat_dim}, ep={args.ssl_epochs}, B_pair={b_pair}, steps={steps}, "
        f"use_h1={use_h1}, def_mode={def_mode}, hn_mode={hn_mode}, nested={nested_hn}, cm_hn={count_match_hn}, xtwin={cross_twin}, "
        f"grain={use_grain}, cmv={use_cmv}, 2v_cd={two_view_cd}, "
        f"lam_vic={lam_vicreg:g}, lam_twin={lam_twin:g}, lam_loc={lam_loc:g}, lam_cls={lam_cls:g}, "
        f"hn_prob={args.hn_prob:g}, dtype={str(amp_dtype).split('.')[-1]}) ===",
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
                x, coords, bg_noise_max=args.bg_noise_max, hn_prob=args.hn_prob,
                use_h1=use_h1, def_mode=def_mode, use_grain=use_grain, use_cmv=use_cmv,
                two_view_cd=two_view_cd, hn_mode=hn_mode, nested_hn=nested_hn,
                count_match_hn=count_match_hn,
            )
            loss, st = compute_hybrid_loss(
                backbone, enc, heads, v_all, y_syn, m12_res, valid_twin,
                b_pair, args.temp, lam_loc, lam_cls, use_amp, amp_dtype,
                use_cmv=use_cmv, two_view_cd=two_view_cd, lam_vicreg=lam_vicreg, lam_twin=lam_twin,
                cross_twin=cross_twin,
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
    # Also smoke-test Part 2 ablation switches on resnet18 (no_grain, no_cmv, two_view_cd, lam_twin=0)
    for sw_name, sw_kw in [
        ("p2_no_grain", dict(use_grain=False, use_cmv=True, two_view_cd=False, lam_vicreg=1.0, lam_twin=1.0)),
        ("p2_noA_nocmv", dict(use_grain=False, use_cmv=False, two_view_cd=False, lam_vicreg=1.0, lam_twin=1.0)),
        ("p2_noAB_2vcd", dict(use_grain=False, use_cmv=False, two_view_cd=True, lam_vicreg=0.0, lam_twin=1.0)),
        ("p2_noC_notwin", dict(use_grain=False, use_cmv=True, two_view_cd=False, lam_vicreg=1.0, lam_twin=0.0)),
    ]:
        enc, feat_dim, c12 = _build_encoder("resnet18", args.preset)
        enc = enc.to(device)
        heads = HybridSSLHeads(feat_dim, c12, use_loc=True, use_cls=False).to(device)
        v_all, y_syn, m12_res, valid_twin = make_hybrid_batch(
            x, coords, args.bg_noise_max, hn_prob=0.0, use_h1=True, def_mode="k13_6",
            use_grain=sw_kw["use_grain"], use_cmv=sw_kw["use_cmv"], two_view_cd=sw_kw["two_view_cd"],
        )
        loss, st = compute_hybrid_loss(
            "resnet18", enc, heads, v_all, y_syn, m12_res, valid_twin,
            B, args.temp, 1.0, 0.0, use_amp, amp_dtype,
            use_cmv=sw_kw["use_cmv"], two_view_cd=sw_kw["two_view_cd"],
            lam_vicreg=sw_kw["lam_vicreg"], lam_twin=sw_kw["lam_twin"],
        )
        assert torch.isfinite(loss), f"Non-finite loss in {sw_name}: {st}"
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"Zero encoder grad in {sw_name}!"
        print(f"[smoke resnet18/{sw_name}] loss={st['loss']:.4f} ah={st['acc_hard']:.3f} g_norm={g_norm:.3f} OK", flush=True)
    for m_name, m_kw in [
        ("m1_nested", dict(def_mode="k13_6", hn_mode="k13_10", nested_hn=True)),
        ("m2_die_hn", dict(def_mode="k13_6", hn_mode="die_v2", nested_hn=False)),
        ("m3_def_v2", dict(def_mode="k13_6_v2", hn_mode="k13_10", nested_hn=False, count_match_hn=False)),
        ("m4_cm_hn", dict(def_mode="k13_6", hn_mode="k13_10", nested_hn=False, count_match_hn=True)),
        ("m6_lin_sym", dict(def_mode="k13_6", hn_mode="linear_sym", nested_hn=False, count_match_hn=False, cross_twin=False)),
        ("m8_sb_linsym", dict(def_mode="k13_6_sb", hn_mode="linear_sym", nested_hn=False, count_match_hn=False, cross_twin=True)),
        ("m7_compact_xtwin", dict(def_mode="compact_g", hn_mode="linear_sym", nested_hn=False, count_match_hn=False, cross_twin=True)),
        ("m_combo", dict(def_mode="k13_6_v2", hn_mode="die_v2", nested_hn=True, count_match_hn=False)),
    ]:
        enc, feat_dim, c12 = _build_encoder("resnet18", args.preset)
        enc = enc.to(device)
        heads = HybridSSLHeads(feat_dim, c12, use_loc=False, use_cls=False).to(device)
        v_all, y_syn, m12_res, valid_twin = make_hybrid_batch(
            x, coords, args.bg_noise_max, hn_prob=0.75, use_h1=True,
            def_mode=m_kw["def_mode"], use_grain=True, use_cmv=False, two_view_cd=False,
            hn_mode=m_kw["hn_mode"], nested_hn=m_kw["nested_hn"], count_match_hn=m_kw.get("count_match_hn", False),
        )
        x_hn_raw = v_all[:B, 0]
        x_pl_raw = v_all[B : 2 * B, 0]
        assert (x_pl_raw[x_hn_raw < 0.25] > 0.25).sum().item() == 0, "Leaked outside wafer!"
        loss, st = compute_hybrid_loss(
            "resnet18", enc, heads, v_all, y_syn, m12_res, valid_twin,
            B, args.temp, 0.0, 0.0, use_amp, amp_dtype,
            use_cmv=False, two_view_cd=False, lam_vicreg=1.0, lam_twin=1.0,
            cross_twin=m_kw.get("cross_twin", False),
        )
        assert torch.isfinite(loss), f"Non-finite loss in {m_name}: {st}"
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"Zero grad in {m_name}!"
        print(f"[smoke resnet18/{m_name}] loss={st['loss']:.4f} ah={st['acc_hard']:.3f} g_norm={g_norm:.3f} OK", flush=True)
    for r_bb, exp_dim in [("resnet18_l3", 256), ("resnet18_ms", 768), ("resnet18_s16", 512), ("resnet18_zpool_b128", 128), ("wmr131k", 72), ("wmr131k_rzp", 36)]:
        enc, feat_dim, c12 = _build_encoder(r_bb, args.preset)
        assert feat_dim == exp_dim
        enc = enc.to(device)
        heads = HybridSSLHeads(feat_dim, c12, use_loc=False, use_cls=False).to(device)
        v_all, y_syn, m12_res, valid_twin = make_hybrid_batch(
            x, coords, args.bg_noise_max, hn_prob=0.80, use_h1=True,
            def_mode="k13_6", use_grain=True, use_cmv=False, two_view_cd=False, hn_mode="linear_sym",
        )
        loss, st = compute_hybrid_loss(
            r_bb, enc, heads, v_all, y_syn, m12_res, valid_twin,
            B, args.temp, 0.0, 0.0, use_amp, amp_dtype,
            use_cmv=False, two_view_cd=False, lam_vicreg=1.0, lam_twin=1.0,
        )
        assert torch.isfinite(loss), f"Non-finite loss in {r_bb}: {st}"
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"Zero grad in {r_bb}!"
        ft_m = _build_resnet18_encoder(num_classes=9, arch=r_bb).to(device)
        bb_sd = {k: v for k, v in enc.state_dict().items() if not k.startswith("fc.")}
        miss, unexp = ft_m.load_state_dict(bb_sd, strict=False)
        assert len(unexp) == 0 and set(miss) == {"fc.weight", "fc.bias"}
        out_emb = enc(to_input(x))
        assert out_emb.shape == (B, exp_dim), f"Bad emb shape {out_emb.shape}"
        out_cls = ft_m(to_input(x))
        assert out_cls.shape == (B, 9), f"Bad cls shape {out_cls.shape}"
        if r_bb == "resnet18_s16":
            with torch.no_grad():
                h_chk = enc.layer4(enc.layer3(enc.layer2(enc.layer1(enc.maxpool(enc.relu(enc.bn1(enc.conv1(to_input(x)))))))))
                assert h_chk.shape == (B, 512, 6, 6), f"Bad s16 layer4 shape {h_chk.shape}"
        print(f"[smoke {r_bb:11s}/m6] params={sum(p.numel() for p in enc.parameters()):,} dim={exp_dim} loss={st['loss']:.4f} compat=OK", flush=True)
    print("=== All Hybrid SSL smoke checks PASSED ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Hybrid NC-min x K13.10 SSL + Frozen Probe + Exact ver3 FT")
    p.add_argument("--mode", choices=["h1", "h2", "h2_no_h1", "h2_res3", "h3", "symtwin_rzp"], default="h1")
    p.add_argument(
        "--backbone",
        choices=["spwnet", "wmr131k", "wmr131k_rzp", "resnet18", "resnet18_zpool", "resnet18_zpool_b128", "resnet18_zpool_b256", "resnet18_l3", "resnet18_s16", "resnet18_l3_zpool", "resnet18_l3_zpool_b128", "resnet18_ms", "resnet18_ms_zpool", "resnet18_s16_zpool", "resnet18_s16_zpool_b128", "resnet18_s16_zpool_b256"],
        default="spwnet",
    )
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
    p.add_argument("--lam_vicreg", type=float, default=1.0)
    p.add_argument("--lam_twin", type=float, default=1.0)
    p.add_argument("--lam_loc", type=float, default=None)
    p.add_argument("--lam_cls", type=float, default=None)
    p.add_argument("--no_grain", action="store_true", help="Disable die-grain estimation (fix g=1)")
    p.add_argument("--no_cmv", action="store_true", help="Disable 6x6 CMV grid masking (use 4 unmasked rot/flip views)")
    p.add_argument("--two_view_cd", action="store_true", help="2-view pure C+D mode (disable both CMV A and VICReg B)")
    p.add_argument("--def_mode", choices=["k13_6", "k13_6_sb", "k13_6_v2", "compact_g", "res3"], default=None, help="Override defect generator mode")
    p.add_argument("--hn_mode", choices=["k13_10", "die_v2", "linear_sym", "linear_x1"], default="k13_10", help="Hard-negative distractor mode")
    p.add_argument("--nested_hn", action="store_true", help="Inject defect delta on top of x_hn (x_clean < x_hn < x_plus)")
    p.add_argument("--count_match_hn", action="store_true", help="Pad x_hn with grain-snapped CSR dies to match x_plus fail count")
    p.add_argument("--cross_twin", action="store_true", help="3-term cross-view symmetric Twin repulsion across rotated views")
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
    if cfg.get("attach_rzp") and args.backbone in RZP_BACKBONE_MAP:
        eff_bb = RZP_BACKBONE_MAP[args.backbone]
        print(f"=== [SymTwin-RZP] attaching shared RadialZonePool2d: {args.backbone} -> {eff_bb} ===", flush=True)
        args.backbone = eff_bb
    if "hn_mode" in cfg and args.hn_mode == "k13_10":
        args.hn_mode = cfg["hn_mode"]
    if "hn_prob" in cfg and args.hn_prob == 0.60:
        args.hn_prob = cfg["hn_prob"]
    if cfg.get("use_cmv") is False:
        args.no_cmv = True
    lam_loc = cfg["lam_loc"] if args.lam_loc is None else args.lam_loc
    lam_cls = cfg["lam_cls"] if args.lam_cls is None else args.lam_cls
    use_h1 = cfg["use_h1"]
    def_mode = cfg["def_mode"] if args.def_mode is None else args.def_mode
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

    is_std_arch = args.backbone.startswith(("resnet18", "wmr131k"))
    if is_std_arch:
        enc_path = os.path.join(
            args.cache, "ver3", "runs", args.backbone, "p0.05", f"seed{enc_seed}",
            f"{slug}_{args.backbone}_e{args.ssl_epochs}.pt",
        )
        default_out = os.path.join(REPO_ROOT, "results", f"{slug}_{args.backbone}_p{args.frac:g}_s{args.seed}_eval.json")
        run_name = f"{args.backbone}_{slug}"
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

    if is_std_arch:
        frozen = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch=args.backbone, tag=slug)
        geometry = evaluate_encoder_geometry(enc_path, ds, device, arch=args.backbone, tag=slug)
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
        "preset": args.backbone if is_std_arch else args.preset,
        "ft_recipe": "exact_ver3_simclr_ft",
        "frac": args.frac,
        "seed": args.seed,
        "enc_seed": enc_seed,
        "ssl_epochs": args.ssl_epochs,
        "ft_epochs": args.ft_epochs,
        "use_h1": use_h1,
        "def_mode": def_mode,
        "hn_mode": args.hn_mode,
        "nested_hn": args.nested_hn,
        "count_match_hn": args.count_match_hn,
        "cross_twin": args.cross_twin,
        "use_grain": not args.no_grain,
        "use_cmv": (not args.no_cmv) and (not args.two_view_cd),
        "two_view_cd": args.two_view_cd,
        "lam_vicreg": 0.0 if args.two_view_cd else args.lam_vicreg,
        "lam_twin": args.lam_twin,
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
