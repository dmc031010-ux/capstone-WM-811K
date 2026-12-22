"""Independent SSL Pretext Experiments (k13.1 / k13.2 / k13.3) for WM-811K.

Three independent single-variable SSL pretraining methods on vanilla 1-channel ResNet-18
(zero extra backbone modules at fine-tuning / inference):

  - k13.1 (--mode synth):   Idea 4 — Die-grain-matched Synthetic Defect Injection
                            (7-way defect type classification + 6x6 spatial localization).
  - k13.2 (--mode inpaint): Idea 3 — Low-Density Masked Defect Continuity / Inpainting
                            (4x4 block masking on 24x24 grid, SSL-only FPN decoder,
                             inverse fail_ratio weighting).
  - k13.3 (--mode rot_or):  Idea 1 — Density-Matched Rotational OR Self-Consistency
                            (SimCLR anchor + density-matched x_or vs x_matched discrimination
                             + excess rotational overlap regression).

All three modes use the exact same unlabeled subset (ssl_subset_random.npy, 100k wafers, seed=0),
save a vanilla ResNet-18 encoder checkpoint, evaluate Frozen Probe + Geometry Audit, run identical
vanilla selfsup.finetune (90 epochs, frac=0.05, seed=0), and evaluate Die-Count Stratified FT.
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

from scripts.eval_frozen_and_stratified import (
    _compute_detail,
    _knn_predict,
    _linear_probe_once,
    _predict_ft_model,
    _stratify_metrics,
    _summarize_probe_runs,
)
from wafer import augment as A
from wafer import models as wmodels
from wafer import selfsup
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import set_seed
from wafer.models import build_model, to_input
from wafer.selfsup import V3, _encoder, embed, fail_ratio


MODE_META = {
    "synth": dict(tag="k13.1", slug="k13_1_synth", desc="Synthetic Defect Injection (Idea 4)"),
    "inpaint": dict(tag="k13.2", slug="k13_2_inpaint", desc="Low-Density Masked Continuity (Idea 3)"),
    "rot_or": dict(tag="k13.3", slug="k13_3_rot_or", desc="Density-Matched Rotational OR (Idea 1)"),
    "synth_hn": dict(tag="k13.4", slug="k13_4_synth_hn", desc="Synth Injection + Hard-Negative Clean Distractors"),
    "synth_sym": dict(tag="k13.5", slug="k13_5_synth_sym", desc="Synth Injection + Rotational Symmetry Aux Head"),
    "synth_hn_sym": dict(tag="k13.6", slug="k13_6_synth_hn_sym", desc="Synth Injection + Hard-Neg Clean + Rot-Sym Aux"),
    "synth_hn_edge": dict(tag="k13.7", slug="k13_7_synth_hn_edge", desc="Synth Injection + Hard-Neg Rim + Faint Loc/Edge-Loc"),
    "synth_hn_simclr": dict(tag="k13.8", slug="k13_8_synth_hn_simclr", desc="Synth Injection + Hard-Neg Clean + Light SimCLR"),
    "synth_hn_edge_simclr": dict(tag="k13.9", slug="k13_9_synth_hn_edge_simclr", desc="k13.8 + edge_refine (Faint Loc/Edge-Loc + Rim HN)"),
    "synth_hn_scanline_simclr": dict(tag="k13.10", slug="k13_10_synth_hn_scanline_simclr", desc="k13.8 + scanline_hn (Parallel Short Dashed Tick HN)"),
    "synth_hn_scan_donut": dict(tag="k13.11", slug="k13_11_synth_hn_scan_donut", desc="k13.10 + donut_real (r_in 0.12..0.38 + 40% C-ring)"),
    "synth_hn_scan_compact": dict(tag="k13.12", slug="k13_12_synth_hn_scan_compact", desc="k13.10 + compact_loc (tighter Loc/Edge-Loc, fill>=0.25)"),
    "synth_hn_scan_nosimclr": dict(tag="k13.10a", slug="k13_10a_synth_hn_scan_nosimclr", desc="k13.10 minus SimCLR (ablation)"),
    "synth_hn_scan_noloc": dict(tag="k13.10b", slug="k13_10b_synth_hn_scan_noloc", desc="k13.10 minus 6x6 loc_head (ablation)"),
    "synth_nohn_simclr": dict(tag="k13.10c", slug="k13_10c_synth_nohn_simclr", desc="k13.10 minus ALL Hard-Negatives (ablation)"),
    "synth_csr_simclr": dict(tag="k13.10d", slug="k13_10d_synth_csr_simclr", desc="k13.10 with hand-crafted HN replaced by CSR null (ablation)"),
    "synth_hn_scan_nograin": dict(tag="k13.10e", slug="k13_10e_synth_hn_scan_nograin", desc="k13.10 minus die-grain snapping (grain=1 fixed, ablation)"),
    "synth_hn_scan_nobg": dict(tag="k13.10f", slug="k13_10f_synth_hn_scan_nobg", desc="k13.10 minus 1->2 background noise (bg=0, ablation)"),
}


def reset_model_globals() -> None:
    """Force vanilla 1-channel ResNet-18 configuration before constructing any model."""
    wmodels.INPUT_DILATE = 0
    wmodels.IMAGENET = False
    wmodels.SOFT_STEM = False
    wmodels.USE_SA = False
    wmodels.POOL_MODE = None


# ---------------------------------------------------------------------------
# Shared geometry & die-grain helpers
# ---------------------------------------------------------------------------

def _get_grid_coords(size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized (yy, xx, rr, theta) grids in [-1, 1] of shape [size, size]."""
    lin = torch.linspace(-1.0, 1.0, size, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)
    theta = torch.atan2(yy, xx)
    return yy, xx, rr, theta


@torch.no_grad()
def estimate_die_grain(x: torch.Tensor) -> torch.Tensor:
    """Estimate per-wafer integer die block size g in {1, 2, 3} from 96x96 wafer map [B, 1, H, W]."""
    B = x.shape[0]
    fails = (x > 1.5).float()  # [B, 1, H, W]
    n_fail = fails.sum(dim=(1, 2, 3))

    # 2x2 erosion: pixel survives iff 2x2 neighborhood is all 1
    e2 = (-F.max_pool2d(-fails, kernel_size=2, stride=1, padding=0)).sum(dim=(1, 2, 3))
    e3 = (-F.max_pool2d(-fails, kernel_size=3, stride=1, padding=0)).sum(dim=(1, 2, 3))

    r2 = e2 / n_fail.clamp_min(1.0)
    r3 = e3 / n_fail.clamp_min(1.0)

    grain = torch.ones(B, dtype=torch.long, device=x.device)
    fr = n_fail / (x > 0.5).float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    sparse = (n_fail >= 12) & (fr < 0.35)
    grain = torch.where(sparse & (r2 >= 0.20), torch.full_like(grain, 2), grain)
    grain = torch.where(sparse & (r3 >= 0.14) & (r2 >= 0.36), torch.full_like(grain, 3), grain)

    fallback = ~sparse
    if fallback.any():
        rand_g = torch.randint(1, 3, (B,), device=x.device)
        grain = torch.where(fallback, rand_g, grain)
    return grain


@torch.no_grad()
def snap_mask_to_grain(mask: torch.Tensor, grain: torch.Tensor) -> torch.Tensor:
    """Snap binary float mask [B, H, W] to per-sample die block size g in {1, 2, 3}."""
    B, H, W = mask.shape
    out = mask.clone()
    for g in (2, 3):
        sel = grain == g
        if not sel.any():
            continue
        sub = mask[sel].unsqueeze(1)  # [n, 1, H, W]
        ox = int(torch.randint(0, g, (1,)).item())
        oy = int(torch.randint(0, g, (1,)).item())
        sub_s = torch.roll(sub, shifts=(oy, ox), dims=(2, 3))
        pooled = F.max_pool2d(sub_s, kernel_size=g, stride=g)
        up = F.interpolate(pooled, size=(H, W), mode="nearest")
        up = torch.roll(up, shifts=(-oy, -ox), dims=(2, 3))
        out[sel] = up.squeeze(1)
    return (out > 0.5)


@torch.no_grad()
def add_grain_matched_noise(x: torch.Tensor, grain: torch.Tensor, rates: torch.Tensor) -> torch.Tensor:
    """One-way 1 -> 2 uniform random noise on [B, 1, H, W] matched to wafer die grain g in {1, 2, 3}."""
    B, _, H, W = x.shape
    out = x.clone()
    valid_pass = (x > 0.5) & (x < 1.5)  # [B, 1, H, W]
    for g in (1, 2, 3):
        sel = grain == g
        if not sel.any():
            continue
        r = rates[sel].view(-1, 1, 1, 1)
        gh = math.ceil(H / g)
        gw = math.ceil(W / g)
        noise_g = (torch.rand(int(sel.sum().item()), 1, gh, gw, device=x.device) < r).float()
        if g > 1:
            noise_full = F.interpolate(noise_g, size=(H, W), mode="nearest") > 0.5
        else:
            noise_full = noise_g > 0.5
        flip = valid_pass[sel] & noise_full
        out_sel = out[sel]
        out_sel[flip] = 2.0
        out[sel] = out_sel
    return out


# ---------------------------------------------------------------------------
# Mode 1 (k13.1): Synthetic Defect Injection SSL (Idea 4)
# ---------------------------------------------------------------------------

SYNTH_CLASSES = ["Clean", "Scratch", "Loc", "Edge-Loc", "Center", "Donut", "Edge-Ring"]
SYNTH_PROBS = torch.tensor([0.25, 0.25, 0.12, 0.12, 0.09, 0.09, 0.08], dtype=torch.float32)


@torch.no_grad()
def inject_synthetic_defects(
    x: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bg_noise_max: float = 0.04,
    hard_neg_clean: bool = False,
    edge_refine: bool = False,
    scanline_hn: bool = False,
    donut_real: bool = False,
    compact_loc: bool = False,
    csr_hn: bool = False,
    use_grain_snap: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject realistic die-grain-matched synthetic defects onto real unlabeled wafers.

    Returns:
        x_out: [B, H, W] long wafer maps after rotation/hflip + mild bg noise + one-way 1->2 injection.
        y_syn: [B] long target class in 0..6.
        actual_mask: [B, H, W] float binary mask of newly flipped defect pixels (excluding bg noise).
    """
    yy, xx, rr, theta = coords
    B, _, H, W = x.shape
    device = x.device

    # Random rotation + hflip first so base wafer & real defects are orientation-randomized
    x_rot = A.rotate(x)
    flip_mask = torch.rand(B, device=device) < 0.5
    if flip_mask.any():
        x_rot = x_rot.clone()
        x_rot[flip_mask] = torch.flip(x_rot[flip_mask], dims=[3])

    grain = estimate_die_grain(x_rot) if use_grain_snap else torch.ones(B, dtype=torch.long, device=device)

    # Mild grain-matched uniform 1->2 noise on ALL wafers to neutralize fail_ratio shortcut
    if bg_noise_max > 0.0:
        bg_rates = torch.rand(B, device=device) * bg_noise_max
        x_base = add_grain_matched_noise(x_rot, grain, bg_rates)
    else:
        x_base = x_rot.clone()

    # Sample synthetic defect class per wafer
    probs = SYNTH_PROBS.to(device)
    y_syn = torch.multinomial(probs, num_samples=B, replacement=True)

    raw_mask = torch.zeros((B, H, W), dtype=torch.float32, device=device)

    # --- Class 1: Scratch (curved & broken thin line) ---
    idx_s = (y_syn == 1).nonzero(as_tuple=True)[0]
    if len(idx_s) > 0:
        ns = len(idx_s)
        # Random chord / quadratic Bezier inside r <= 0.90
        ang0 = torch.rand(ns, device=device) * (2.0 * math.pi)
        rad0 = torch.sqrt(torch.rand(ns, device=device)) * 0.78
        x0 = rad0 * torch.cos(ang0)
        y0 = rad0 * torch.sin(ang0)

        dir_ang = torch.rand(ns, device=device) * (2.0 * math.pi)
        length = 0.36 + torch.rand(ns, device=device) * 0.90  # ~18 to 60 px in [-1, 1]
        x2 = (x0 + length * torch.cos(dir_ang)).clamp(-0.92, 0.92)
        y2 = (y0 + length * torch.sin(dir_ang)).clamp(-0.92, 0.92)

        # Perpendicular curvature offset
        bend = (torch.rand(ns, device=device) * 2.0 - 1.0) * 0.35
        xm = 0.5 * (x0 + x2) - bend * torch.sin(dir_ang)
        ym = 0.5 * (y0 + y2) + bend * torch.cos(dir_ang)

        # Sample T=96 points along quadratic Bezier
        t = torch.linspace(0.0, 1.0, 96, device=device).view(1, 96)
        om = 1.0 - t
        px = om * om * x0.view(ns, 1) + 2.0 * om * t * xm.view(ns, 1) + t * t * x2.view(ns, 1)
        py = om * om * y0.view(ns, 1) + 2.0 * om * t * ym.view(ns, 1) + t * t * y2.view(ns, 1)

        ix = ((px + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
        iy = ((py + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)

        # Random breaks along the curve (15-45% dropout + optional 1-2 gap chunks)
        keep_prob = 0.55 + torch.rand(ns, 1, device=device) * 0.30
        keep_pts = torch.rand(ns, 96, device=device) < keep_prob
        # Create 1 short contiguous break on half of scratches
        gap_start = torch.randint(15, 70, (ns, 1), device=device)
        gap_len = torch.randint(5, 16, (ns, 1), device=device)
        t_idx = torch.arange(96, device=device).view(1, 96)
        has_gap = (torch.rand(ns, 1, device=device) < 0.6)
        in_gap = has_gap & (t_idx >= gap_start) & (t_idx < gap_start + gap_len)
        keep_pts = keep_pts & (~in_gap)

        s_mask = torch.zeros((ns, H, W), dtype=torch.float32, device=device)
        b_arange = torch.arange(ns, device=device).view(ns, 1).expand(ns, 96)
        s_mask[b_arange[keep_pts], iy[keep_pts], ix[keep_pts]] = 1.0
        raw_mask[idx_s] = s_mask

    # --- Class 2: Loc (1-2 irregular local blobs in interior) ---
    idx_l = (y_syn == 2).nonzero(as_tuple=True)[0]
    if len(idx_l) > 0:
        nl = len(idx_l)
        ang = torch.rand(nl, device=device) * (2.0 * math.pi)
        rad = 0.12 + torch.rand(nl, device=device) * 0.60
        cx = (rad * torch.cos(ang)).view(nl, 1, 1)
        cy = (rad * torch.sin(ang)).view(nl, 1, 1)
        rot_a = torch.rand(nl, device=device).view(nl, 1, 1) * math.pi
        if compact_loc:
            sx = (0.08 + torch.rand(nl, device=device) * 0.22).view(nl, 1, 1)
            sy = (0.06 + torch.rand(nl, device=device) * 0.18).view(nl, 1, 1)
        else:
            sx = (0.10 + torch.rand(nl, device=device) * 0.20).view(nl, 1, 1)
            sy = (0.08 + torch.rand(nl, device=device) * 0.16).view(nl, 1, 1)
        dx = xx.unsqueeze(0) - cx
        dy = yy.unsqueeze(0) - cy
        u = dx * torch.cos(rot_a) + dy * torch.sin(rot_a)
        v = -dx * torch.sin(rot_a) + dy * torch.cos(rot_a)
        ell = (u / sx) ** 2 + (v / sy) ** 2 <= 1.0
        if edge_refine:
            # Allow fainter Loc blobs (0.18..0.75) + optional 2nd nearby smaller blob on 35% of Loc wafers
            ang2 = ang + (torch.rand(nl, device=device) * 1.4 - 0.7)
            rad2 = (rad + (torch.rand(nl, device=device) * 0.24 - 0.12)).clamp(0.08, 0.74)
            dx2 = xx.unsqueeze(0) - (rad2 * torch.cos(ang2)).view(nl, 1, 1)
            dy2 = yy.unsqueeze(0) - (rad2 * torch.sin(ang2)).view(nl, 1, 1)
            r2 = (0.07 + torch.rand(nl, device=device) * 0.10).view(nl, 1, 1)
            has2 = (torch.rand(nl, device=device) < 0.35).view(nl, 1, 1)
            ell = ell | (has2 & ((dx2 * dx2 + dy2 * dy2) <= r2 * r2))
            fill = (0.18 + torch.rand(nl, device=device) * 0.57).view(nl, 1, 1)
        elif compact_loc:
            fill = (0.25 + torch.rand(nl, device=device) * 0.50).view(nl, 1, 1)
        else:
            fill = (0.35 + torch.rand(nl, device=device) * 0.40).view(nl, 1, 1)
        raw_mask[idx_l] = (ell & (torch.rand(nl, H, W, device=device) < fill)).float()

    # --- Class 3: Edge-Loc (partial rim arc) ---
    idx_el = (y_syn == 3).nonzero(as_tuple=True)[0]
    if len(idx_el) > 0:
        ne = len(idx_el)
        r_in = (0.72 + torch.rand(ne, device=device) * 0.14).view(ne, 1, 1)
        a_center = (torch.rand(ne, device=device) * 2.0 * math.pi - math.pi).view(ne, 1, 1)
        if compact_loc:
            half_span = (0.14 + torch.rand(ne, device=device) * 0.68).view(ne, 1, 1)  # ~16 to 95 deg total
        else:
            half_span = (0.22 + torch.rand(ne, device=device) * 0.60).view(ne, 1, 1)  # ~25 to 95 deg total
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        arc = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        if edge_refine:
            fill = (0.18 + torch.rand(ne, device=device) * 0.57).view(ne, 1, 1)
        elif compact_loc:
            fill = (0.25 + torch.rand(ne, device=device) * 0.50).view(ne, 1, 1)
        else:
            fill = (0.35 + torch.rand(ne, device=device) * 0.40).view(ne, 1, 1)
        raw_mask[idx_el] = (arc & (torch.rand(ne, H, W, device=device) < fill)).float()

    # --- Class 4: Center (central disk) ---
    idx_c = (y_syn == 4).nonzero(as_tuple=True)[0]
    if len(idx_c) > 0:
        nc = len(idx_c)
        cx = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        cy = ((torch.rand(nc, device=device) * 2.0 - 1.0) * 0.10).view(nc, 1, 1)
        r_max = (0.20 + torch.rand(nc, device=device) * 0.22).view(nc, 1, 1)
        dist = torch.sqrt((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2)
        fill = (0.35 + torch.rand(nc, device=device) * 0.40).view(nc, 1, 1)
        raw_mask[idx_c] = ((dist <= r_max) & (torch.rand(nc, H, W, device=device) < fill)).float()

    # --- Class 5: Donut (annular ring) ---
    idx_d = (y_syn == 5).nonzero(as_tuple=True)[0]
    if len(idx_d) > 0:
        nd = len(idx_d)
        cx = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        cy = ((torch.rand(nd, device=device) * 2.0 - 1.0) * 0.08).view(nd, 1, 1)
        if donut_real:
            # Cover tight small-radius Donuts (r_in 0.12..0.38) + 40% C-shaped partial rings (220..360 deg)
            r_in = (0.12 + torch.rand(nd, device=device) * 0.26).view(nd, 1, 1)
        else:
            r_in = (0.22 + torch.rand(nd, device=device) * 0.18).view(nd, 1, 1)
        r_w = (0.14 + torch.rand(nd, device=device) * 0.14).view(nd, 1, 1)
        dx_d = xx.unsqueeze(0) - cx
        dy_d = yy.unsqueeze(0) - cy
        dist = torch.sqrt(dx_d ** 2 + dy_d ** 2)
        ring = (dist >= r_in) & (dist <= r_in + r_w)
        if donut_real:
            is_c = (torch.rand(nd, device=device) < 0.40).view(nd, 1, 1)
            th_d = torch.atan2(dy_d, dx_d)
            a_c = (torch.rand(nd, device=device) * 2.0 * math.pi - math.pi).view(nd, 1, 1)
            h_sp = (1.92 + torch.rand(nd, device=device) * 1.22).view(nd, 1, 1)  # ~220..360 deg total
            d_ang_d = torch.atan2(torch.sin(th_d - a_c), torch.cos(th_d - a_c)).abs()
            ring = ring & ((~is_c) | (d_ang_d <= h_sp))
        fill = (0.35 + torch.rand(nd, device=device) * 0.40).view(nd, 1, 1)
        raw_mask[idx_d] = (ring & (torch.rand(nd, H, W, device=device) < fill)).float()

    # --- Class 6: Edge-Ring (full / near-full rim ring) ---
    idx_er = (y_syn == 6).nonzero(as_tuple=True)[0]
    if len(idx_er) > 0:
        nr = len(idx_er)
        r_in = (0.78 + torch.rand(nr, device=device) * 0.12).view(nr, 1, 1)
        a_center = (torch.rand(nr, device=device) * 2.0 * math.pi - math.pi).view(nr, 1, 1)
        half_span = (2.15 + torch.rand(nr, device=device) * 1.05).view(nr, 1, 1)  # ~250 to 360 deg
        d_ang = torch.atan2(torch.sin(theta.unsqueeze(0) - a_center), torch.cos(theta.unsqueeze(0) - a_center)).abs()
        ring = (rr.unsqueeze(0) >= r_in) & (d_ang <= half_span)
        fill = (0.35 + torch.rand(nr, device=device) * 0.40).view(nr, 1, 1)
        raw_mask[idx_er] = (ring & (torch.rand(nr, H, W, device=device) < fill)).float()

    # Snap synthetic masks to each wafer's natural die grain
    snapped = snap_mask_to_grain(raw_mask, grain)

    # Apply one-way 1 -> 2 strictly inside valid pass dies
    base_pass = (x_base[:, 0] > 0.5) & (x_base[:, 0] < 1.5)
    actual_flip = snapped & base_pass
    x_out = x_base.clone()
    x_out[:, 0][actual_flip] = 2.0

    # Visibility consistency: if an injected wafer had < 8 flipped pixels (e.g. Near-full), relabel Clean
    n_flipped = actual_flip.sum(dim=(1, 2))
    invisible = (y_syn > 0) & (n_flipped < 8)
    if invisible.any():
        y_syn = y_syn.clone()
        y_syn[invisible] = 0
        actual_flip = actual_flip.clone()
        actual_flip[invisible] = False

    # Optional Textbook CSR Count-Matched Null on 60% of Clean wafers (k13.10d):
    if csr_hn:
        idx_c0 = (y_syn == 0).nonzero(as_tuple=True)[0]
        if len(idx_c0) > 0:
            idx_hn = idx_c0[torch.rand(len(idx_c0), device=device) < 0.60]
            if len(idx_hn) > 0:
                nh = len(idx_hn)
                pos_counts = n_flipped[y_syn > 0]
                if len(pos_counts) > 0:
                    pick = torch.randint(0, len(pos_counts), (nh,), device=device)
                    target_k = pos_counts[pick].float()
                else:
                    target_k = torch.full((nh,), 64.0, device=device)
                pass_hn = (x_out[idx_hn, 0] > 0.5) & (x_out[idx_hn, 0] < 1.5)
                n_pass = pass_hn.float().sum(dim=(1, 2)).clamp_min(1.0)
                g_hn = grain[idx_hn].float().clamp_min(1.0)
                p_bern = (target_k / (n_pass * g_hn * g_hn)).clamp(0.0, 0.35).view(nh, 1, 1)
                hn_mask = (torch.rand(nh, H, W, device=device) < p_bern).float()
                snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
                out_hn = x_out[idx_hn]
                out_hn[:, 0][snapped_hn & pass_hn] = 2.0
                x_out[idx_hn] = out_hn

    # Optional Hard-Negative Clean distractors (k13.4):
    # On 60% of Clean wafers, inject short non-scratch distractors (scattered pairs / tiny 3-6px stubs)
    # snapped to die grain, while keeping y_syn=0 and actual_flip=0 so Small-wafer n->S FPs are suppressed.
    if hard_neg_clean:
        idx_c0 = (y_syn == 0).nonzero(as_tuple=True)[0]
        if len(idx_c0) > 0:
            use_hn = torch.rand(len(idx_c0), device=device) < 0.60
            idx_hn = idx_c0[use_hn]
            if len(idx_hn) > 0:
                nh = len(idx_hn)
                hn_mask = torch.zeros((nh, H, W), dtype=torch.float32, device=device)
                u_hn = torch.rand(nh, device=device)
                if edge_refine:
                    # 33% micro-stubs, 33% scattered specks, 34% sparse rim speckles (targets none->Edge-Loc/Edge-Ring)
                    is_stub = u_hn < 0.33
                    is_speck = (u_hn >= 0.33) & (u_hn < 0.66)
                    is_rim = u_hn >= 0.66
                    is_scan = torch.zeros(nh, dtype=torch.bool, device=device)
                elif scanline_hn:
                    # Keep total HN budget at 60%: 35% micro-stubs, 35% scattered specks, 30% parallel short dashed scanline ticks
                    is_stub = u_hn < 0.35
                    is_speck = (u_hn >= 0.35) & (u_hn < 0.70)
                    is_rim = torch.zeros(nh, dtype=torch.bool, device=device)
                    is_scan = u_hn >= 0.70
                else:
                    is_stub = u_hn < 0.50
                    is_speck = ~is_stub
                    is_rim = torch.zeros(nh, dtype=torch.bool, device=device)
                    is_scan = torch.zeros(nh, dtype=torch.bool, device=device)

                # Vectorized micro-stubs (too short to be a scratch)
                idx_st = is_stub.nonzero(as_tuple=True)[0]
                if len(idx_st) > 0:
                    nst = len(idx_st)
                    t_s = torch.linspace(0.0, 1.0, 12, device=device).view(1, 1, 12)
                    a0 = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
                    r0 = torch.sqrt(torch.rand(nst, 2, 1, device=device)) * 0.78
                    sx0 = r0 * torch.cos(a0)
                    sy0 = r0 * torch.sin(a0)
                    da = torch.rand(nst, 2, 1, device=device) * (2.0 * math.pi)
                    sl = 0.06 + torch.rand(nst, 2, 1, device=device) * 0.08
                    px_s = (sx0 + sl * t_s * torch.cos(da)).clamp(-0.92, 0.92)
                    py_s = (sy0 + sl * t_s * torch.sin(da)).clamp(-0.92, 0.92)
                    ix_s = ((px_s + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
                    iy_s = ((py_s + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
                    # Second stub active on 50% of stub wafers
                    stub_on = torch.ones((nst, 2, 1), dtype=torch.bool, device=device)
                    stub_on[:, 1, 0] = torch.rand(nst, device=device) < 0.5
                    keep_s = stub_on & (torch.rand(nst, 2, 12, device=device) < 0.65)
                    b_st = idx_st.view(nst, 1, 1).expand(nst, 2, 12)
                    hn_mask[b_st[keep_s], iy_s[keep_s], ix_s[keep_s]] = 1.0

                # Vectorized scattered 1-2px micro-specks + accidental 1px pairs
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

                # Vectorized sparse rim speckles (k13.7): low-density 2-8% edge noise on Clean wafers
                idx_rm = is_rim.nonzero(as_tuple=True)[0]
                if len(idx_rm) > 0:
                    nrm = len(idx_rm)
                    r_rim = (0.78 + torch.rand(nrm, device=device) * 0.12).view(nrm, 1, 1)
                    p_rim = (0.02 + torch.rand(nrm, device=device) * 0.06).view(nrm, 1, 1)
                    rim_noise = (rr.unsqueeze(0) >= r_rim) & (torch.rand(nrm, H, W, device=device) < p_rim)
                    hn_mask[idx_rm] = rim_noise.float()

                # Vectorized scattered parallel short dashed scanline ticks (k13.10):
                # Targets tester/probe scanline artifacts (#8/#20 in Val n->S montage) while keeping y_syn=0, loc=0.
                idx_sc = is_scan.nonzero(as_tuple=True)[0]
                if len(idx_sc) > 0:
                    nsc = len(idx_sc)
                    max_ticks = 6
                    n_ticks = torch.randint(3, max_ticks + 1, (nsc, 1, 1), device=device)
                    tick_on = torch.arange(max_ticks, device=device).view(1, max_ticks, 1) < n_ticks
                    # Shared orientation per wafer so ticks are parallel to each other (not a single long curve)
                    shared_ang = torch.rand(nsc, 1, 1, device=device) * (2.0 * math.pi)
                    ca = torch.cos(shared_ang)
                    sa = torch.sin(shared_ang)
                    # Scattered start positions inside wafer disk r <= 0.80
                    a0 = torch.rand(nsc, max_ticks, 1, device=device) * (2.0 * math.pi)
                    r0 = torch.sqrt(torch.rand(nsc, max_ticks, 1, device=device)) * 0.80
                    cx0 = r0 * torch.cos(a0)
                    cy0 = r0 * torch.sin(a0)
                    # Short tick length: 0.06..0.16 (~3..8 px in 96x96)
                    t_sc = torch.linspace(-0.5, 0.5, 10, device=device).view(1, 1, 10)
                    tl = 0.06 + torch.rand(nsc, max_ticks, 1, device=device) * 0.10
                    px_sc = (cx0 + tl * t_sc * ca).clamp(-0.92, 0.92)
                    py_sc = (cy0 + tl * t_sc * sa).clamp(-0.92, 0.92)
                    ix_sc = ((px_sc + 1.0) * 0.5 * (W - 1)).round().long().clamp(0, W - 1)
                    iy_sc = ((py_sc + 1.0) * 0.5 * (H - 1)).round().long().clamp(0, H - 1)
                    # Sparse dashed pattern (40..60% keep probability per wafer)
                    kp_sc = (0.40 + torch.rand(nsc, 1, 1, device=device) * 0.20)
                    keep_sc = tick_on & (torch.rand(nsc, max_ticks, 10, device=device) < kp_sc)
                    b_sc = idx_sc.view(nsc, 1, 1).expand(nsc, max_ticks, 10)
                    hn_mask[b_sc[keep_sc], iy_sc[keep_sc], ix_sc[keep_sc]] = 1.0

                snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
                pass_hn = (x_out[idx_hn, 0] > 0.5) & (x_out[idx_hn, 0] < 1.5)
                flip_hn = snapped_hn & pass_hn
                out_hn = x_out[idx_hn]
                out_hn[:, 0][flip_hn] = 2.0
                x_out[idx_hn] = out_hn

    return x_out, y_syn, actual_flip.float()


@torch.no_grad()
def compute_rot_sym_excess(x_wafer: torch.Tensor) -> torch.Tensor:
    """Compute excess rotational IoU over random baseline p/(2-p) for [B, 1, H, W] wafer maps."""
    B = x_wafer.shape[0]
    device = x_wafer.device
    angles = 45.0 + torch.rand(B, device=device) * 270.0
    x_rot = _rotate_by_angle(x_wafer, angles)
    valid = x_wafer > 0.5
    f0 = x_wafer > 1.5
    fr_rot = x_rot > 1.5
    union = valid & (f0 | fr_rot)
    inter = valid & (f0 & fr_rot)
    n_valid = valid.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    p = f0.float().sum(dim=(1, 2, 3)) / n_valid
    iou = inter.float().sum(dim=(1, 2, 3)) / union.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    rand_iou = p / (2.0 - p).clamp_min(1e-4)
    return (iou - rand_iou).clamp(-0.5, 1.0)


class SynthSSLModel(nn.Module):
    """Vanilla ResNet-18 encoder + SSL-only 7-way classifier + 6x6 spatial localization head (+ optional sym/proj)."""

    def __init__(
        self,
        arch: str = "resnet18",
        num_synth_classes: int = 7,
        use_sym_head: bool = False,
        use_proj_head: bool = False,
    ):
        super().__init__()
        reset_model_globals()
        self.encoder, dim = _encoder(arch)
        self.dim = dim
        self.use_sym_head = use_sym_head
        self.use_proj_head = use_proj_head
        self.cls_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_synth_classes),
        )
        # layer3 in ResNet-18 outputs [B, 256, 6, 6] for 96x96 input
        self.loc_head = nn.Sequential(
            nn.Conv2d(256, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.sym_head = (
            nn.Sequential(nn.Linear(dim, 128), nn.ReLU(inplace=True), nn.Linear(128, 1))
            if use_sym_head
            else None
        )
        self.proj_head = (
            nn.Sequential(nn.Linear(dim, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Linear(256, 128))
            if use_proj_head
            else None
        )

    def forward_proj(self, x_in: torch.Tensor) -> torch.Tensor:
        f = self.encoder(x_in)
        return self.proj_head(f)

    def forward(self, x_in: torch.Tensor):
        enc = self.encoder
        h = enc.relu(enc.bn1(enc.conv1(x_in)))
        h = enc.maxpool(h)
        h = enc.layer1(h)
        h = enc.layer2(h)
        h3 = enc.layer3(h)         # [B, 256, 6, 6]
        h4 = enc.layer4(h3)        # [B, 512, 3, 3]
        f = torch.flatten(enc.avgpool(h4), 1)  # [B, 512]
        cls_logits = self.cls_head(f)
        loc_logits = self.loc_head(h3).squeeze(1)  # [B, 6, 6]
        if self.sym_head is not None:
            return cls_logits, loc_logits, self.sym_head(f).squeeze(1)
        if self.proj_head is not None:
            return cls_logits, loc_logits, self.proj_head(f)
        return cls_logits, loc_logits


def _dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
    # Only average Dice over positive (injected) wafers so Clean wafers don't add 0/0 noise
    has_pos = targets.sum(dim=(1, 2)) > 0.5
    if not has_pos.any():
        return logits.sum() * 0.0
    dice = 1.0 - (2.0 * inter[has_pos] + eps) / (denom[has_pos] + eps)
    return dice.mean()


# ---------------------------------------------------------------------------
# Mode 2 (k13.2): Low-Density Masked Defect Continuity / Inpainting (Idea 3)
# ---------------------------------------------------------------------------

class InpaintSSLModel(nn.Module):
    """Vanilla ResNet-18 encoder + SSL-only lightweight FPN decoder predicting 24x24 (4x4-block) fail targets."""

    def __init__(self, arch: str = "resnet18"):
        super().__init__()
        reset_model_globals()
        self.encoder, dim = _encoder(arch)
        self.dim = dim
        # ResNet-18 feature maps for 96x96: layer1=24x24(64), layer2=12x12(128), layer3=6x6(256), layer4=3x3(512)
        self.lat4 = nn.Conv2d(512, 128, kernel_size=1)
        self.lat3 = nn.Conv2d(256, 128, kernel_size=1)
        self.lat2 = nn.Conv2d(128, 128, kernel_size=1)
        self.lat1 = nn.Conv2d(64, 64, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(128 + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1),  # ch0: block fail density, ch1: block has_fail
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        enc = self.encoder
        h = enc.relu(enc.bn1(enc.conv1(x_in)))
        h = enc.maxpool(h)
        h1 = enc.layer1(h)   # [B, 64, 24, 24]
        h2 = enc.layer2(h1)  # [B, 128, 12, 12]
        h3 = enc.layer3(h2)  # [B, 256, 6, 6]
        h4 = enc.layer4(h3)  # [B, 512, 3, 3]

        p4 = self.lat4(h4)
        p3 = self.lat3(h3) + F.interpolate(p4, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(h2) + F.interpolate(p3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        p2_up = F.interpolate(p2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(h1)
        return self.fuse(torch.cat([p2_up, p1], dim=1))  # [B, 2, 24, 24]


@torch.no_grad()
def make_inpaint_batch(
    x: torch.Tensor, mask_ratio: float = 0.35
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create 4x4-block masked wafer inputs [B, 1, H, W] and 24x24 targets with inverse fail_ratio weights."""
    B, _, H, W = x.shape
    device = x.device
    x_rot = A.rotate(x)
    flip_mask = torch.rand(B, device=device) < 0.5
    if flip_mask.any():
        x_rot = x_rot.clone()
        x_rot[flip_mask] = torch.flip(x_rot[flip_mask], dims=[3])

    valid_px = (x_rot > 0.5).float()   # [B, 1, 96, 96]
    fail_px = (x_rot > 1.5).float()    # [B, 1, 96, 96]

    # 24x24 block statistics (each block is 4x4 pixels)
    valid_cnt = F.avg_pool2d(valid_px, kernel_size=4, stride=4).squeeze(1) * 16.0  # [B, 24, 24]
    fail_cnt = F.avg_pool2d(fail_px, kernel_size=4, stride=4).squeeze(1) * 16.0    # [B, 24, 24]
    valid_blk = valid_cnt >= 4.0  # at least 25% of block inside wafer

    # Mask ~35% of valid blocks
    mask_blk = valid_blk & (torch.rand(B, 24, 24, device=device) < mask_ratio)

    # Zero out masked blocks in input image
    mask_px = F.interpolate(mask_blk.float().unsqueeze(1), size=(H, W), mode="nearest") > 0.5
    x_masked = x_rot.clone()
    x_masked[mask_px] = 0.0

    # Targets: (1) continuous fail density in block, (2) binary has_fail in block
    tgt_density = (fail_cnt / valid_cnt.clamp_min(1.0)).clamp(0.0, 1.0)
    tgt_any = (fail_cnt >= 1.0).float()

    # Inverse fail_ratio sample weight so low-density wafers (Scratch / none) get strong gradient
    fr = fail_px.sum(dim=(1, 2, 3)) / valid_px.sum(dim=(1, 2, 3)).clamp_min(1.0)
    w_wafer = 1.0 / (0.05 + fr)
    w_wafer = w_wafer / w_wafer.mean().clamp_min(1e-6)
    return x_masked, mask_blk.float(), tgt_density, tgt_any, w_wafer


# ---------------------------------------------------------------------------
# Mode 3 (k13.3): Density-Matched Rotational OR Self-Consistency (Idea 1)
# ---------------------------------------------------------------------------

class RotORSSLModel(nn.Module):
    """Vanilla ResNet-18 encoder + SSL-only SimCLR projector + Rotational-OR discriminator + Symmetry head."""

    def __init__(self, arch: str = "resnet18", proj_dim: int = 128):
        super().__init__()
        reset_model_globals()
        self.encoder, dim = _encoder(arch)
        self.dim = dim
        self.projector = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, proj_dim),
        )
        self.or_head = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )
        self.sym_head = nn.Sequential(
            nn.Linear(dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward_feat(self, x_in: torch.Tensor) -> torch.Tensor:
        return self.encoder(x_in)


@torch.no_grad()
def _rotate_by_angle(x: torch.Tensor, angles_deg: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbor rotate wafer batch [B, 1, H, W] by per-sample angles in degrees."""
    B, _, H, W = x.shape
    rad = angles_deg * (math.pi / 180.0)
    c, s = torch.cos(rad), torch.sin(rad)
    z = torch.zeros_like(c)
    theta = torch.stack([torch.stack([c, -s, z], dim=1), torch.stack([s, c, z], dim=1)], dim=1)
    grid = F.affine_grid(theta, (B, 1, H, W), align_corners=False)
    return F.grid_sample(x.float(), grid, mode="nearest", padding_mode="zeros", align_corners=False)


@torch.no_grad()
def make_rot_or_batch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create:
    - v1, v2: two rotation + hflip + mild grain-matched noise views for SimCLR anchor.
    - x_pair: either x_or (y_or=1) or density-matched x_matched (y_or=0) with identical fail_ratio.
    - y_or: [B] float in {0, 1}.
    - sym_excess: [B] float excess rotational IoU = IoU(x, x_rot) - p/(2-p) in [-0.5, 1.0].
    """
    B, _, H, W = x.shape
    device = x.device
    grain = estimate_die_grain(x)

    # Base randomized orientation
    x0 = A.rotate(x)
    fl = torch.rand(B, device=device) < 0.5
    if fl.any():
        x0 = x0.clone()
        x0[fl] = torch.flip(x0[fl], dims=[3])

    # Contrastive anchor views (center-preserving rotation + hflip + mild one-way noise)
    v1 = add_grain_matched_noise(A.rotate(x0), grain, torch.rand(B, device=device) * 0.03)
    v2 = A.rotate(x0)
    fl2 = torch.rand(B, device=device) < 0.5
    if fl2.any():
        v2 = v2.clone()
        v2[fl2] = torch.flip(v2[fl2], dims=[3])
    v2 = add_grain_matched_noise(v2, grain, torch.rand(B, device=device) * 0.03)

    # Rotational OR with angle in [45, 315] deg
    ang = 45.0 + torch.rand(B, device=device) * 270.0
    x_rot = _rotate_by_angle(x0, ang)
    valid = x0 > 0.5
    f0 = x0 > 1.5
    fr_rot = x_rot > 1.5
    union = valid & (f0 | fr_rot)
    inter = valid & (f0 & fr_rot)

    n_valid = valid.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    p = f0.float().sum(dim=(1, 2, 3)) / n_valid
    p_or = union.float().sum(dim=(1, 2, 3)) / n_valid

    # Excess rotational overlap over independent random noise baseline p / (2 - p)
    iou = inter.float().sum(dim=(1, 2, 3)) / union.float().sum(dim=(1, 2, 3)).clamp_min(1.0)
    rand_iou = p / (2.0 - p).clamp_min(1e-4)
    sym_excess = (iou - rand_iou).clamp(-0.5, 1.0)

    # Build x_or
    x_or = x0.clone()
    x_or[union] = 2.0

    # Build density-matched control x_matched with exact expected fail_ratio == p_or
    q = ((p_or - p) / (1.0 - p).clamp_min(1e-4)).clamp(0.0, 0.95)
    x_matched = add_grain_matched_noise(x0, grain, q)

    # Randomly choose x_or (1) vs x_matched (0) per wafer
    y_or = (torch.rand(B, device=device) < 0.5).float()
    x_pair = torch.where(y_or.view(B, 1, 1, 1) > 0.5, x_or, x_matched)
    return v1, v2, x_pair, y_or, sym_excess


def _nt_xent(z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
    z1 = F.normalize(z1.float(), dim=-1)
    z2 = F.normalize(z2.float(), dim=-1)
    logits = (z1 @ z2.T) / temp
    labels = torch.arange(len(z1), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


# ---------------------------------------------------------------------------
# Unified Phase 1 SSL Training Loop with Atomic Resume
# ---------------------------------------------------------------------------

def pretrain_k13(
    mode: str,
    ds: WM811K,
    sub: np.ndarray,
    args,
    device: torch.device,
    out_path: str,
) -> dict:
    meta = MODE_META[mode]
    set_seed(args.seed)
    B = args.batch_size
    steps = len(sub) // B
    total_steps = steps * args.ssl_epochs
    use_amp = device.type == "cuda"

    if mode in ("synth", "synth_hn", "synth_hn_edge", "synth_hn_scan_nosimclr"):
        model = SynthSSLModel(args.arch, use_sym_head=False, use_proj_head=False).to(device)
    elif mode in ("synth_sym", "synth_hn_sym"):
        model = SynthSSLModel(args.arch, use_sym_head=True, use_proj_head=False).to(device)
    elif mode in ("synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg"):
        model = SynthSSLModel(args.arch, use_sym_head=False, use_proj_head=True).to(device)
    elif mode == "inpaint":
        model = InpaintSSLModel(args.arch).to(device)
    elif mode == "rot_or":
        model = RotORSSLModel(args.arch).to(device)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: 0.5 * (1.0 + math.cos(math.pi * min(k, total_steps) / max(total_steps, 1)))
    )
    scaler = torch.amp.GradScaler(enabled=use_amp)

    ckpt_path = out_path + ".ckpt"
    start_ep = 1
    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if use_amp and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        print(f"--- Resuming {meta['tag']} ({mode}) from ep {start_ep}/{args.ssl_epochs} ---", flush=True)

    coords = _get_grid_coords(ds.size, device)
    rng = np.random.default_rng(args.seed)
    for _ in range(start_ep - 1):
        rng.permutation(sub)

    last_stats = {}
    for ep in range(start_ep, args.ssl_epochs + 1):
        model.train()
        t0 = time.time()
        perm = rng.permutation(sub)
        tot_loss = 0.0
        aux1_tot = 0.0
        aux2_tot = 0.0

        for s in range(steps):
            idx = np.sort(perm[s * B : (s + 1) * B])
            x = ds.fetch(idx, device)

            if mode in ("synth", "synth_hn", "synth_sym", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg"):
                use_hn = mode in ("synth_hn", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_hn_scan_nograin", "synth_hn_scan_nobg")
                use_edge = mode in ("synth_hn_edge", "synth_hn_edge_simclr")
                use_scan = mode in ("synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_hn_scan_nograin", "synth_hn_scan_nobg")
                use_donut = mode == "synth_hn_scan_donut"
                use_compact = mode == "synth_hn_scan_compact"
                use_csr = mode == "synth_csr_simclr"
                use_grain_snap = mode != "synth_hn_scan_nograin"
                eff_bg_max = 0.0 if mode == "synth_hn_scan_nobg" else args.bg_noise_max
                eff_loc_w = 0.0 if mode == "synth_hn_scan_noloc" else args.loc_weight
                x_in_raw, y_syn, actual_mask = inject_synthetic_defects(
                    x,
                    coords,
                    bg_noise_max=eff_bg_max,
                    hard_neg_clean=use_hn,
                    edge_refine=use_edge,
                    scanline_hn=use_scan,
                    donut_real=use_donut,
                    compact_loc=use_compact,
                    csr_hn=use_csr,
                    use_grain_snap=use_grain_snap,
                )
                tgt_loc = F.max_pool2d(actual_mask.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)  # [B, 6, 6]
                if mode in ("synth_sym", "synth_hn_sym"):
                    sym_tgt = compute_rot_sym_excess(x_in_raw)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        cls_logits, loc_logits, sym_pred = model(to_input(x_in_raw))
                    l_cls = F.cross_entropy(cls_logits.float(), y_syn)
                    l_bce = F.binary_cross_entropy_with_logits(loc_logits.float(), tgt_loc)
                    l_dice = _dice_loss_from_logits(loc_logits.float(), tgt_loc)
                    l_loc = l_bce + l_dice
                    l_sym = F.smooth_l1_loss(sym_pred.float(), sym_tgt)
                    loss = l_cls + eff_loc_w * l_loc + args.sym_weight * l_sym
                    a1, a2 = float(l_cls.item()), float(l_loc.item() + args.sym_weight * l_sym.item())
                elif mode in ("synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg"):
                    # Second view: random rotation + hflip + mild grain-matched noise on x_in_raw
                    with torch.no_grad():
                        g2 = estimate_die_grain(x_in_raw) if use_grain_snap else torch.ones(B, dtype=torch.long, device=device)
                        v2 = A.rotate(x_in_raw)
                        fl2 = torch.rand(B, device=device) < 0.5
                        if fl2.any():
                            v2 = v2.clone()
                            v2[fl2] = torch.flip(v2[fl2], dims=[3])
                        if eff_bg_max > 0.0:
                            v2 = add_grain_matched_noise(v2, g2, torch.rand(B, device=device) * eff_bg_max)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        cls_logits, loc_logits, z1 = model(to_input(x_in_raw))
                        z2 = model.forward_proj(to_input(v2))
                    l_cls = F.cross_entropy(cls_logits.float(), y_syn)
                    l_con = _nt_xent(z1, z2, temp=V3["ssl_temp"])
                    if eff_loc_w > 0.0:
                        l_bce = F.binary_cross_entropy_with_logits(loc_logits.float(), tgt_loc)
                        l_dice = _dice_loss_from_logits(loc_logits.float(), tgt_loc)
                        l_loc = l_bce + l_dice
                        loss = l_cls + eff_loc_w * l_loc + args.con_weight * l_con
                        a1, a2 = float(l_cls.item() + l_loc.item()), float(args.con_weight * l_con.item())
                    else:
                        loss = l_cls + args.con_weight * l_con
                        a1, a2 = float(l_cls.item()), float(args.con_weight * l_con.item())
                else:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        cls_logits, loc_logits = model(to_input(x_in_raw))
                    l_cls = F.cross_entropy(cls_logits.float(), y_syn)
                    l_bce = F.binary_cross_entropy_with_logits(loc_logits.float(), tgt_loc)
                    l_dice = _dice_loss_from_logits(loc_logits.float(), tgt_loc)
                    l_loc = l_bce + l_dice
                    loss = l_cls + eff_loc_w * l_loc
                    a1, a2 = float(l_cls.item()), float(l_loc.item())

            elif mode == "inpaint":
                x_masked, mask_blk, tgt_den, tgt_any, w_wafer = make_inpaint_batch(x, mask_ratio=args.mask_ratio)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    pred = model(to_input(x_masked)).float()  # [B, 2, 24, 24]
                bce_den = F.binary_cross_entropy_with_logits(pred[:, 0], tgt_den, reduction="none")
                bce_any = F.binary_cross_entropy_with_logits(pred[:, 1], tgt_any, reduction="none")
                denom = mask_blk.sum(dim=(1, 2)).clamp_min(1.0)
                l_den = ((bce_den * mask_blk).sum(dim=(1, 2)) / denom * w_wafer).mean()
                l_any = ((bce_any * mask_blk).sum(dim=(1, 2)) / denom * w_wafer).mean()
                loss = l_den + 0.5 * l_any
                a1, a2 = float(l_den.item()), float(l_any.item())

            else:  # rot_or
                v1, v2, x_pair, y_or, sym_excess = make_rot_or_batch(x)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    f1 = model.forward_feat(to_input(v1))
                    f2 = model.forward_feat(to_input(v2))
                    fp = model.forward_feat(to_input(x_pair))
                    z1 = model.projector(f1)
                    z2 = model.projector(f2)
                    or_logit = model.or_head(fp).squeeze(1)
                    sym_pred = model.sym_head(f1).squeeze(1)
                l_con = _nt_xent(z1, z2, temp=V3["ssl_temp"])
                l_or = F.binary_cross_entropy_with_logits(or_logit.float(), y_or)
                l_sym = F.smooth_l1_loss(sym_pred.float(), sym_excess)
                loss = l_con + 1.0 * l_or + 2.0 * l_sym
                a1, a2 = float(l_con.item()), float(l_or.item() + 2.0 * l_sym.item())

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {meta['tag']} ({mode}) at ep={ep}, step={s}: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            tot_loss += float(loss.item())
            aux1_tot += a1
            aux2_tot += a2

        dt = time.time() - t0
        last_stats = dict(
            epoch=ep,
            loss=round(tot_loss / steps, 4),
            aux1=round(aux1_tot / steps, 4),
            aux2=round(aux2_tot / steps, 4),
            sec=round(dt, 1),
        )
        print(
            f"[{meta['tag']} {mode}] ep {ep:02d}/{args.ssl_epochs} "
            f"loss={last_stats['loss']:.4f} (a1={last_stats['aux1']:.4f}, a2={last_stats['aux2']:.4f}) "
            f"{last_stats['sec']:.1f}s",
            flush=True,
        )

        # Atomic per-epoch resume checkpoint
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp_ck = ckpt_path + ".tmp"
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if use_amp else None,
                "stats": last_stats,
            },
            tmp_ck,
        )
        os.replace(tmp_ck, ckpt_path)

    # Save vanilla ResNet-18 encoder-only state_dict (identical format to ver3 / k12)
    enc_sd = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
    tmp_out = out_path + ".tmp"
    torch.save(enc_sd, tmp_out)
    os.replace(tmp_out, out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"--- saved {meta['tag']} encoder -> {out_path} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats


# ---------------------------------------------------------------------------
# Phase 2 FT + Frozen Probe + Geometry Audit + Die-Stratified Evaluation
# ---------------------------------------------------------------------------

def _make_ft_args(args, method_name: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        cmd="run",
        pkl="LSWMD.pkl",
        cache=args.cache,
        runs=args.runs,
        size=96,
        split_seed=0,
        frac=args.frac,
        seed=args.seed,
        arch=args.arch,
        batch_size=args.ft_batch_size,
        mu=4,
        lambda_u=0.217,
        tau_s=0.893,
        tau_c=0.493,
        lr=0.01,
        wd=3e-4,
        pretrain_epochs=100,
        epochs=180,
        weak="rotate",
        keep=False,
        method=method_name,
        switch_mask=None,
        cosine=False,
        ema=0.0,
        stage1_only=False,
        imagenet=False,
        ls_start=0.05,
        no_cutout=False,
        v3_weight="none",
        v3_nopl=True,
        v3_multicrop=False,
        v3_clusters=100,
        ssl_epochs=args.ssl_epochs,
        ft_epochs=args.ft_epochs,
        triplet=0.0,
        focal=0.0,
        none_w=1.0,
        scratch_w=1.0,
        sample_pow=0.0,
        label_smoothing=0.0,
        attn_wd=None,
        warmup_epochs=0,
        grad_clip=0.0,
        aux_belief_w=0.0,
        use_hflip=False,
        size_head=False,
        film=False,
        class_pool=False,
    )


def evaluate_frozen_encoder(
    enc_path: str, ds: WM811K, lab_idx: np.ndarray, device: torch.device, arch: str = "resnet18", tag: str = "k13.1"
) -> dict:
    reset_model_globals()
    enc, _ = _encoder(arch)
    sd = torch.load(enc_path, map_location="cpu", weights_only=True)
    enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
    enc = enc.to(device)
    y_l = torch.as_tensor(ds.labels[lab_idx], device=device)
    y_v_np = ds.labels[ds.val]
    y_t_np = ds.labels[ds.test]
    fl, fv, ft = (embed(enc, ds, idx, device) for idx in (lab_idx, ds.val, ds.test))
    knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
    knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
    lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
    lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
    print(
        f"[Frozen {tag}] kNN Val/Tst={knn_val['macro_f1']:.4f}/{knn_tst['macro_f1']:.4f} "
        f"(S={knn_val['scratch_f1']:.4f}/{knn_tst['scratch_f1']:.4f}) | "
        f"Lin(cw) Val/Tst={lin_cw['val_macro_mean']:.4f}/{lin_cw['test_macro_mean']:.4f} S={lin_cw['val_scratch_mean']:.4f} | "
        f"Lin(unw) Val/Tst={lin_unw['val_macro_mean']:.4f}/{lin_unw['test_macro_mean']:.4f} S={lin_unw['val_scratch_mean']:.4f}",
        flush=True,
    )
    return {
        "ckpt": enc_path,
        "knn_val": knn_val,
        "knn_test": knn_tst,
        "linear_cw_inv": lin_cw,
        "linear_unweighted": lin_unw,
    }


@torch.no_grad()
def evaluate_encoder_geometry(
    enc_path: str, ds: WM811K, device: torch.device, arch: str = "resnet18", tag: str = "k13.1"
) -> dict:
    reset_model_globals()
    enc, _ = _encoder(arch)
    sd = torch.load(enc_path, map_location="cpu", weights_only=True)
    enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")})
    enc = enc.to(device)
    val_idx = ds.val
    y_val = ds.labels[val_idx]
    fr_val = fail_ratio(ds)[val_idx]
    f = embed(enc, ds, val_idx, device).cpu()

    rng = np.random.default_rng(0)
    sub_f = f[rng.choice(len(f), min(2000, len(f)), replace=False)]
    pw_cos = sub_f @ sub_f.T
    mean_pw = float((pw_cos.sum() - len(sub_f)) / (len(sub_f) * (len(sub_f) - 1)))
    f_c = f - f.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(f_c)
    p = (sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()))
    top1_var = float((sv[0] ** 2) / (sv ** 2).sum())
    top5_var = float((sv[:5] ** 2).sum() / (sv ** 2).sum())
    z_std = float(f.std(0).mean())

    u, _, _ = torch.linalg.svd(f_c[: min(4000, len(f_c))], full_matrices=False)
    n_u = u.shape[0]
    pc1_r = abs(float(np.corrcoef(u[:, 0].numpy(), fr_val[:n_u])[0, 1]))
    pc2_r = abs(float(np.corrcoef(u[:, 1].numpy(), fr_val[:n_u])[0, 1]))

    c_none = F.normalize(f[y_val == 8].mean(0, keepdim=True), dim=-1)
    cos_none = (f @ c_none.T).squeeze(1).numpy()
    cos_to_none = {CLASSES[c]: round(float(cos_none[y_val == c].mean()), 4) for c in range(NUM_CLASSES)}
    c_cent = {c: F.normalize(f[y_val == c].mean(0, keepdim=True), dim=-1) for c in range(NUM_CLASSES)}
    margin_own_none = {}
    for c in range(NUM_CLASSES - 1):
        m = y_val == c
        own = float((f[m] @ c_cent[c].T).mean())
        to_n = float((f[m] @ c_none.T).mean())
        margin_own_none[CLASSES[c]] = round(own - to_n, 4)

    centroid_cos = {
        "Donut-Loc": round(float(c_cent[1] @ c_cent[4].T), 4),
        "Donut-Center": round(float(c_cent[1] @ c_cent[0].T), 4),
        "Scratch-none": round(float(c_cent[6] @ c_cent[8].T), 4),
        "NearFull-none": round(float(c_cent[7] @ c_cent[8].T), 4),
    }
    geom = {
        "mean_pw_cos": round(mean_pw, 4),
        "z_std": round(z_std, 4),
        "eff_rank": round(eff_rank, 2),
        "top1_var": round(top1_var, 4),
        "top5_var": round(top5_var, 4),
        "abs_corr_pc1_fail_ratio": round(pc1_r, 4),
        "abs_corr_pc2_fail_ratio": round(pc2_r, 4),
        "cos_to_none_center": cos_to_none,
        "margin_own_minus_none": margin_own_none,
        "centroid_cos": centroid_cos,
    }
    print(
        f"[Geometry {tag}] mean_pw_cos={geom['mean_pw_cos']:.4f} z_std={geom['z_std']:.4f} "
        f"eff_rank={geom['eff_rank']:.1f}/512 top1={geom['top1_var']:.3f} top5={geom['top5_var']:.3f} "
        f"|corr(PC1,fr)|={geom['abs_corr_pc1_fail_ratio']:.3f} PC2={geom['abs_corr_pc2_fail_ratio']:.3f} "
        f"cos(S,n)={centroid_cos['Scratch-none']:.4f}",
        flush=True,
    )
    return geom


def evaluate_ft_stratified(
    run_dir: str,
    ds: WM811K,
    dies_val: np.ndarray | None,
    dies_test: np.ndarray | None,
    device: torch.device,
    arch: str = "resnet18",
) -> dict:
    reset_model_globals()
    model = build_model(arch, NUM_CLASSES)
    ckpt = os.path.join(run_dir, "best.pt")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    model = model.to(device)
    pv = _predict_ft_model(model, ds, ds.val, device)
    pt = _predict_ft_model(model, ds, ds.test, device)
    entry = {
        "run_dir": run_dir,
        "val_strat": _stratify_metrics(ds.labels[ds.val], pv, dies_val),
        "test_strat": _stratify_metrics(ds.labels[ds.test], pt, dies_test),
    }
    mjson = os.path.join(run_dir, "metrics.json")
    if os.path.exists(mjson):
        with open(mjson, encoding="utf-8") as fh:
            mj = json.load(fh)
        entry["best_epoch"] = mj.get("best_epoch")
    va = entry["val_strat"]["all"]
    ta = entry["test_strat"]["all"]
    msg = (
        f"[FT {os.path.basename(run_dir)}] "
        f"Val={va['macro_f1']:.4f}(S={va['scratch_f1']:.4f}, S->n={va['s_to_none']}, n->S={va['none_to_s']}) | "
        f"Test={ta['macro_f1']:.4f}(S={ta['scratch_f1']:.4f}, S->n={ta['s_to_none']}, n->S={ta['none_to_s']})"
    )
    if "small_lt1200" in entry["test_strat"]:
        sm = entry["test_strat"]["small_lt1200"]
        lg = entry["test_strat"]["large_ge1200"]
        msg += f" | Tst<1200={sm['macro_f1']:.4f}(S={sm['scratch_f1']:.4f}) Tst>=1200={lg['macro_f1']:.4f}(S={lg['scratch_f1']:.4f})"
    print(msg, flush=True)
    return entry


# ---------------------------------------------------------------------------
# Smoke Test (works on CPU or CUDA, in-memory only)
# ---------------------------------------------------------------------------

def run_smoke_test(args, device: torch.device) -> None:
    print(f"=== k13 Smoke Test (mode={args.mode}, device={device}) ===", flush=True)
    set_seed(args.seed)
    B, H, W = 16, 96, 96
    coords = _get_grid_coords(H, device)
    yy, xx, rr, _ = coords
    # Synthetic realistic-like wafer batch on CPU/CUDA (disk radius 0.95, 8% random fails)
    disk = rr <= 0.95
    x = torch.zeros((B, 1, H, W), dtype=torch.float32, device=device)
    x[:, 0, disk] = 1.0
    rand_fail = (torch.rand(B, 1, H, W, device=device) < 0.08) & disk.view(1, 1, H, W)
    x[rand_fail] = 2.0

    modes = ["synth", "synth_hn", "synth_sym", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg", "inpaint", "rot_or"] if args.mode == "all" else [args.mode]
    for m in modes:
        if m in ("synth", "synth_hn", "synth_sym", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg"):
            use_hn = m in ("synth_hn", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_hn_scan_nograin", "synth_hn_scan_nobg")
            use_sym = m in ("synth_sym", "synth_hn_sym")
            use_proj = m in ("synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg")
            use_edge = m in ("synth_hn_edge", "synth_hn_edge_simclr")
            use_scan = m in ("synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_hn_scan_nograin", "synth_hn_scan_nobg")
            use_donut = m == "synth_hn_scan_donut"
            use_compact = m == "synth_hn_scan_compact"
            use_csr = m == "synth_csr_simclr"
            use_grain_snap = m != "synth_hn_scan_nograin"
            eff_bg_max = 0.0 if m == "synth_hn_scan_nobg" else args.bg_noise_max
            eff_loc_w = 0.0 if m == "synth_hn_scan_noloc" else args.loc_weight
            model = SynthSSLModel(args.arch, use_sym_head=use_sym, use_proj_head=use_proj).to(device)
            x_out, y_syn, actual = inject_synthetic_defects(
                x,
                coords,
                bg_noise_max=eff_bg_max,
                hard_neg_clean=use_hn,
                edge_refine=use_edge,
                scanline_hn=use_scan,
                donut_real=use_donut,
                compact_loc=use_compact,
                csr_hn=use_csr,
                use_grain_snap=use_grain_snap,
            )
            tgt_loc = F.max_pool2d(actual.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
            if use_sym:
                sym_t = compute_rot_sym_excess(x_out)
                cls_l, loc_l, sym_p = model(to_input(x_out))
                loss = (
                    F.cross_entropy(cls_l, y_syn)
                    + eff_loc_w * (F.binary_cross_entropy_with_logits(loc_l, tgt_loc) + _dice_loss_from_logits(loc_l, tgt_loc))
                    + args.sym_weight * F.smooth_l1_loss(sym_p, sym_t)
                )
            elif use_proj:
                cls_l, loc_l, z1 = model(to_input(x_out))
                z2 = model.forward_proj(to_input(A.rotate(x_out)))
                l_loc_part = (F.binary_cross_entropy_with_logits(loc_l, tgt_loc) + _dice_loss_from_logits(loc_l, tgt_loc)) if eff_loc_w > 0.0 else 0.0
                loss = (
                    F.cross_entropy(cls_l, y_syn)
                    + eff_loc_w * l_loc_part
                    + args.con_weight * _nt_xent(z1, z2, temp=V3["ssl_temp"])
                )
            else:
                cls_l, loc_l = model(to_input(x_out))
                loss = F.cross_entropy(cls_l, y_syn) + eff_loc_w * (
                    F.binary_cross_entropy_with_logits(loc_l, tgt_loc) + _dice_loss_from_logits(loc_l, tgt_loc)
                )
            assert actual[x_out[:, 0] < 0.5].sum().item() == 0, "Injection leaked outside wafer!"
            n_inj = int((y_syn > 0).sum().item())
            print(f"[smoke {m}] n_inj={n_inj}/{B} mean_flipped={actual.sum(dim=(1,2)).mean().item():.1f} loss={loss.item():.4f}", flush=True)
        elif m == "inpaint":
            model = InpaintSSLModel(args.arch).to(device)
            x_m, mask_blk, tgt_den, tgt_any, w_w = make_inpaint_batch(x, mask_ratio=args.mask_ratio)
            pred = model(to_input(x_m))
            denom = mask_blk.sum(dim=(1, 2)).clamp_min(1.0)
            l_den = ((F.binary_cross_entropy_with_logits(pred[:, 0], tgt_den, reduction="none") * mask_blk).sum(dim=(1, 2)) / denom * w_w).mean()
            l_any = ((F.binary_cross_entropy_with_logits(pred[:, 1], tgt_any, reduction="none") * mask_blk).sum(dim=(1, 2)) / denom * w_w).mean()
            loss = l_den + 0.5 * l_any
            print(f"[smoke inpaint] masked_blks={mask_blk.sum(dim=(1,2)).mean().item():.1f} loss={loss.item():.4f}", flush=True)
        elif m == "rot_or":
            model = RotORSSLModel(args.arch).to(device)
            v1, v2, x_p, y_or, sym = make_rot_or_batch(x)
            f1 = model.forward_feat(to_input(v1))
            f2 = model.forward_feat(to_input(v2))
            fp = model.forward_feat(to_input(x_p))
            loss = (
                _nt_xent(model.projector(f1), model.projector(f2), temp=V3["ssl_temp"])
                + F.binary_cross_entropy_with_logits(model.or_head(fp).squeeze(1), y_or)
                + 2.0 * F.smooth_l1_loss(model.sym_head(f1).squeeze(1), sym)
            )
            print(f"[smoke rot_or] sym_mean={sym.mean().item():.4f} loss={loss.item():.4f}", flush=True)

        assert torch.isfinite(loss), f"Non-finite smoke loss in {m}"
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"Zero encoder grad in {m}"

        # Verify vanilla ResNet-18 state_dict compatibility
        reset_model_globals()
        ft_model = build_model(args.arch, NUM_CLASSES)
        missing = ft_model.load_state_dict(model.encoder.state_dict(), strict=False)
        assert set(missing.missing_keys) == {"fc.weight", "fc.bias"}, f"Bad encoder keys in {m}: {missing}"
        print(f"[smoke {m}] grad_norm={g_norm:.3f} vanilla_resnet18_compat=OK", flush=True)

    print("=== All k13 smoke checks PASSED ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["synth", "synth_hn", "synth_sym", "synth_hn_sym", "synth_hn_edge", "synth_hn_simclr", "synth_hn_edge_simclr", "synth_hn_scanline_simclr", "synth_hn_scan_donut", "synth_hn_scan_compact", "synth_hn_scan_nosimclr", "synth_hn_scan_noloc", "synth_nohn_simclr", "synth_csr_simclr", "synth_hn_scan_nograin", "synth_hn_scan_nobg", "inpaint", "rot_or", "all"], required=True)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--runs", default="runs")
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ft_batch_size", type=int, default=256)
    p.add_argument("--ft_dir_suffix", default="")
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=30)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--bg_noise_max", type=float, default=0.04)
    p.add_argument("--loc_weight", type=float, default=1.0)
    p.add_argument("--sym_weight", type=float, default=1.0)
    p.add_argument("--con_weight", type=float, default=0.25)
    p.add_argument("--mask_ratio", type=float, default=0.35)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if args.smoke_test:
        run_smoke_test(args, device)
        return

    assert args.mode in MODE_META, "Use --mode synth|inpaint|rot_or for training runs."
    meta = MODE_META[args.mode]
    tag = meta["tag"]
    slug = meta["slug"]
    out_json = args.out or os.path.join(REPO_ROOT, "results", f"{slug}_eval.json")

    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, args.seed)
    sub_path = os.path.join(args.cache, "ver3", "ssl_subset_random.npy")
    if os.path.exists(sub_path):
        sub = np.load(sub_path)
    else:
        sub, _ = selfsup.select_subset(ds, V3["r0"], V3["n_sub"], args.seed)
        os.makedirs(os.path.dirname(sub_path), exist_ok=True)
        np.save(sub_path, sub)

    dies_val = dies_test = None
    if args.dies and os.path.exists(args.dies):
        dies = np.load(args.dies)
        if dies.ndim == 2:
            dies = dies[:, 2]
        dies_val = dies[ds.val]
        dies_test = dies[ds.test]

    enc_path = os.path.join(
        args.cache,
        "ver3",
        "runs",
        args.arch,
        f"p{args.frac:g}",
        f"seed{args.seed}",
        f"{slug}_e{args.ssl_epochs}.pt",
    )
    ft_dir = os.path.join(
        args.runs,
        args.arch,
        f"p{args.frac:g}",
        f"seed{args.seed}",
        f"{tag}_ssl{args.ssl_epochs}_ft{args.ft_epochs}{args.ft_dir_suffix}",
    )

    t_start = time.time()
    ssl_stats = {}
    if not os.path.exists(enc_path):
        print(f"=== Phase 1 SSL: {tag} ({meta['desc']}) -> {enc_path} ===", flush=True)
        ssl_stats = pretrain_k13(args.mode, ds, sub, args, device, enc_path)
    else:
        print(f"=== Reusing existing SSL encoder: {enc_path} ===", flush=True)

    frozen = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch=args.arch, tag=tag)
    geometry = evaluate_encoder_geometry(enc_path, ds, device, arch=args.arch, tag=tag)

    ft_done = os.path.join(ft_dir, "done")
    ft_metrics = os.path.join(ft_dir, "metrics.json")
    if not (os.path.exists(ft_done) or os.path.exists(ft_metrics)):
        print(f"=== Phase 2 Vanilla FT: {tag} -> {ft_dir} ===", flush=True)
        reset_model_globals()
        ft_args = _make_ft_args(args, tag)
        selfsup.finetune(ds, lab_idx, sub, enc_path, ft_args, ft_dir, device)
    else:
        print(f"=== Reusing completed FT run: {ft_dir} ===", flush=True)

    ft_eval = evaluate_ft_stratified(ft_dir, ds, dies_val, dies_test, device, arch=args.arch)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    summary = {
        "mode": args.mode,
        "tag": tag,
        "desc": meta["desc"],
        "frac": args.frac,
        "seed": args.seed,
        "ssl_epochs": args.ssl_epochs,
        "ft_epochs": args.ft_epochs,
        "ssl_stats": ssl_stats,
        "frozen": frozen,
        "geometry": geometry,
        "ft": ft_eval,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"=== Saved full evaluation -> {out_json} (total {summary['elapsed_min']} min) ===", flush=True)


if __name__ == "__main__":
    main()
