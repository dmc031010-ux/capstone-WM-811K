"""General / Domain-Agnostic SSL Experiments (k14.1 & k14.2) for WM-811K.

Tests two domain-agnostic SSL principles with ZERO WM-811K class shapes (no Center/Donut/Edge-Ring/Edge-Loc):
  - k14.1 (--mode agnostic3):   Class-Agnostic 3-Way Primitive SSL
                                (0: Unstructured Noise / Hard-Neg distractors,
                                 1: Generic 1D Connected Curve,
                                 2: Generic 2D Localized Blob)
                                + 6x6 dense residual localization + center-preserving 2-view SimCLR.
  - k14.2 (--mode simclr_asym): Pure 0-Synthetic Asymmetric-Noise SimCLR
                                (center-preserving rotate+hflip + asymmetric one-way 1->2 grain-matched
                                 background noise: view1 0..2% vs view2 4..12%, zero synthetic shapes).

Both use vanilla 1-channel ResNet-18, identical 100k unlabeled subset (seed=0), 50 SSL epochs,
Frozen Probe + Geometry Audit, and exact unmodified ver3 default FT (bs=256, 3x30=90ep, raw argmax).
"""

from __future__ import annotations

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_k13_ssl import (
    SynthSSLModel,
    _dice_loss_from_logits,
    _get_grid_coords,
    _make_ft_args,
    _nt_xent,
    add_grain_matched_noise,
    estimate_die_grain,
    evaluate_encoder_geometry,
    evaluate_frozen_encoder,
    evaluate_ft_stratified,
    reset_model_globals,
    snap_mask_to_grain,
)
from wafer import augment as A
from wafer import selfsup
from wafer.data import NUM_CLASSES, WM811K
from wafer.engine import set_seed
from wafer.models import build_model, to_input
from wafer.selfsup import V3, _encoder

MODE_META = {
    "agnostic3": dict(
        tag="k14.1",
        slug="k14_1_agnostic3",
        desc="Class-Agnostic 3-Way Primitive SSL (Noise / 1D-Curve / 2D-Blob + 6x6 Loc + 2-View SimCLR)",
    ),
    "simclr_asym": dict(
        tag="k14.2",
        slug="k14_2_simclr_asym",
        desc="Pure 0-Synthetic Center-Preserving SimCLR + Asymmetric One-Way 1->2 Noise",
    ),
    "agnostic3_csr": dict(
        tag="k14.3",
        slug="k14_3_agnostic3_csr",
        desc="Class-Agnostic 3-Way SSL with Textbook CSR/Bernoulli Count-Matched Null (0 Hand-Crafted Distractors)",
    ),
}

AGNOSTIC_PROBS = torch.tensor([0.35, 0.325, 0.325], dtype=torch.float32)


@torch.no_grad()
def inject_agnostic_primitives(
    x: torch.Tensor,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bg_noise_max: float = 0.04,
    null_mode: str = "heuristics",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inject domain-agnostic geometric primitives (0: Noise, 1: 1D Curve, 2: 2D Blob) onto real wafers.

    null_mode:
      - 'heuristics' (k14.1): hand-crafted stubs / specks / scanline distractors on 60% of class-0.
      - 'csr'        (k14.3): exact textbook Complete Spatial Randomness (i.i.d. Bernoulli) noise
                              whose expected flipped pixel count is matched to the batch's own
                              structured primitives (y_prim > 0). Zero hand-crafted distractors.
    """
    yy, xx, rr, _ = coords
    B, _, H, W = x.shape
    device = x.device

    # Center-preserving orientation randomization
    x_rot = A.rotate(x)
    flip_mask = torch.rand(B, device=device) < 0.5
    if flip_mask.any():
        x_rot = x_rot.clone()
        x_rot[flip_mask] = torch.flip(x_rot[flip_mask], dims=[3])

    grain = estimate_die_grain(x_rot)
    bg_rates = torch.rand(B, device=device) * bg_noise_max
    x_base = add_grain_matched_noise(x_rot, grain, bg_rates)

    y_prim = torch.multinomial(AGNOSTIC_PROBS.to(device), num_samples=B, replacement=True)
    raw_mask = torch.zeros((B, H, W), dtype=torch.float32, device=device)

    # --- Primitive 1: Generic 1D Connected Curve (quadratic Bezier with random breaks) ---
    idx_c = (y_prim == 1).nonzero(as_tuple=True)[0]
    if len(idx_c) > 0:
        ns = len(idx_c)
        ang0 = torch.rand(ns, device=device) * (2.0 * math.pi)
        rad0 = torch.sqrt(torch.rand(ns, device=device)) * 0.80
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
        b_arange = torch.arange(ns, device=device).view(ns, 1).expand(ns, 96)
        s_mask[b_arange[keep_pts], iy[keep_pts], ix[keep_pts]] = 1.0
        raw_mask[idx_c] = s_mask

    # --- Primitive 2: Generic 2D Localized Blob (random center/scale/aspect anywhere in disk) ---
    idx_b = (y_prim == 2).nonzero(as_tuple=True)[0]
    if len(idx_b) > 0:
        nb = len(idx_b)
        ang = torch.rand(nb, device=device) * (2.0 * math.pi)
        # Uniform area over r in [0, 0.85] -> naturally covers center, interior, and rim without class rules
        rad = torch.sqrt(torch.rand(nb, device=device)) * 0.85
        cx = (rad * torch.cos(ang)).view(nb, 1, 1)
        cy = (rad * torch.sin(ang)).view(nb, 1, 1)
        rot_a = torch.rand(nb, device=device).view(nb, 1, 1) * math.pi
        sx = (0.10 + torch.rand(nb, device=device) * 0.32).view(nb, 1, 1)
        sy = (0.08 + torch.rand(nb, device=device) * 0.24).view(nb, 1, 1)
        dx = xx.unsqueeze(0) - cx
        dy = yy.unsqueeze(0) - cy
        u = dx * torch.cos(rot_a) + dy * torch.sin(rot_a)
        v = -dx * torch.sin(rot_a) + dy * torch.cos(rot_a)
        ell = (u / sx) ** 2 + (v / sy) ** 2 <= 1.0
        fill = (0.30 + torch.rand(nb, device=device) * 0.45).view(nb, 1, 1)
        raw_mask[idx_b] = (ell & (torch.rand(nb, H, W, device=device) < fill)).float()

    snapped = snap_mask_to_grain(raw_mask, grain)
    base_pass = (x_base[:, 0] > 0.5) & (x_base[:, 0] < 1.5)
    actual_flip = snapped & base_pass
    x_out = x_base.clone()
    x_out[:, 0][actual_flip] = 2.0

    # Visibility consistency
    n_flipped = actual_flip.sum(dim=(1, 2))
    invisible = (y_prim > 0) & (n_flipped < 8)
    if invisible.any():
        y_prim = y_prim.clone()
        y_prim[invisible] = 0
        actual_flip = actual_flip.clone()
        actual_flip[invisible] = False

    # --- Primitive 0 Hard Negatives (60% of class-0) ---
    idx_c0 = (y_prim == 0).nonzero(as_tuple=True)[0]
    if len(idx_c0) > 0:
        idx_hn = idx_c0[torch.rand(len(idx_c0), device=device) < 0.60]
        if len(idx_hn) > 0:
            nh = len(idx_hn)
            if null_mode == "csr":
                # Textbook Complete Spatial Randomness (i.i.d. Bernoulli) matched to batch's structured flip counts
                pos_counts = n_flipped[y_prim > 0]
                if len(pos_counts) > 0:
                    pick = torch.randint(0, len(pos_counts), (nh,), device=device)
                    target_k = pos_counts[pick].float()
                else:
                    target_k = torch.full((nh,), 64.0, device=device)
                pass_hn = (x_out[idx_hn, 0] > 0.5) & (x_out[idx_hn, 0] < 1.5)
                n_pass = pass_hn.float().sum(dim=(1, 2)).clamp_min(1.0)
                g_hn = grain[idx_hn].float().clamp_min(1.0)
                # Divide by g^2 so expected flipped pixels after grain snapping matches target_k
                p_bern = (target_k / (n_pass * g_hn * g_hn)).clamp(0.0, 0.35).view(nh, 1, 1)
                hn_mask = (torch.rand(nh, H, W, device=device) < p_bern).float()
                snapped_hn = snap_mask_to_grain(hn_mask, grain[idx_hn])
                out_hn = x_out[idx_hn]
                out_hn[:, 0][snapped_hn & pass_hn] = 2.0
                x_out[idx_hn] = out_hn
            else:
                hn_mask = torch.zeros((nh, H, W), dtype=torch.float32, device=device)
                u_hn = torch.rand(nh, device=device)
                is_stub = u_hn < 0.35
                is_speck = (u_hn >= 0.35) & (u_hn < 0.70)
                is_scan = u_hn >= 0.70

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
                pass_hn = (x_out[idx_hn, 0] > 0.5) & (x_out[idx_hn, 0] < 1.5)
                out_hn = x_out[idx_hn]
                out_hn[:, 0][snapped_hn & pass_hn] = 2.0
                x_out[idx_hn] = out_hn

    return x_out, y_prim, actual_flip.float()


class PureSimCLRModel(nn.Module):
    """Vanilla ResNet-18 encoder + standard SimCLR projection head."""

    def __init__(self, arch: str = "resnet18"):
        super().__init__()
        reset_model_globals()
        self.encoder, dim = _encoder(arch)
        self.proj_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        return self.proj_head(self.encoder(x_in))


@torch.no_grad()
def make_asym_simclr_views(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Center-preserving rotate+hflip + asymmetric one-way 1->2 grain-matched noise (0..2% vs 4..12%)."""
    B = x.shape[0]
    device = x.device
    grain = estimate_die_grain(x)

    def _orient(t: torch.Tensor) -> torch.Tensor:
        out = A.rotate(t)
        fl = torch.rand(B, device=device) < 0.5
        if fl.any():
            out = out.clone()
            out[fl] = torch.flip(out[fl], dims=[3])
        return out

    v1 = add_grain_matched_noise(_orient(x), grain, torch.rand(B, device=device) * 0.02)
    v2 = add_grain_matched_noise(_orient(x), grain, 0.04 + torch.rand(B, device=device) * 0.08)
    return v1, v2


def pretrain_k14(mode: str, ds: WM811K, sub: np.ndarray, args, device: torch.device, out_path: str) -> dict:
    meta = MODE_META[mode]
    set_seed(args.seed)
    B = args.batch_size
    steps = len(sub) // B
    total_steps = steps * args.ssl_epochs
    use_amp = device.type == "cuda"

    if mode in ("agnostic3", "agnostic3_csr"):
        model = SynthSSLModel(args.arch, num_synth_classes=3, use_sym_head=False, use_proj_head=True).to(device)
    elif mode == "simclr_asym":
        model = PureSimCLRModel(args.arch).to(device)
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
        tot_loss = tot_a1 = tot_a2 = 0.0

        for s in range(steps):
            idx = np.sort(perm[s * B : (s + 1) * B])
            x = ds.fetch(idx, device)

            if mode in ("agnostic3", "agnostic3_csr"):
                nm = "csr" if mode == "agnostic3_csr" else "heuristics"
                x_in_raw, y_prim, actual_mask = inject_agnostic_primitives(
                    x, coords, bg_noise_max=args.bg_noise_max, null_mode=nm
                )
                tgt_loc = F.max_pool2d(actual_mask.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
                with torch.no_grad():
                    g2 = estimate_die_grain(x_in_raw)
                    v2 = A.rotate(x_in_raw)
                    fl2 = torch.rand(B, device=device) < 0.5
                    if fl2.any():
                        v2 = v2.clone()
                        v2[fl2] = torch.flip(v2[fl2], dims=[3])
                    v2 = add_grain_matched_noise(v2, g2, torch.rand(B, device=device) * args.bg_noise_max)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    cls_logits, loc_logits, z1 = model(to_input(x_in_raw))
                    z2 = model.forward_proj(to_input(v2))
                l_cls = F.cross_entropy(cls_logits.float(), y_prim)
                l_loc = F.binary_cross_entropy_with_logits(loc_logits.float(), tgt_loc) + _dice_loss_from_logits(
                    loc_logits.float(), tgt_loc
                )
                l_con = _nt_xent(z1, z2, temp=V3["ssl_temp"])
                loss = l_cls + args.loc_weight * l_loc + args.con_weight * l_con
                a1, a2 = float(l_cls.item() + l_loc.item()), float(args.con_weight * l_con.item())
            else:  # simclr_asym
                v1, v2 = make_asym_simclr_views(x)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    z1 = model(to_input(v1))
                    z2 = model(to_input(v2))
                loss = _nt_xent(z1, z2, temp=V3["ssl_temp"])
                a1, a2 = float(loss.item()), 0.0

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {meta['tag']} at ep={ep}, step={s}: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

            tot_loss += float(loss.item())
            tot_a1 += a1
            tot_a2 += a2

        dt = time.time() - t0
        last_stats = dict(
            epoch=ep,
            loss=round(tot_loss / steps, 4),
            aux1=round(tot_a1 / steps, 4),
            aux2=round(tot_a2 / steps, 4),
            sec=round(dt, 1),
        )
        print(
            f"[{meta['tag']} {mode}] ep {ep:02d}/{args.ssl_epochs} "
            f"loss={last_stats['loss']:.4f} (a1={last_stats['aux1']:.4f}, a2={last_stats['aux2']:.4f}) "
            f"{last_stats['sec']:.1f}s",
            flush=True,
        )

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

    enc_sd = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
    tmp_out = out_path + ".tmp"
    torch.save(enc_sd, tmp_out)
    os.replace(tmp_out, out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"--- saved {meta['tag']} encoder -> {out_path} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats


def run_smoke_test(args, device: torch.device) -> None:
    print(f"=== k14 Smoke Test (mode={args.mode}, device={device}) ===", flush=True)
    set_seed(args.seed)
    B, H, W = 16, 96, 96
    coords = _get_grid_coords(H, device)
    _, _, rr, _ = coords
    disk = rr <= 0.95
    x = torch.zeros((B, 1, H, W), dtype=torch.float32, device=device)
    x[:, 0, disk] = 1.0
    x[(torch.rand(B, 1, H, W, device=device) < 0.08) & disk.view(1, 1, H, W)] = 2.0

    modes = ["agnostic3", "agnostic3_csr", "simclr_asym"] if args.mode == "all" else [args.mode]
    for m in modes:
        if m in ("agnostic3", "agnostic3_csr"):
            model = SynthSSLModel(args.arch, num_synth_classes=3, use_sym_head=False, use_proj_head=True).to(device)
            nm = "csr" if m == "agnostic3_csr" else "heuristics"
            x_out, y_p, actual = inject_agnostic_primitives(x, coords, bg_noise_max=args.bg_noise_max, null_mode=nm)
            tgt_loc = F.max_pool2d(actual.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
            cls_l, loc_l, z1 = model(to_input(x_out))
            z2 = model.forward_proj(to_input(A.rotate(x_out)))
            loss = (
                F.cross_entropy(cls_l, y_p)
                + args.loc_weight * (F.binary_cross_entropy_with_logits(loc_l, tgt_loc) + _dice_loss_from_logits(loc_l, tgt_loc))
                + args.con_weight * _nt_xent(z1, z2, temp=V3["ssl_temp"])
            )
            assert actual[x_out[:, 0] < 0.5].sum().item() == 0, "Leaked outside wafer!"
        else:
            model = PureSimCLRModel(args.arch).to(device)
            v1, v2 = make_asym_simclr_views(x)
            loss = _nt_xent(model(to_input(v1)), model(to_input(v2)), temp=V3["ssl_temp"])
        assert torch.isfinite(loss), f"Non-finite loss in {m}"
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None)
        assert g_norm > 0.0, f"Zero grad in {m}"
        reset_model_globals()
        ft_model = build_model(args.arch, NUM_CLASSES)
        missing = ft_model.load_state_dict(model.encoder.state_dict(), strict=False)
        assert set(missing.missing_keys) == {"fc.weight", "fc.bias"}, f"Bad encoder keys: {missing}"
        print(f"[smoke {m}] loss={loss.item():.4f} grad_norm={g_norm:.3f} vanilla_resnet18_compat=OK", flush=True)
    print("=== All k14 smoke checks PASSED ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["agnostic3", "agnostic3_csr", "simclr_asym", "all"], required=True)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--runs", default="runs")
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ft_batch_size", type=int, default=256)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=30)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--bg_noise_max", type=float, default=0.04)
    p.add_argument("--loc_weight", type=float, default=1.0)
    p.add_argument("--con_weight", type=float, default=0.25)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if args.smoke_test:
        run_smoke_test(args, device)
        return

    assert args.mode in MODE_META
    meta = MODE_META[args.mode]
    tag, slug = meta["tag"], meta["slug"]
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
        args.cache, "ver3", "runs", args.arch, f"p{args.frac:g}", f"seed{args.seed}", f"{slug}_e{args.ssl_epochs}.pt"
    )
    ft_dir = os.path.join(
        args.runs, args.arch, f"p{args.frac:g}", f"seed{args.seed}", f"{tag}_ssl{args.ssl_epochs}_ft{args.ft_epochs}"
    )

    t_start = time.time()
    ssl_stats = {}
    if not os.path.exists(enc_path):
        print(f"=== Phase 1 SSL: {tag} ({meta['desc']}) -> {enc_path} ===", flush=True)
        ssl_stats = pretrain_k14(args.mode, ds, sub, args, device, enc_path)
    else:
        print(f"=== Reusing existing SSL encoder: {enc_path} ===", flush=True)

    frozen = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch=args.arch, tag=tag)
    geometry = evaluate_encoder_geometry(enc_path, ds, device, arch=args.arch, tag=tag)

    ft_done = os.path.join(ft_dir, "done")
    ft_metrics = os.path.join(ft_dir, "metrics.json")
    if not (os.path.exists(ft_done) or os.path.exists(ft_metrics)):
        print(f"=== Phase 2 Vanilla FT (bs={args.ft_batch_size}): {tag} -> {ft_dir} ===", flush=True)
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
        "ft_batch_size": args.ft_batch_size,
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
