"""Null-Basket Prototype SSL (k12.1) & Empty-Basket Classifier (k12.2) for WM-811K.

Implements the 3-part Null-Basket principle with zero extra backbone modules (vanilla 1-ch ResNet-18):
  1. Finite baskets instead of point-to-point repulsion:
     1 Empty Basket (basket 0, target prior pi_0=0.75) + K=24 Defect Baskets (uniform prior 0.25/24)
     assigned via Prior-Constrained Sinkhorn-Knopp.
  2. Perturbation-invariant basket assignment across swapped full perturbed views
     (rotate + hflip + whole_wafer_scale_noise) and complementary 6x6 checker-masked views + average.
  3. Empty Basket = none:
     Phase 2 Run 1 (k12.1): vanilla 9-way linear FT via selfsup.finetune (single-variable SSL ablation).
     Phase 2 Run 2 (k12.2): same SSL encoder + NullBasketHead (no prototype vector for 'none';
                            scalar learnable Empty-Basket threshold only).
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
from wafer.engine import BalancedSampler, _Tracker, set_seed
from wafer.models import build_model, to_input
from wafer.selfsup import V3, _encoder, embed, fail_ratio, kmeans


def reset_model_globals() -> None:
    """Force vanilla 1-channel ResNet-18 configuration before constructing any model."""
    wmodels.INPUT_DILATE = 0
    wmodels.IMAGENET = False
    wmodels.SOFT_STEM = False
    wmodels.USE_SA = False
    wmodels.POOL_MODE = None


class NullBasketSSLModel(nn.Module):
    """SSL-only wrapper: vanilla encoder + 2-layer projector + (1 Empty + K Defect) unit prototypes."""

    def __init__(
        self,
        arch: str = "resnet18",
        proj_dim: int = 128,
        n_defect_baskets: int = 24,
        fixed_orth: bool = False,
        proj_bn: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        reset_model_globals()
        self.encoder, dim = _encoder(arch)
        self.dim = dim
        self.proj_dim = proj_dim
        self.n_defect_baskets = n_defect_baskets
        self.fixed_orth = bool(fixed_orth)
        if proj_bn:
            self.projector = nn.Sequential(
                nn.Linear(dim, dim, bias=False),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, proj_dim, bias=False),
                nn.BatchNorm1d(proj_dim, affine=True),
            )
        else:
            self.projector = nn.Sequential(
                nn.Linear(dim, dim, bias=False),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, proj_dim),
            )
        if self.fixed_orth:
            assert 1 + n_defect_baskets == proj_dim, (
                f"fixed_orth requires 1 + n_defect_baskets == proj_dim, got {1 + n_defect_baskets} vs {proj_dim}"
            )
            g = torch.Generator().manual_seed(seed)
            q_mat, _ = torch.linalg.qr(torch.randn(proj_dim, proj_dim, generator=g))
            self.register_buffer("prototypes", q_mat.T.contiguous())
        else:
            self.prototypes = nn.Parameter(torch.empty(1 + n_defect_baskets, proj_dim))
            nn.init.normal_(self.prototypes, std=0.02)
            self.renorm_prototypes()

    def forward_embed(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.encoder(x_in)
        f_norm = F.normalize(f.float(), dim=-1)
        z_norm = F.normalize(self.projector(f).float(), dim=-1)
        return f_norm, z_norm

    @torch.no_grad()
    def renorm_prototypes(self) -> None:
        if self.fixed_orth:
            return
        self.prototypes.data.copy_(F.normalize(self.prototypes.data.float(), dim=-1))


class NullBasketHead(nn.Module):
    """Cosine sub-basket head for defect classes 0..7 + scalar Empty-Basket threshold for 'none' (8)."""

    def __init__(self, in_dim: int = 512, n_defect_classes: int = 8, n_sub: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.n_defect_classes = n_defect_classes
        self.n_sub = n_sub
        self.prototypes = nn.Parameter(torch.empty(n_defect_classes, n_sub, in_dim))
        nn.init.normal_(self.prototypes, std=0.02)
        self.renorm_prototypes()
        self.defect_bias = nn.Parameter(torch.zeros(n_defect_classes))
        self.empty_tau = nn.Parameter(torch.tensor(0.35))
        self.log_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    @torch.no_grad()
    def renorm_prototypes(self) -> None:
        self.prototypes.data.copy_(F.normalize(self.prototypes.data.float(), dim=-1))

    @torch.no_grad()
    def init_from_labeled(self, f_lab: torch.Tensor, y_lab: np.ndarray, seed: int = 0) -> None:
        f_n = F.normalize(f_lab.float(), dim=-1)
        y_t = torch.as_tensor(y_lab, device=f_n.device, dtype=torch.long)
        protos = torch.empty(self.n_defect_classes, self.n_sub, self.in_dim, device=f_n.device, dtype=torch.float32)
        gen = torch.Generator(device=f_n.device).manual_seed(seed)

        for c in range(self.n_defect_classes):
            fc = f_n[y_t == c]
            if len(fc) >= self.n_sub:
                protos[c] = kmeans(fc, k=self.n_sub, iters=15, seed=seed + c)
            elif len(fc) == 1:
                base = fc[0]
                noise = torch.randn(self.n_sub, self.in_dim, generator=gen, device=f_n.device)
                # Orthogonal small jitter so duplicate sub-baskets break symmetry cleanly
                noise = noise - (noise @ base).unsqueeze(-1) * base.unsqueeze(0)
                noise = F.normalize(noise, dim=-1)
                protos[c] = F.normalize(base.unsqueeze(0) + 0.05 * noise, dim=-1)
            else:
                protos[c] = F.normalize(torch.randn(self.n_sub, self.in_dim, generator=gen, device=f_n.device), dim=-1)

        self.prototypes.data.copy_(F.normalize(protos, dim=-1))
        p_n = F.normalize(self.prototypes.data.float(), dim=-1)
        max_def_cos = torch.einsum("nd,cmd->ncm", f_n, p_n).amax(dim=(1, 2))
        none_mask = y_t == self.n_defect_classes
        def_mask = y_t < self.n_defect_classes
        if none_mask.any() and def_mask.any():
            tau_init = 0.5 * (max_def_cos[none_mask].median() + max_def_cos[def_mask].median())
            self.empty_tau.data.copy_(tau_init.clamp(0.15, 0.65))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        f_n = F.normalize(f.float(), dim=-1)
        p_n = F.normalize(self.prototypes.float(), dim=-1)
        scale = self.log_scale.float().exp().clamp(4.0, 30.0)
        sim = torch.einsum("bd,cmd->bcm", f_n, p_n) * scale
        defect_logits = torch.logsumexp(sim, dim=-1) - math.log(p_n.shape[1]) + self.defect_bias.float().unsqueeze(0)
        empty_logit = (scale * self.empty_tau.float()).expand(f_n.shape[0], 1)
        return torch.cat([defect_logits, empty_logit], dim=1)


@torch.no_grad()
def init_baskets(
    model: NullBasketSSLModel,
    ds: WM811K,
    sub: np.ndarray,
    device: torch.device,
    seed: int = 0,
    n_init: int = 4096,
    warmup_bs: int = 256,
    tail_frac: float = 0.25,
) -> dict:
    """Data-driven label-free init: Empty Basket = dense mean, Defect Baskets = k-means on lowest-sim tail."""
    rng_init = np.random.default_rng(seed)
    n_pick = min(n_init, len(sub))
    pick = rng_init.choice(sub, size=n_pick, replace=False)

    # Settle projector BatchNorm running stats with 2 train-mode batches under no_grad
    model.train()
    for i in range(2):
        s_idx = np.sort(pick[i * warmup_bs : (i + 1) * warmup_bs])
        if len(s_idx) < 2:
            break
        x_in = to_input(ds.fetch(s_idx, device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            model.forward_embed(x_in)

    model.eval()
    zs = []
    for i in range(0, len(pick), 512):
        s_idx = np.sort(pick[i : i + 512])
        x_in = to_input(ds.fetch(s_idx, device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, z = model.forward_embed(x_in)
        zs.append(z.float())
    z_init = torch.cat(zs, dim=0)

    c0 = F.normalize(z_init.mean(dim=0, keepdim=True), dim=-1)
    sim_c0 = (z_init @ c0.T).squeeze(1)
    n_tail = max(model.n_defect_baskets, int(round(tail_frac * len(z_init))))
    tail_idx = torch.topk(-sim_c0, k=n_tail).indices
    z_tail = z_init[tail_idx]
    c_def = kmeans(z_tail, k=model.n_defect_baskets, iters=15, seed=seed)

    protos = F.normalize(torch.cat([c0, c_def], dim=0), dim=-1)
    model.prototypes.data.copy_(protos)
    model.train()
    norms = model.prototypes.data.norm(dim=-1)
    return {
        "n_init": int(len(z_init)),
        "n_tail": int(len(z_tail)),
        "proto_shape": list(model.prototypes.shape),
        "norm_min": float(norms.min().item()),
        "norm_max": float(norms.max().item()),
        "sim_c0_min": float(sim_c0.min().item()),
        "sim_c0_med": float(sim_c0.median().item()),
        "sim_c0_max": float(sim_c0.max().item()),
    }


@torch.no_grad()
def prior_sinkhorn(scores: torch.Tensor, pi: torch.Tensor, eps: float = 0.05, n_iters: int = 10) -> torch.Tensor:
    """Prior-constrained Sinkhorn-Knopp optimal transport assignment.

    scores: (N, K_tot) fp32 cosine similarities
    pi: (K_tot,) fp32 target marginal prior summing to 1.0
    Returns (N, K_tot) soft assignments whose rows sum to 1.0 and column means match pi.
    """
    scores = scores.float()
    pi = pi.float()
    n = scores.shape[0]
    log_q = scores / eps
    log_q = log_q - log_q.max(dim=1, keepdim=True).values
    q = torch.exp(log_q)
    pi_row = pi.unsqueeze(0)
    inv_n = 1.0 / float(n)
    for _ in range(n_iters):
        q = q * (pi_row / q.sum(dim=0, keepdim=True).clamp_min(1e-12))
        q = q * (inv_n / q.sum(dim=1, keepdim=True).clamp_min(1e-12))
    return q * float(n)


def _make_ssl_views(x: torch.Tensor) -> torch.Tensor:
    v1 = A.hflip(
        A.rotate(
            A.whole_wafer_scale_noise(
                x, s_range=(0.85, 1.18), aspect_range=(0.90, 1.11), shift_frac=0.08, noise_range=(0.005, 0.022)
            )
        )
    )
    v2 = A.hflip(
        A.rotate(
            A.whole_wafer_scale_noise(
                x, s_range=(0.85, 1.18), aspect_range=(0.90, 1.11), shift_frac=0.08, noise_range=(0.005, 0.022)
            )
        )
    )
    vm1, vm2 = A.complementary_checker_pair(
        A.hflip(x),
        cell=6,
        split_range=(0.42, 0.58),
        apply_rotate=True,
        s_range=(0.90, 1.20),
        noise_range=(0.005, 0.020),
    )
    return to_input(torch.cat([v1, v2, vm1, vm2], dim=0))


def _center_scale(x: torch.Tensor, s_range: tuple[float, float] = (0.98, 1.16)) -> torch.Tensor:
    """Isotropic center-preserving affine scale (shift=0, no aspect warp)."""
    b, dev = x.shape[0], x.device
    s = torch.empty(b, device=dev).uniform_(*s_range)
    th = torch.zeros(b, 2, 3, device=dev)
    th[:, 0, 0] = s
    th[:, 1, 1] = s
    return A._warp(x, th)


def _add_bg_noise_multiscale(x: torch.Tensor, p_min: float, p_max: float) -> torch.Tensor:
    """One-way pass->fail (1->2) multi-scale die-grain background noise preserving all existing defect pixels."""
    b, _, h, w = x.shape
    dev = x.device
    p = torch.empty(b, 1, 1, 1, device=dev).uniform_(p_min, p_max)
    u_grain = torch.rand(b, device=dev)
    m1 = torch.rand(b, 1, h, w, device=dev) < p
    m2 = F.interpolate((torch.rand(b, 1, h // 2, w // 2, device=dev) < p).float(), size=(h, w), mode="nearest") > 0.5
    m3 = F.interpolate((torch.rand(b, 1, h // 3, w // 3, device=dev) < p).float(), size=(h, w), mode="nearest") > 0.5
    # Random integer pixel roll (0..1 / 0..2) prevents fixed grid-phase artifacts
    m2 = torch.roll(m2, shifts=(int(torch.randint(0, 2, (1,)).item()), int(torch.randint(0, 2, (1,)).item())), dims=(2, 3))
    m3 = torch.roll(m3, shifts=(int(torch.randint(0, 3, (1,)).item()), int(torch.randint(0, 3, (1,)).item())), dims=(2, 3))
    ug = u_grain.view(b, 1, 1, 1)
    mask = torch.where(ug < 0.40, m1, torch.where(ug < 0.75, m2, m3))
    add = (x > 0.5) & (x < 1.5) & mask
    return torch.where(add, torch.full_like(x, 2.0), x)


def _make_ssl_views_v2(x: torch.Tensor) -> torch.Tensor:
    """k12.3 views: center-preserving scale + asymmetric one-way (1->2) background clutter + complementary 6x6 masking."""
    v1 = A.hflip(A.rotate(_add_bg_noise_multiscale(_center_scale(x, (0.98, 1.16)), 0.00, 0.03)))
    v2 = A.hflip(A.rotate(_add_bg_noise_multiscale(_center_scale(x, (0.98, 1.16)), 0.07, 0.16)))
    xb = _add_bg_noise_multiscale(_center_scale(A.hflip(x), (0.98, 1.16)), 0.00, 0.10)
    b, _, h, w = xb.shape
    dev = xb.device
    cell = 6
    oy = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    ox = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    cy = (torch.arange(h, device=dev)[None, None, :, None] + oy) // cell
    cx = (torch.arange(w, device=dev)[None, None, None, :] + ox) // cell
    n_cells = (max(h, w) + 2 * cell) // cell + 1
    pm = torch.empty(b, 1, 1, device=dev).uniform_(0.42, 0.58)
    keep = torch.rand(b, n_cells, n_cells, device=dev) < pm
    bi = torch.arange(b, device=dev)[:, None, None, None]
    m_patch = keep[bi, cy, cx]
    wafer = xb > 0
    vm1 = A.rotate(xb.masked_fill(m_patch & wafer, 0.0))
    vm2 = A.rotate(xb.masked_fill((~m_patch) & wafer, 0.0))
    return to_input(torch.cat([v1, v2, vm1, vm2], dim=0))


def _add_bg_noise_1px(x: torch.Tensor, p_min: float, p_max: float) -> torch.Tensor:
    """One-way pass->fail (1->2) 1x1 pixel background noise (no 2x2/3x3 clumps, zero 2->1 Scratch erasure)."""
    p = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(p_min, p_max)
    add = (x > 0.5) & (x < 1.5) & (torch.rand_like(x) < p)
    return torch.where(add, torch.full_like(x, 2.0), x)


def _make_ssl_views_v3(x: torch.Tensor) -> torch.Tensor:
    """k12.4 views: identical to v2 except mild 1x1 one-way (1->2) noise instead of heavy 2x2/3x3 clutter."""
    v1 = A.hflip(A.rotate(_add_bg_noise_1px(_center_scale(x, (0.98, 1.16)), 0.00, 0.015)))
    v2 = A.hflip(A.rotate(_add_bg_noise_1px(_center_scale(x, (0.98, 1.16)), 0.015, 0.040)))
    xb = _add_bg_noise_1px(_center_scale(A.hflip(x), (0.98, 1.16)), 0.005, 0.025)
    b, _, h, w = xb.shape
    dev = xb.device
    cell = 6
    oy = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    ox = torch.randint(0, 2 * cell, (b, 1, 1, 1), device=dev)
    cy = (torch.arange(h, device=dev)[None, None, :, None] + oy) // cell
    cx = (torch.arange(w, device=dev)[None, None, None, :] + ox) // cell
    n_cells = (max(h, w) + 2 * cell) // cell + 1
    pm = torch.empty(b, 1, 1, device=dev).uniform_(0.42, 0.58)
    keep = torch.rand(b, n_cells, n_cells, device=dev) < pm
    bi = torch.arange(b, device=dev)[:, None, None, None]
    m_patch = keep[bi, cy, cx]
    wafer = xb > 0
    vm1 = A.rotate(xb.masked_fill(m_patch & wafer, 0.0))
    vm2 = A.rotate(xb.masked_fill((~m_patch) & wafer, 0.0))
    return to_input(torch.cat([v1, v2, vm1, vm2], dim=0))


def _nb_ce(
    scores: torch.Tensor,
    target: torch.Tensor,
    tau_s: float,
    empty_loss_share: float | None = None,
    pi_empty: float = 0.75,
) -> torch.Tensor:
    per_sample = -(target * F.log_softmax(scores.float() / tau_s, dim=-1)).sum(dim=-1)
    if empty_loss_share is None:
        return per_sample.mean()
    q0 = target[:, 0].detach()
    w = (empty_loss_share / pi_empty) * q0 + ((1.0 - empty_loss_share) / (1.0 - pi_empty)) * (1.0 - q0)
    return (per_sample * w).sum() / w.sum().clamp_min(1e-12)


def _build_ssl_optimizer(model: NullBasketSSLModel, lr: float = 1e-3, wd: float = 1e-4) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "prototypes" or param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def _make_target_prior(pi_empty: float, n_defect_baskets: int, device: torch.device) -> torch.Tensor:
    pi = torch.full((1 + n_defect_baskets,), (1.0 - pi_empty) / float(n_defect_baskets), device=device, dtype=torch.float32)
    pi[0] = pi_empty
    return pi


def pretrain_null_basket(
    ds: WM811K,
    sub: np.ndarray,
    args,
    device: torch.device,
    out_path: str,
) -> dict:
    """Phase 1: Null-Basket Prototype SSL (saves encoder.state_dict() only)."""
    set_seed(args.seed)
    model = NullBasketSSLModel(
        arch=args.arch,
        proj_dim=args.proj_dim,
        n_defect_baskets=args.n_defect_baskets,
        fixed_orth=(args.version in ("v2", "v3")),
        proj_bn=(args.version in ("v2", "v3")),
        seed=args.seed,
    ).to(device)
    opt = _build_ssl_optimizer(model, lr=args.ssl_lr, wd=1e-4)
    B = args.batch_size
    steps = len(sub) // B
    total_steps = max(1, steps * args.ssl_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1.0 + math.cos(math.pi * k / total_steps)))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    rng = np.random.default_rng(args.seed)
    pi = _make_target_prior(args.pi_empty, args.n_defect_baskets, device)

    queue1 = torch.zeros(args.queue_size, args.proj_dim, device=device, dtype=torch.float32)
    queue2 = torch.zeros(args.queue_size, args.proj_dim, device=device, dtype=torch.float32)
    queue_count = 0
    global_step = 0

    ckpt_path = out_path + ".ckpt"
    start_ep = 1
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        queue1.copy_(ck["queue1"].to(device))
        queue2.copy_(ck["queue2"].to(device))
        queue_count = int(ck["queue_count"])
        global_step = int(ck["global_step"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        if use_amp and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start_ep = int(ck["ep"]) + 1
        print(f"--- resume SSL from {ckpt_path} (epoch {ck['ep']} done, global_step={global_step})", flush=True)
    elif model.fixed_orth:
        c = model.prototypes.float()
        orth_err = float((c @ c.T - torch.eye(len(c), device=c.device)).abs().max().item())
        print(f"--- fixed_orth prototypes: shape={list(c.shape)} orth_err={orth_err:.2e} ---", flush=True)
        assert orth_err < 1e-5, f"Prototype orthogonality error too high: {orth_err}"
    else:
        init_info = init_baskets(
            model,
            ds,
            sub,
            device,
            seed=args.seed,
            n_init=args.n_init,
            tail_frac=1.0 - args.pi_empty,
        )
        print(f"--- init_baskets: {init_info}", flush=True)

    view_fn = {"v1": _make_ssl_views, "v2": _make_ssl_views_v2, "v3": _make_ssl_views_v3}[args.version]
    print(
        f"--- Null-Basket SSL {args.method_tag} ({args.version}): sub={len(sub):,} ep={args.ssl_epochs} B={B} "
        f"K_def={args.n_defect_baskets} pi_empty={args.pi_empty:.2f} empty_share={args.empty_loss_share} "
        f"eps={args.sinkhorn_eps} iters={args.sinkhorn_iters} tau_s={args.tau_s} queue={args.queue_size} "
        f"n_init={args.n_init} freeze_steps={args.freeze_proto_steps} ---",
        flush=True,
    )

    log_def_k = math.log(float(args.n_defect_baskets))
    last_stats = {}
    for ep in range(start_ep, args.ssl_epochs + 1):
        model.train()
        t0 = time.time()
        perm = rng.permutation(sub)
        acc = dict(loss=0.0, swap=0.0, mask=0.0, p0=0.0, h_cond=0.0, h_def_norm=0.0, z_std=0.0)
        for s in range(steps):
            batch_ids = np.sort(perm[s * B : (s + 1) * B])
            with torch.no_grad():
                x = ds.fetch(batch_ids, device)
                v_all = view_fn(x)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                f_all, z_all = model.forward_embed(v_all)

            z1, z2, zm1, zm2 = z_all.float().chunk(4, dim=0)
            zmf = F.normalize(0.5 * (zm1 + zm2), dim=-1)
            c_norm = F.normalize(model.prototypes.float(), dim=-1)

            with torch.no_grad():
                z1_d = z1.detach()
                z2_d = z2.detach()
                if ep >= 2 and queue_count >= args.queue_size:
                    s1_all = torch.cat([queue1, z1_d], dim=0) @ c_norm.T
                    s2_all = torch.cat([queue2, z2_d], dim=0) @ c_norm.T
                    q1 = prior_sinkhorn(s1_all, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)[-B:]
                    q2 = prior_sinkhorn(s2_all, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)[-B:]
                else:
                    q1 = prior_sinkhorn(z1_d @ c_norm.T, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)
                    q2 = prior_sinkhorn(z2_d @ c_norm.T, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)
                q_bar = 0.5 * (q1 + q2)

            s1 = z1 @ c_norm.T
            s2 = z2 @ c_norm.T
            sm1 = zm1 @ c_norm.T
            sm2 = zm2 @ c_norm.T
            smf = zmf @ c_norm.T

            loss_swap = 0.5 * (
                _nb_ce(s1, q2, args.tau_s, args.empty_loss_share, args.pi_empty)
                + _nb_ce(s2, q1, args.tau_s, args.empty_loss_share, args.pi_empty)
            )
            loss_mask = (
                _nb_ce(sm1, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
                + _nb_ce(sm2, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
                + _nb_ce(smf, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
            ) / 3.0
            loss = loss_swap + loss_mask
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite SSL loss at ep={ep} step={s}: loss={loss.item()} "
                    f"swap={loss_swap.item()} mask={loss_mask.item()}"
                )

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if not model.fixed_orth and global_step < args.freeze_proto_steps:
                model.prototypes.grad = None
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            model.renorm_prototypes()

            # Rolling FIFO queue update after every step
            with torch.no_grad():
                queue1 = torch.cat([queue1[B:], z1_d], dim=0)
                queue2 = torch.cat([queue2[B:], z2_d], dim=0)
                queue_count = min(args.queue_size, queue_count + B)

                p0 = F.softmax(s1.detach() / args.tau_s, dim=-1)[:, 0].mean()
                h_cond = -(q1 * q1.clamp_min(1e-12).log()).sum(dim=-1).mean()
                pm_def = q1.mean(dim=0)[1:]
                pm_def = pm_def / pm_def.sum().clamp_min(1e-12)
                h_def_norm = -(pm_def * pm_def.clamp_min(1e-12).log()).sum() / log_def_k
                z_std = f_all[:B].detach().float().std(dim=0).mean()

            acc["loss"] += float(loss.item())
            acc["swap"] += float(loss_swap.item())
            acc["mask"] += float(loss_mask.item())
            acc["p0"] += float(p0.item())
            acc["h_cond"] += float(h_cond.item())
            acc["h_def_norm"] += float(h_def_norm.item())
            acc["z_std"] += float(z_std.item())
            global_step += 1

        denom = max(1, steps)
        stats = {k: v / denom for k, v in acc.items()}
        stats["ep"] = ep
        stats["sec"] = round(time.time() - t0, 1)
        last_stats = stats
        print(
            f"ssl epoch={ep}/{args.ssl_epochs} loss={stats['loss']:.4f} swap={stats['swap']:.4f} "
            f"mask={stats['mask']:.4f} p0={stats['p0']:.4f} H_cond={stats['h_cond']:.4f} "
            f"H_def_norm={stats['h_def_norm']:.4f} z_std={stats['z_std']:.4f} sec={stats['sec']:.1f}",
            flush=True,
        )
        torch.save(
            dict(
                ep=ep,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                scaler=scaler.state_dict(),
                queue1=queue1.cpu(),
                queue2=queue2.cpu(),
                queue_count=queue_count,
                global_step=global_step,
                rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if use_amp else None,
            ),
            ckpt_path + ".tmp",
        )
        os.replace(ckpt_path + ".tmp", ckpt_path)

    torch.save(model.encoder.state_dict(), out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"--- saved SSL encoder -> {out_path} ---", flush=True)
    return last_stats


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
        batch_size=args.batch_size,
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


def _build_nb_ft_model(arch: str, enc_path: str, device: torch.device, n_sub: int = 2) -> nn.Module:
    reset_model_globals()
    model = build_model(arch, NUM_CLASSES).to(device)
    missing = model.load_state_dict(torch.load(enc_path, map_location=device, weights_only=True), strict=False)
    assert set(missing.missing_keys) == {"fc.weight", "fc.bias"}, f"Unexpected missing keys: {missing}"
    in_dim = model.fc.in_features
    model.fc = NullBasketHead(in_dim=in_dim, n_defect_classes=NUM_CLASSES - 1, n_sub=n_sub).to(device)
    return model


def _build_nb_ft_optimizer(model: nn.Module, lr: float, wd: float) -> torch.optim.AdamW:
    bb_decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("fc.") or param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            bb_decay.append(param)
    return torch.optim.AdamW(
        [{"params": bb_decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


def finetune_null_basket_head(
    ds: WM811K,
    lab_idx: np.ndarray,
    sub: np.ndarray,
    enc_path: str,
    args: types.SimpleNamespace,
    out_dir: str,
    device: torch.device,
    n_sub: int = 2,
):
    """Phase 2 Run 2 (k12.2): exact same loop as selfsup.finetune, only fc replaced by NullBasketHead."""
    os.makedirs(out_dir, exist_ok=True)
    set_seed(args.seed)
    model = _build_nb_ft_model(args.arch, enc_path, device, n_sub=n_sub)
    y_lab = ds.labels[lab_idx]

    feat_model = nn.Sequential(*list(model.children())[:-1], nn.Flatten())
    f_lab = embed(feat_model, ds, lab_idx, device)
    model.fc.init_from_labeled(f_lab, y_lab, seed=args.seed)
    print(
        f"--- k12.2 NullBasketHead init: n_sub={n_sub} empty_tau={model.fc.empty_tau.item():.4f} "
        f"scale={model.fc.log_scale.exp().item():.2f} ---",
        flush=True,
    )
    del f_lab

    B = args.batch_size
    steps = math.ceil(len(lab_idx) / B)
    epochs = V3["ft_rounds"] * args.ft_epochs
    opt = _build_nb_ft_optimizer(model, lr=V3["ft_lr"], wd=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    lsampler = BalancedSampler(y_lab, args.seed, args.sample_pow)
    tracker = _Tracker(
        out_dir,
        model,
        ds,
        device,
        args,
        dict(n_labeled=len(lab_idx), n_sub=len(sub), stage="ver3", v3=V3, rounds=[], nb_n_sub=n_sub),
    )

    ep = 0
    for r in range(V3["ft_rounds"]):
        for _ in range(args.ft_epochs):
            ep += 1
            model.train()
            t0 = time.time()
            ls_tot = 0.0
            for _ in range(steps):
                li = lab_idx[lsampler(B)]
                yl = torch.from_numpy(ds.labels[li]).to(device)
                with torch.no_grad():
                    xl = A.weak(ds.fetch(li, device), "rotate")
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(to_input(xl)).float()
                Ls = F.cross_entropy(logits, yl)
                if not torch.isfinite(Ls):
                    raise RuntimeError(f"Non-finite k12.2 FT loss at ep={ep}: {Ls.item()}")
                opt.zero_grad(set_to_none=True)
                scaler.scale(Ls).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                model.fc.renorm_prototypes()
                ls_tot += float(Ls.item())
            tracker.step(ep, dict(Ls=ls_tot / steps, Lc=0.0, round=r, sec=round(time.time() - t0, 1)))
    return tracker.result


def evaluate_frozen_encoder(
    enc_path: str, ds: WM811K, lab_idx: np.ndarray, device: torch.device, arch: str = "resnet18", tag: str = "k12.1"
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
    enc_path: str, ds: WM811K, device: torch.device, arch: str = "resnet18", tag: str = "k12.3"
) -> dict:
    """Measure rank, anisotropy, fail_ratio shortcut correlation, and class-centroid geometry on val."""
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
        f"|corr(PC1,fr)|={geom['abs_corr_pc1_fail_ratio']:.3f} PC2={geom['abs_corr_pc2_fail_ratio']:.3f}",
        flush=True,
    )
    print(f"  cos(cls, none_center): {cos_to_none}", flush=True)
    print(f"  margin(own - none):    {margin_own_none}", flush=True)
    print(f"  centroid cos:          {centroid_cos}", flush=True)
    return geom


def evaluate_ft_stratified(
    run_dir: str,
    ds: WM811K,
    dies_val: np.ndarray | None,
    dies_test: np.ndarray | None,
    device: torch.device,
    arch: str = "resnet18",
    null_basket_head: bool = False,
    n_sub: int = 2,
) -> dict:
    reset_model_globals()
    model = build_model(arch, NUM_CLASSES)
    if null_basket_head:
        model.fc = NullBasketHead(in_dim=model.fc.in_features, n_defect_classes=NUM_CLASSES - 1, n_sub=n_sub)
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
    if null_basket_head:
        entry["learned_empty_tau"] = round(float(model.fc.empty_tau.item()), 4)
        entry["learned_scale"] = round(float(model.fc.log_scale.exp().clamp(4.0, 30.0).item()), 4)
        entry["learned_defect_bias"] = {CLASSES[c]: round(float(model.fc.defect_bias[c].item()), 4) for c in range(NUM_CLASSES - 1)}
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


def run_smoke_test(args, ds: WM811K, lab_idx: np.ndarray, sub: np.ndarray, device: torch.device) -> None:
    """In-memory verification (no writes to runs/ or cached .pt files)."""
    print(f"=== Null-Basket Smoke Test ({args.version} / {args.method_tag}, in-memory only) ===", flush=True)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)
    set_seed(args.seed)
    B = args.batch_size
    view_fn = {"v1": _make_ssl_views, "v2": _make_ssl_views_v2, "v3": _make_ssl_views_v3}[args.version]

    # 1. Verify prior_sinkhorn marginal accuracy
    pi = _make_target_prior(args.pi_empty, args.n_defect_baskets, device)
    z_syn = F.normalize(torch.randn(args.queue_size + B, args.proj_dim, device=device), dim=-1)
    c_syn = F.normalize(torch.randn(1 + args.n_defect_baskets, args.proj_dim, device=device), dim=-1)
    q_syn = prior_sinkhorn(z_syn @ c_syn.T, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)
    marg_err = float((q_syn.mean(dim=0) - pi).abs().max().item())
    row_err = float((q_syn.sum(dim=1) - 1.0).abs().max().item())
    p0_syn = float(q_syn.mean(dim=0)[0].item())
    print(f"[1/4] prior_sinkhorn: q.mean(0)[0]={p0_syn:.4f} marg_err={marg_err:.6f} row_err={row_err:.6f}", flush=True)
    assert marg_err < 1e-4, f"Sinkhorn marginal error too high: {marg_err}"
    assert row_err < 1e-4, f"Sinkhorn row error too high: {row_err}"

    # 2. Verify prototypes (fixed orthonormal for v2, init_baskets for v1)
    ssl_model = NullBasketSSLModel(
        args.arch,
        args.proj_dim,
        args.n_defect_baskets,
        fixed_orth=(args.version in ("v2", "v3")),
        proj_bn=(args.version in ("v2", "v3")),
        seed=args.seed,
    ).to(device)
    if ssl_model.fixed_orth:
        c = ssl_model.prototypes.float()
        orth_err = float((c @ c.T - torch.eye(len(c), device=c.device)).abs().max().item())
        print(f"[2/4] fixed_orth prototypes: proto_shape={list(c.shape)} orth_err={orth_err:.2e}", flush=True)
        assert list(c.shape) == [args.proj_dim, args.proj_dim]
        assert orth_err < 1e-5, f"Prototype orthogonality error too high: {orth_err}"
    else:
        init_info = init_baskets(
            ssl_model, ds, sub, device, seed=args.seed, n_init=args.n_init, tail_frac=1.0 - args.pi_empty
        )
        print(f"[2/4] init_baskets: {init_info}", flush=True)
        assert init_info["proto_shape"] == [1 + args.n_defect_baskets, args.proj_dim]
        assert abs(init_info["norm_min"] - 1.0) < 1e-4 and abs(init_info["norm_max"] - 1.0) < 1e-4

    # 3. Verify 3 SSL steps including FIFO queue activation on step 3
    opt = _build_ssl_optimizer(ssl_model, lr=args.ssl_lr, wd=1e-4)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    queue1 = torch.zeros(args.queue_size, args.proj_dim, device=device)
    queue2 = torch.zeros(args.queue_size, args.proj_dim, device=device)
    q_count = 0
    for step in range(3):
        batch_ids = np.sort(sub[step * B : (step + 1) * B])
        with torch.no_grad():
            v_all = view_fn(ds.fetch(batch_ids, device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            f_all, z_all = ssl_model.forward_embed(v_all)
        z1, z2, zm1, zm2 = z_all.float().chunk(4, dim=0)
        zmf = F.normalize(0.5 * (zm1 + zm2), dim=-1)
        c_norm = F.normalize(ssl_model.prototypes.float(), dim=-1)
        with torch.no_grad():
            if step == 2:
                s1_all = torch.cat([queue1, z1.detach()], dim=0) @ c_norm.T
                s2_all = torch.cat([queue2, z2.detach()], dim=0) @ c_norm.T
                q1 = prior_sinkhorn(s1_all, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)[-B:]
                q2 = prior_sinkhorn(s2_all, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)[-B:]
                q_mode = "queue"
            else:
                q1 = prior_sinkhorn(z1.detach() @ c_norm.T, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)
                q2 = prior_sinkhorn(z2.detach() @ c_norm.T, pi, eps=args.sinkhorn_eps, n_iters=args.sinkhorn_iters)
                q_mode = "batch"
            q_bar = 0.5 * (q1 + q2)
        loss_swap = 0.5 * (
            _nb_ce(z1 @ c_norm.T, q2, args.tau_s, args.empty_loss_share, args.pi_empty)
            + _nb_ce(z2 @ c_norm.T, q1, args.tau_s, args.empty_loss_share, args.pi_empty)
        )
        loss_mask = (
            _nb_ce(zm1 @ c_norm.T, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
            + _nb_ce(zm2 @ c_norm.T, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
            + _nb_ce(zmf @ c_norm.T, q_bar, args.tau_s, args.empty_loss_share, args.pi_empty)
        ) / 3.0
        loss = loss_swap + loss_mask
        assert torch.isfinite(loss), "Non-finite SSL smoke loss"
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        grad_enc = ssl_model.encoder.layer4[1].conv2.weight.grad
        grad_norm = float(grad_enc.norm().item()) if grad_enc is not None else 0.0
        assert grad_norm > 0.0, "Zero encoder gradient in SSL smoke test"
        if not ssl_model.fixed_orth:
            if step == 0:
                ssl_model.prototypes.grad = None
            else:
                p_grad = float(ssl_model.prototypes.grad.norm().item()) if ssl_model.prototypes.grad is not None else 0.0
                assert p_grad > 0.0, "Zero prototype gradient after unfreeze"
        scaler.step(opt)
        scaler.update()
        ssl_model.renorm_prototypes()
        with torch.no_grad():
            if step == 1:
                queue1.copy_(z1.detach().repeat(args.queue_size // B, 1)[: args.queue_size])
                queue2.copy_(z2.detach().repeat(args.queue_size // B, 1)[: args.queue_size])
                q_count = args.queue_size
            else:
                queue1 = torch.cat([queue1[B:], z1.detach()], dim=0)
                queue2 = torch.cat([queue2[B:], z2.detach()], dim=0)
                q_count = min(args.queue_size, q_count + B)
        print(f"  SSL step {step + 1}/3 ({q_mode}, q_count={q_count}): loss={loss.item():.4f} enc_grad={grad_norm:.4f}", flush=True)
    print("[3/4] SSL 3-step check passed", flush=True)

    # Keep encoder state in memory for FT checks
    enc_sd = {k: v.detach().clone() for k, v in ssl_model.encoder.state_dict().items()}
    del ssl_model, opt, scaler
    if use_amp:
        torch.cuda.empty_cache()

    # 4. Verify 2 FT steps for vanilla linear (and NullBasketHead unless --skip_k12_2)
    y_lab = ds.labels[lab_idx]
    sampler = BalancedSampler(y_lab, args.seed, 0.0)
    ft_specs = [(f"{args.method_tag}_linear", False)]
    if not args.skip_k12_2:
        ft_specs.append(("k12.2_nb_head", True))
    for tag, use_nb in ft_specs:
        reset_model_globals()
        m = build_model(args.arch, NUM_CLASSES).to(device)
        miss = m.load_state_dict(enc_sd, strict=False)
        assert set(miss.missing_keys) == {"fc.weight", "fc.bias"}, f"Unexpected missing: {miss}"
        if use_nb:
            feat_m = nn.Sequential(*list(m.children())[:-1], nn.Flatten())
            f_sub = embed(feat_m, ds, lab_idx[:512], device)
            m.fc = NullBasketHead(m.fc.in_features, NUM_CLASSES - 1, n_sub=args.nb_n_sub).to(device)
            m.fc.init_from_labeled(f_sub, y_lab[:512], seed=args.seed)
            opt_ft = _build_nb_ft_optimizer(m, lr=V3["ft_lr"], wd=3e-4)
        else:
            opt_ft = torch.optim.AdamW(m.parameters(), lr=V3["ft_lr"], weight_decay=3e-4)
        sc_ft = torch.amp.GradScaler(enabled=use_amp)
        for st in range(2):
            li = lab_idx[sampler(B)]
            yl = torch.from_numpy(ds.labels[li]).to(device)
            xl = A.weak(ds.fetch(li, device), "rotate")
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = m(to_input(xl)).float()
            ls = F.cross_entropy(logits, yl)
            assert torch.isfinite(ls), f"Non-finite {tag} loss"
            opt_ft.zero_grad(set_to_none=True)
            sc_ft.scale(ls).backward()
            gn = float(m.layer4[1].conv2.weight.grad.norm().item())
            assert gn > 0.0, f"Zero grad in {tag}"
            sc_ft.step(opt_ft)
            sc_ft.update()
            if use_nb:
                m.fc.renorm_prototypes()
            print(f"  FT {tag} step {st + 1}/2: loss={ls.item():.4f} enc_grad={gn:.4f}", flush=True)
        del m, opt_ft, sc_ft
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if use_amp else 0.0
    vram_lim = 12.0 if args.version in ("v2", "v3") else 6.0
    print(f"[4/4] FT checks passed | Peak VRAM = {peak_gb:.2f} GB", flush=True)
    if use_amp and peak_gb > vram_lim:
        print(f"[WARNING] Peak VRAM {peak_gb:.2f} GB exceeds {vram_lim:.1f} GB limit!", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Null-Basket Prototype SSL (k12.1 / k12.3 / k12.4) & Empty-Basket Classifier (k12.2)")
    p.add_argument("--version", default="v1", choices=["v1", "v2", "v3"])
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=None, help="Path to wm811k_shapes_dies.npy")
    p.add_argument("--runs", default=os.path.join(REPO_ROOT, "runs"))
    p.add_argument("--arch", default="resnet18")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=30)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--proj_dim", type=int, default=None)
    p.add_argument("--n_defect_baskets", type=int, default=None)
    p.add_argument("--pi_empty", type=float, default=None)
    p.add_argument("--empty_loss_share", type=float, default=None)
    p.add_argument("--sinkhorn_eps", type=float, default=0.05)
    p.add_argument("--sinkhorn_iters", type=int, default=None)
    p.add_argument("--tau_s", type=float, default=0.10)
    p.add_argument("--queue_size", type=int, default=None)
    p.add_argument("--n_init", type=int, default=None)
    p.add_argument("--freeze_proto_steps", type=int, default=None)
    p.add_argument("--nb_n_sub", type=int, default=2)
    p.add_argument("--skip_k12_2", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    if args.version in ("v2", "v3"):
        args.method_tag = "k12.4" if args.version == "v3" else "k12.3"
        args.proj_dim = 64 if args.proj_dim is None else args.proj_dim
        args.n_defect_baskets = 63 if args.n_defect_baskets is None else args.n_defect_baskets
        args.pi_empty = 0.60 if args.pi_empty is None else args.pi_empty
        args.queue_size = 4096 if args.queue_size is None else args.queue_size
        args.sinkhorn_iters = 15 if args.sinkhorn_iters is None else args.sinkhorn_iters
        args.empty_loss_share = 0.45 if args.empty_loss_share is None else args.empty_loss_share
        args.n_init = 8192 if args.n_init is None else args.n_init
        args.freeze_proto_steps = 0 if args.freeze_proto_steps is None else args.freeze_proto_steps
        enc_num = "12_4" if args.version == "v3" else "12_3"
        enc_name = f"nb_swav_k{enc_num}_e{args.ssl_epochs}.pt"
        if args.out is None:
            args.out = os.path.join(REPO_ROOT, "results", f"k{enc_num}_null_basket_eval.json")
    else:
        args.method_tag = "k12.1"
        args.proj_dim = 128 if args.proj_dim is None else args.proj_dim
        args.n_defect_baskets = 24 if args.n_defect_baskets is None else args.n_defect_baskets
        args.pi_empty = 0.75 if args.pi_empty is None else args.pi_empty
        args.queue_size = 2048 if args.queue_size is None else args.queue_size
        args.sinkhorn_iters = 10 if args.sinkhorn_iters is None else args.sinkhorn_iters
        args.n_init = 4096 if args.n_init is None else args.n_init
        args.freeze_proto_steps = 150 if args.freeze_proto_steps is None else args.freeze_proto_steps
        enc_name = f"nb_swav_k12_1_e{args.ssl_epochs}.pt"
        if args.out is None:
            args.out = os.path.join(REPO_ROOT, "results", "k12_null_basket_eval.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    t0 = time.time()
    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, seed=0)
    print(
        f"data loaded {time.time() - t0:.1f}s train={len(ds.train)} val={len(ds.val)} "
        f"test={len(ds.test)} labeled={len(lab_idx)} unlabeled={len(ds.unlabeled)}",
        flush=True,
    )

    rel_base = os.path.join(args.arch, f"p{args.frac:g}", f"seed{args.seed}")
    cache_base = os.path.join(args.cache, "ver3", "runs", rel_base)
    os.makedirs(cache_base, exist_ok=True)
    sub_path = os.path.join(cache_base, "ssl_subset_random.npy")
    if os.path.exists(sub_path):
        sub = np.load(sub_path)
    else:
        sub, _ = selfsup.select_subset(ds, 0.0, V3["n_sub"], args.seed)
        np.save(sub_path, sub)

    if args.smoke_test:
        run_smoke_test(args, ds, lab_idx, sub, device)
        return

    enc_path = os.path.join(cache_base, enc_name)
    ssl_stats = None
    if os.path.exists(enc_path):
        print(f"--- skip SSL (exists {enc_path}) ---", flush=True)
    else:
        ssl_stats = pretrain_null_basket(ds, sub, args, device, enc_path)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    frozen_res = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch=args.arch, tag=args.method_tag)
    geom_res = evaluate_encoder_geometry(enc_path, ds, device, arch=args.arch, tag=args.method_tag)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    dies_path = args.dies or os.path.join(args.cache, "wm811k_shapes_dies.npy")
    dies_all = np.load(dies_path)[:, 2] if os.path.exists(dies_path) else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None
    print(f"dies_path={dies_path} exists={dies_all is not None}", flush=True)

    # Run 1: pure SSL single-variable ablation (vanilla selfsup.finetune)
    out_main = os.path.join(args.runs, rel_base, f"{args.method_tag}_ssl{args.ssl_epochs}_ft{args.ft_epochs}")
    if os.path.exists(os.path.join(out_main, "done")):
        print(f"--- skip {args.method_tag} FT (done {out_main}) ---", flush=True)
    else:
        print(f"--- {args.method_tag} vanilla FT ({3 * args.ft_epochs} epochs) -> {out_main} ---", flush=True)
        reset_model_globals()
        ft_args_1 = _make_ft_args(args, args.method_tag)
        selfsup.finetune(ds, lab_idx, sub, enc_path, ft_args_1, out_main, device)
        open(os.path.join(out_main, "done"), "w").close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ft_res = {
        args.method_tag: evaluate_ft_stratified(
            out_main, ds, dies_val, dies_test, device, arch=args.arch, null_basket_head=False
        )
    }

    # Run 2: k12.2 (same encoder + NullBasketHead), unless --skip_k12_2
    if not args.skip_k12_2:
        out_k12_2 = os.path.join(args.runs, rel_base, f"k12.2_ssl{args.ssl_epochs}_ft{args.ft_epochs}")
        if os.path.exists(os.path.join(out_k12_2, "done")):
            print(f"--- skip k12.2 FT (done {out_k12_2}) ---", flush=True)
        else:
            print(f"--- k12.2 NullBasketHead FT ({3 * args.ft_epochs} epochs) -> {out_k12_2} ---", flush=True)
            ft_args_2 = _make_ft_args(args, "k12.2")
            finetune_null_basket_head(ds, lab_idx, sub, enc_path, ft_args_2, out_k12_2, device, n_sub=args.nb_n_sub)
            open(os.path.join(out_k12_2, "done"), "w").close()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        ft_res["k12.2"] = evaluate_ft_stratified(
            out_k12_2, ds, dies_val, dies_test, device, arch=args.arch, null_basket_head=True, n_sub=args.nb_n_sub
        )

    payload = {
        "config": {
            "version": args.version,
            "method_tag": args.method_tag,
            "arch": args.arch,
            "frac": args.frac,
            "seed": args.seed,
            "n_labeled": int(len(lab_idx)),
            "n_sub": int(len(sub)),
            "ssl_epochs": args.ssl_epochs,
            "ft_epochs": args.ft_epochs,
            "proj_dim": args.proj_dim,
            "fixed_orth": args.version in ("v2", "v3"),
            "proj_bn": args.version in ("v2", "v3"),
            "n_defect_baskets": args.n_defect_baskets,
            "pi_empty": args.pi_empty,
            "empty_loss_share": args.empty_loss_share,
            "sinkhorn_eps": args.sinkhorn_eps,
            "sinkhorn_iters": args.sinkhorn_iters,
            "tau_s": args.tau_s,
            "queue_size": args.queue_size,
            "n_init": args.n_init,
            "freeze_proto_steps": args.freeze_proto_steps,
            "nb_n_sub": args.nb_n_sub,
            "skip_k12_2": bool(args.skip_k12_2),
        },
        "ssl_last_epoch": ssl_stats,
        "geometry": {args.method_tag: geom_res},
        "frozen": {args.method_tag: frozen_res},
        "finetuned": ft_res,
    }
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"=== saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
