"""Unified Stage 1: Wafer-DINO-JEPA (EMA self-distillation + 12x12 complementary spatial JEPA) + Flat/Hierarchical FT."""

from __future__ import annotations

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

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs, save_sensitivity_heatmap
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
from sp_wnet import HierarchicalWaferHead, SPWNet, optimize_class_scales
from wafer import augment as A
from wafer import models as wmodels
from wafer import selfsup
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed


class DINOHead(nn.Module):
    """Lightweight DINO projection head with unit-norm fixed-scale weight_norm prototypes."""

    def __init__(self, in_dim: int, hidden_dim: int = 256, bottleneck_dim: int = 256, out_dim: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.parametrizations.weight.original0.data.fill_(1.0)
        self.last_layer.parametrizations.weight.original0.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.normalize(self.mlp(x).float(), dim=-1, eps=1e-6)
        return self.last_layer(h.to(x.dtype))


class _ResConvBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SpatialJEPAPredictor(nn.Module):
    """SSL-only 12x12 spatial latent predictor with learnable [MASK] token."""

    def __init__(self, dim: int = 56, hidden_dim: int = 96):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, dim, 1, 1))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.in_proj = nn.Conv2d(dim, hidden_dim, 1, bias=False)
        self.b1 = _ResConvBlock(hidden_dim)
        self.b2 = _ResConvBlock(hidden_dim)
        self.out_proj = nn.Sequential(
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1),
        )

    def forward(self, f12: torch.Tensor, m12_bool: torch.Tensor) -> torch.Tensor:
        h = torch.where(m12_bool, self.mask_token.to(f12.dtype), f12)
        h = self.b2(self.b1(self.in_proj(h)))
        return self.out_proj(h)


def _mild_wafer_noise(x: torch.Tensor, p_min: float = 0.002, p_max: float = 0.012) -> torch.Tensor:
    """Flip mild isolated die noise on valid dies only (x in {0, 1, 2}, masked 0 holes stay 0)."""
    p = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(p_min, p_max)
    flip = (x > 0) & (torch.rand_like(x) < p)
    return torch.where(flip, 3.0 - x, x)


def _root_and_pair_metrics(y_true: np.ndarray, probs: np.ndarray, scales=None) -> dict:
    p = probs * np.asarray(scales, dtype=np.float32)[None, :] if scales is not None else probs
    pred = p.argmax(axis=1)
    c2r = np.asarray(HierarchicalWaferHead.CLASS_TO_ROOT, dtype=np.int64)
    yt_r = c2r[y_true]
    yp_r = c2r[pred]
    root_acc = float((yt_r == yp_r).mean())
    per_root_acc = {}
    for ri, rname in enumerate(("Clean", "Radial", "Local", "Global")):
        m = yt_r == ri
        per_root_acc[rname] = round(float((yp_r[m] == ri).mean()), 4) if m.any() else 0.0
    m_all = compute_metrics(y_true, probs, scales=scales)
    cm = m_all["confusion"]
    return {
        "root_acc": round(root_acc, 4),
        "per_root_acc": per_root_acc,
        "loc_edge_loc_swap": int(cm[4][2] + cm[2][4]),
        "scratch_loc_swap": int(cm[6][4] + cm[4][6]),
        "near_full_to_random": int(cm[7][5]),
        "defect_none_swap": int(sum(cm[i][8] + cm[8][i] for i in range(8))),
    }


def _cosine_value(step: int, total_steps: int, start: float, end: float) -> float:
    prog = min(1.0, max(0.0, step / max(1, total_steps)))
    return end - (end - start) * 0.5 * (1.0 + math.cos(math.pi * prog))


def pretrain_dino_jepa(
    spec: dict,
    model_args,
    ds: WM811K,
    sub: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    lam_jepa: float,
    seed: int,
    device: torch.device,
    out_ckpt: str,
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
    preset: str = "r4d_topo_attn",
):
    set_seed(seed)
    student_enc = build_model_from_spec(spec, model_args).to(device)
    k_dim = student_enc.in_dim
    student_dino = DINOHead(k_dim, hidden_dim=256, bottleneck_dim=256, out_dim=512).to(device)
    jepa_pred = SpatialJEPAPredictor(dim=56, hidden_dim=96).to(device)

    teacher_enc = copy.deepcopy(student_enc).to(device).eval()
    teacher_dino = copy.deepcopy(student_dino).to(device).eval()
    for p in teacher_enc.parameters():
        p.requires_grad_(False)
    for p in teacher_dino.parameters():
        p.requires_grad_(False)

    center = torch.zeros(1, 512, device=device, dtype=torch.float32)

    params = list(student_enc.parameters()) + list(student_dino.parameters()) + list(jepa_pred.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = len(sub) // batch_size
    total_steps = max(1, steps * epochs)
    sched = _make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    rng = np.random.default_rng(seed)

    print(
        f"--- Wafer-DINO-JEPA SSL ({preset}) params={sum(p.numel() for p in student_enc.parameters()):,} "
        f"in_dim={k_dim} sub={len(sub):,} ep={epochs} B={batch_size} lr={lr:g} lam_jepa={lam_jepa:g} "
        f"dtype={str(amp_dtype).split('.')[-1]} ---",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
    global_step = 0

    for ep in range(1, epochs + 1):
        student_enc.train()
        student_dino.train()
        jepa_pred.train()
        teacher_enc.eval()
        teacher_dino.eval()

        tau_t = 0.04 + (0.07 - 0.04) * min(1.0, (ep - 1) / 10.0)
        tau_s = 0.10

        t0 = time.time()
        tot_loss = tot_dino = tot_jepa = tot_hc = tot_hm = 0.0
        perm = rng.permutation(sub)

        for s in range(steps):
            batch_idx = np.sort(perm[s * batch_size:(s + 1) * batch_size])
            with torch.no_grad():
                x = ds.fetch(batch_idx, device)
                x_base = A.hflip(A.rotate(x))
                v_t = wmodels.to_input(x_base)
                pm = torch.empty(batch_size, 1, 1, 1, device=device).uniform_(0.45, 0.55)
                m12 = torch.rand(batch_size, 1, 12, 12, device=device) < pm
                m96 = m12.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                v_b1_raw = _mild_wafer_noise(x_base.masked_fill(m96 & (x_base > 0), 0.0))
                v_b2_raw = _mild_wafer_noise(x_base.masked_fill((~m96) & (x_base > 0), 0.0))
                v_rot_raw = _mild_wafer_noise(A.hflip(A.rotate(x)))
                v_all = wmodels.to_input(torch.cat([v_rot_raw, v_b1_raw, v_b2_raw], dim=0))

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    t_feat, t_f12, t_v12 = teacher_enc.encode_with_spatial(v_t)
                    t_logits = teacher_dino(t_feat)

                t_logits_f = t_logits.float()
                p_t = F.softmax((t_logits_f - center) / tau_t, dim=-1)
                center.mul_(0.9).add_(t_logits_f.mean(dim=0, keepdim=True), alpha=0.1)

                t_norm = F.normalize(t_f12.float() - t_f12.float().mean(dim=1, keepdim=True), dim=1, eps=1e-6)
                tile_def = (F.max_pool2d((x_base > 1.5).float(), 8) > 0.5).float()
                w_tile = 1.0 + 3.0 * tile_def
                w1 = w_tile * (m12 & (t_v12 > 0.5)).float()
                w2 = w_tile * ((~m12) & (t_v12 > 0.5)).float()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                s_feat_all, s_f12_all, _ = student_enc.encode_with_spatial(v_all)
                s_rot, s_b1, s_b2 = s_feat_all.chunk(3, dim=0)
                _, f12_b1, _ = s_f12_all.chunk(3, dim=0)
                _, _, f12_b2 = s_f12_all.chunk(3, dim=0)
                s_fused = 0.5 * (s_b1 + s_b2)
                s_dino_in = torch.cat([s_rot, s_b1, s_b2, s_fused], dim=0)
                s_logits_all = student_dino(s_dino_in)
                p1_raw = jepa_pred(f12_b1, m12)
                p2_raw = jepa_pred(f12_b2, ~m12)

            s_log_rot, s_log_b1, s_log_b2, s_log_fused = [
                F.log_softmax(lg.float() / tau_s, dim=-1) for lg in s_logits_all.chunk(4, dim=0)
            ]
            l_dino = 0.25 * (
                -(p_t * s_log_rot).sum(dim=-1).mean()
                - (p_t * s_log_b1).sum(dim=-1).mean()
                - (p_t * s_log_b2).sum(dim=-1).mean()
                - (p_t * s_log_fused).sum(dim=-1).mean()
            )

            pred1 = F.normalize(p1_raw.float(), dim=1, eps=1e-6)
            pred2 = F.normalize(p2_raw.float(), dim=1, eps=1e-6)
            l_jepa1 = ((1.0 - (pred1 * t_norm).sum(dim=1, keepdim=True)) * w1).sum() / w1.sum().clamp_min(1.0)
            l_jepa2 = ((1.0 - (pred2 * t_norm).sum(dim=1, keepdim=True)) * w2).sum() / w2.sum().clamp_min(1.0)
            l_jepa = 0.5 * (l_jepa1 + l_jepa2)

            loss = l_dino + lam_jepa * l_jepa
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at ep={ep} step={s}: loss={loss.item()} dino={l_dino.item()} jepa={l_jepa.item()}"
                )

            opt.zero_grad(set_to_none=True)
            stepped = True
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before
                if stepped:
                    sched.step()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
                sched.step()

            if stepped:
                m = _cosine_value(global_step, total_steps, 0.994, 0.9995)
                with torch.no_grad():
                    for ps, pt in zip(student_enc.parameters(), teacher_enc.parameters()):
                        pt.data.lerp_(ps.data, 1.0 - m)
                    for bs, bt in zip(student_enc.buffers(), teacher_enc.buffers()):
                        if bt.is_floating_point():
                            bt.data.lerp_(bs.data, 1.0 - m)
                        else:
                            bt.data.copy_(bs.data)
                    for ps, pt in zip(student_dino.parameters(), teacher_dino.parameters()):
                        pt.data.lerp_(ps.data, 1.0 - m)

            with torch.no_grad():
                h_cond = -(p_t * (p_t + 1e-12).log()).sum(dim=-1).mean()
                p_mean = p_t.mean(dim=0)
                h_marg = -(p_mean * (p_mean + 1e-12).log()).sum()

            tot_loss += float(loss.item())
            tot_dino += float(l_dino.item())
            tot_jepa += float(l_jepa.item())
            tot_hc += float(h_cond.item())
            tot_hm += float(h_marg.item())
            global_step += 1

        denom = max(steps, 1)
        avg_loss = tot_loss / denom
        avg_dino = tot_dino / denom
        avg_jepa = tot_jepa / denom
        avg_hc = tot_hc / denom
        avg_hm = tot_hm / denom
        print(
            f"ssl epoch={ep}/{epochs} loss={avg_loss:.4f} sec={time.time() - t0:.1f} "
            f"dino={avg_dino:.4f} jepa={avg_jepa:.4f} H_cond={avg_hc:.2f} H_marg={avg_hm:.2f}",
            flush=True,
        )
        if ep % 10 == 0 or ep == epochs:
            torch.save(teacher_enc.state_dict(), out_ckpt)
        if live_progress_dir:
            _write_live_progress(
                live_progress_dir,
                {
                    "tag": f"{preset}+DINO-JEPA SSL",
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

    print(f"Saved EMA Teacher SSL checkpoint -> {out_ckpt}", flush=True)
    return teacher_enc


def _step_optim(opt, sched, scaler, params, loss, grad_clip: float, model: SPWNet | None = None, z_in=None, y=None):
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if model is not None and z_in is not None and z_in.grad is not None and torch.isfinite(z_in.grad).all():
            model.update_sensitivity(z_in.grad, y)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            sched.step()
    else:
        loss.backward()
        if model is not None and z_in is not None and z_in.grad is not None and torch.isfinite(z_in.grad).all():
            model.update_sensitivity(z_in.grad, y)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        opt.step()
        sched.step()


def finetune_config(
    cfg_name: str,
    preset: str,
    spec: dict,
    model_args,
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
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
):
    set_seed(seed)
    model = build_model_from_spec(spec, model_args).to(device)
    if enc_ckpt is not None:
        sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
        backbone_sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
        print(
            f"[FT init:{cfg_name}] loaded {enc_ckpt} (missing={len(missing)} head-only, unexpected={len(unexpected)})",
            flush=True,
        )

    steps = math.ceil(len(lab_idx) / batch_size)
    lr = float(spec.get("lr", 1.5e-3))
    wd = float(spec.get("wd", 3e-4))
    warmup_ep = int(spec.get("warmup_epochs", 5))
    sample_pow = float(spec.get("sample_pow", 0.35))
    ls = float(spec.get("label_smoothing", 0.0))
    within_w = float(spec.get("within_weight", 0.5))

    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    sampler = BalancedSampler(ds.labels[lab_idx], seed, power=sample_pow)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"spwnet_v2_{preset}_{tag_prefix}_{cfg_name}_ft{ft_epochs}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()

    # Optional frozen-backbone Linear/Head Warmup (LP phase of LP-FT)
    if lp_epochs > 0:
        head_params = list(model.head.parameters())
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith("head."))
        lp_opt = torch.optim.AdamW(head_params, lr=3e-3, weight_decay=1e-4)
        lp_sched = _make_scheduler(lp_opt, lp_epochs * steps, min(steps, lp_epochs * steps // 5))
        print(f"--- [{cfg_name}] LP warmup ep={lp_epochs} lr=3e-3 ---", flush=True)
        for ep in range(1, lp_epochs + 1):
            model.eval()
            model.head.train()
            tot = 0.0
            for s in range(steps):
                idx = lab_idx[sampler(batch_size)]
                y = torch.from_numpy(ds.labels[idx]).to(device).long()
                with torch.no_grad():
                    x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
                lp_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss, _ = model.compute_loss(
                        x, y, criterion, return_aux=False, within_weight=within_w, label_smoothing=ls
                    )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"[{cfg_name} LP] non-finite loss ep={ep} step={s}: {loss.item()}")
                _step_optim(lp_opt, lp_sched, scaler, head_params, loss, grad_clip)
                tot += float(loss.item())
            if ep == 1 or ep == lp_epochs or ep % 5 == 0:
                val_probs = predict_probs(model, ds, ds.val, device)
                val_m = compute_metrics(ds.labels[ds.val], val_probs)
                print(
                    f"[LP:{cfg_name}] ep={ep}/{lp_epochs} loss={tot / steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                    f"S_F1={val_m['per_class_f1']['Scratch']:.4f}",
                    flush=True,
                )
        for p in model.parameters():
            p.requires_grad_(True)

    # Full FT phase (differential LR when LP-FT is used)
    if lp_epochs > 0:
        head_params = [p for n, p in model.named_parameters() if n.startswith("head.")]
        bb_params = [p for n, p in model.named_parameters() if not n.startswith("head.")]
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
        f"--- [{cfg_name}] FT preset={preset} hier={model.hier_head} ep={ft_epochs} "
        f"lr={lr} bb_mult={bb_lr_mult if lp_epochs > 0 else 1.0} wd={wd} dtype={str(amp_dtype).split('.')[-1]} ---",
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
                loss, logits, z_in, g = model.compute_loss(
                    x, y, criterion, return_aux=True, within_weight=within_w, label_smoothing=ls
                )
                if model.use_gate and g is not None:
                    loss = loss + 1e-3 * g.float().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"[{cfg_name} FT] non-finite loss ep={ep} step={s}: {loss.item()}")
            _step_optim(opt, sched, scaler, all_params, loss, grad_clip, model=model, z_in=z_in, y=y)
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

    tag = f"{preset}_{tag_prefix}_{cfg_name}_ft{ft_epochs}"
    sens_png = os.path.join(out_dir, f"{tag}_sensitivity.png")
    top5_md = os.path.join(out_dir, f"{tag}_top5.md")
    top5 = model.top_class_factors(CLASSES, top_k=5)
    sens_np = (model.class_sens_ema.detach().cpu() * model.prune_mask.detach().cpu().unsqueeze(0)).numpy()
    save_sensitivity_heatmap(sens_np, model.stem.factor_names, sens_png)
    with open(top5_md, "w", encoding="utf-8") as fh:
        lines = [f"# {tag} Top-5 Sensitivity Geometric Factors per Class", ""]
        for cname, items in top5.items():
            lines.append(f"- **{cname}**: " + ", ".join(f"`{fn}` ({v:.4f})" for fn, v in items))
        fh.write("\n".join(lines) + "\n")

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
        "preset": preset,
        "params": sum(p.numel() for p in model.parameters()),
        "hier_head": bool(model.hier_head),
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
        "sensitivity_png": sens_png,
        "top5_md": top5_md,
        "top5": top5,
    }


def main():
    p = argparse.ArgumentParser(description="Wafer-DINO-JEPA Stage 1 SSL + Frozen + Flat/Hierarchical FT")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=None)
    p.add_argument("--preset", default="r4d_topo_attn", choices=list(TOURNEY_PRESETS))
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
    p.add_argument("--lp_epochs", type=int, default=10)
    p.add_argument("--bb_lr_mult", type=float, default=0.35)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--ssl_wd", type=float, default=1e-4)
    p.add_argument("--lam_jepa", type=float, default=2.0)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--polar_r", type=int, default=12)
    p.add_argument("--polar_t", type=int, default=24)
    p.add_argument("--ft_configs", default="flat_lpft,hier_vanilla,hier_lpft")
    p.add_argument("--enc_ckpt", default=None, help="Explicit SSL encoder checkpoint when --skip_ssl_if_exists is set")
    p.add_argument("--skip_ssl_if_exists", action="store_true")
    p.add_argument("--skip_frozen", action="store_true")
    p.add_argument("--tag_prefix", default="dino_jepa")
    p.add_argument("--live_progress_dir", default=None)
    p.add_argument("--out", default="results/spwnet_v2_dino_jepa_eval.json")
    args = p.parse_args()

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

    spec = TOURNEY_PRESETS[args.preset]
    model_args = types.SimpleNamespace(
        dropout=args.dropout,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        polar_r=args.polar_r,
        polar_t=args.polar_t,
    )
    default_enc = os.path.join(
        args.cache, "ver3", "runs", "spwnet_v2", "p0.05", f"seed{args.seed}",
        f"spwnet_v2_{args.preset}_dino_jepa_e{args.ssl_epochs}.pt",
    )
    enc_ckpt = args.enc_ckpt or default_enc

    if os.path.exists(enc_ckpt) and args.skip_ssl_if_exists:
        print(f"Reusing existing SSL Teacher encoder: {enc_ckpt}", flush=True)
        teacher = build_model_from_spec(spec, model_args).to(device)
        teacher.load_state_dict(torch.load(enc_ckpt, map_location=device, weights_only=True))
    else:
        teacher = pretrain_dino_jepa(
            spec,
            model_args,
            ds,
            sub,
            args.ssl_epochs,
            args.batch_size,
            args.ssl_lr,
            args.ssl_wd,
            args.lam_jepa,
            args.seed,
            device,
            enc_ckpt,
            grad_clip=args.grad_clip,
            live_progress_dir=args.live_progress_dir,
            preset=args.preset,
        )

    frozen_res = None
    if not args.skip_frozen:
        y_l = torch.as_tensor(ds.labels[lab_idx], device=device)
        y_v_np = ds.labels[ds.val]
        y_t_np = ds.labels[ds.test]
        fl = encode_spwnet(teacher, ds, lab_idx, device)
        fv = encode_spwnet(teacher, ds, ds.val, device)
        ft = encode_spwnet(teacher, ds, ds.test, device)
        knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
        knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
        lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
        lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
        print(
            f"[Frozen {args.preset}+DINO-JEPA frac={args.frac:g}] "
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
    cfg_map = {
        "flat_vanilla": ("r4d_topo_attn", 0, enc_ckpt),
        "flat_lpft": ("r4d_topo_attn", args.lp_epochs, enc_ckpt),
        "hier_vanilla": ("r4d_topo_attn_hier", 0, enc_ckpt),
        "hier_lpft": ("r4d_topo_attn_hier", args.lp_epochs, enc_ckpt),
        "flat_nossl": ("r4d_topo_attn", 0, None),
        "hier_nossl": ("r4d_topo_attn_hier", 0, None),
    }
    ft_results = {}
    for cfg in [c.strip() for c in args.ft_configs.split(",") if c.strip()]:
        if cfg not in cfg_map:
            raise ValueError(f"Unknown ft_config {cfg!r}, valid={list(cfg_map)}")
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
            args.batch_size,
            args.seed,
            device,
            ft_dir,
            args.tag_prefix,
            grad_clip=args.grad_clip,
            live_progress_dir=args.live_progress_dir,
        )

    payload = {
        "preset": args.preset,
        "ssl_mode": "dino_jepa",
        "frac": args.frac,
        "n_labeled": int(len(lab_idx)),
        "params": sum(p.numel() for p in teacher.parameters()),
        "active_factors": f"{teacher.active_factor_count()}/{teacher.in_dim}",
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
