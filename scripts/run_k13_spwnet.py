"""k13.10 SSL Pretraining + Frozen Probe + Geometry + Exact ver3 Default FT for SP-WNet v2 presets.

Runs the exact k13.10 SSL method (7-way synthetic defect injection + Hard-Negative Clean with
parallel dashed scanline distractors + 6x6 spatial localization + center-preserving 2-view SimCLR)
on any SP-WNet v2 preset (default: topo_ch1_nomlp_noattn, 132K params), then evaluates under the
exact unmodified ver3 default fine-tuning recipe (eval_ver3_ft.py::run_ver3_ft_one).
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

from run_spwnet_v2_tournament import TOURNEY_PRESETS, build_model_from_spec
from scripts.eval_frozen_and_stratified import (
    _compute_detail,
    _knn_predict,
    _linear_probe_once,
    _summarize_probe_runs,
)
from scripts.eval_ver3_ft import run_ver3_ft_one
from scripts.run_k13_ssl import (
    _dice_loss_from_logits,
    _get_grid_coords,
    _nt_xent,
    add_grain_matched_noise,
    estimate_die_grain,
    inject_synthetic_defects,
)
from scripts.run_spwnet_v2_ssl import _resolve_dies_path, _select_amp_dtype, encode_spwnet
from wafer import augment as A
from wafer import selfsup
from wafer.data import CLASSES, WM811K
from wafer.engine import set_seed
from wafer.models import to_input
from wafer.selfsup import V3, fail_ratio


class SPWNetK13SSL(nn.Module):
    """SP-WNet encoder + SSL-only heads (7-way cls, 6x6 loc from f12, 128-d SimCLR projector)."""

    def __init__(self, preset: str, c12: int = 56, num_synth_classes: int = 7):
        super().__init__()
        spec = dict(TOURNEY_PRESETS[preset])
        spec["hier_head"] = False
        margs = types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24)
        self.encoder = build_model_from_spec(spec, margs)
        dim = self.encoder.in_dim
        self.dim = dim
        self.cls_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_synth_classes),
        )
        # f12 is [B, c12, 12, 12] -> stride-2 conv gives [B, 1, 6, 6]
        self.loc_head = nn.Sequential(
            nn.Conv2d(c12, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
        )

    def forward(self, x_in: torch.Tensor):
        feat, f12, _ = self.encoder.encode_with_spatial(x_in)
        cls_logits = self.cls_head(feat)
        loc_logits = self.loc_head(f12).squeeze(1)  # [B, 6, 6]
        z = self.proj_head(feat)
        return cls_logits, loc_logits, z

    def forward_proj(self, x_in: torch.Tensor) -> torch.Tensor:
        feat, _, _ = self.encoder.encode_with_spatial(x_in)
        return self.proj_head(feat)


def pretrain_k13_spwnet(
    preset: str,
    ds: WM811K,
    sub: np.ndarray,
    args,
    device: torch.device,
    out_path: str,
) -> dict:
    set_seed(args.seed)
    B = args.batch_size
    steps = len(sub) // B
    total_steps = steps * args.ssl_epochs
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device) if use_amp else torch.float32

    model = SPWNetK13SSL(preset=preset).to(device)
    n_enc_params = sum(p.numel() for p in model.encoder.parameters())
    print(
        f"=== Phase 1 SSL: {preset}+k13.10 (enc_params={n_enc_params:,}, dim={model.dim}, "
        f"ep={args.ssl_epochs}, B={B}, steps={steps}, dtype={str(amp_dtype).split('.')[-1]}) ===",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: 0.5 * (1.0 + math.cos(math.pi * min(k, total_steps) / max(total_steps, 1)))
    )
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_path = out_path + ".ckpt"
    start_ep = 1
    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler.is_enabled() and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        print(f"--- Resuming {preset}+k13.10 from ep {start_ep}/{args.ssl_epochs} ---", flush=True)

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

            x_in_raw, y_syn, actual_mask = inject_synthetic_defects(
                x, coords, bg_noise_max=args.bg_noise_max, hard_neg_clean=True, edge_refine=False, scanline_hn=True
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

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                cls_logits, loc_logits, z1 = model(to_input(x_in_raw))
                z2 = model.forward_proj(to_input(v2))

            l_cls = F.cross_entropy(cls_logits.float(), y_syn)
            l_loc = F.binary_cross_entropy_with_logits(loc_logits.float(), tgt_loc) + _dice_loss_from_logits(
                loc_logits.float(), tgt_loc
            )
            l_con = _nt_xent(z1, z2, temp=V3["ssl_temp"])
            loss = l_cls + args.loc_weight * l_loc + args.con_weight * l_con

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep}, step={s}: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()

            tot_loss += float(loss.item())
            tot_a1 += float(l_cls.item() + l_loc.item())
            tot_a2 += float(args.con_weight * l_con.item())

        dt = time.time() - t0
        last_stats = dict(
            epoch=ep,
            loss=round(tot_loss / steps, 4),
            synth_loc=round(tot_a1 / steps, 4),
            con=round(tot_a2 / steps, 4),
            sec=round(dt, 1),
        )
        print(
            f"[{preset}+k13.10] ep {ep:02d}/{args.ssl_epochs} "
            f"loss={last_stats['loss']:.4f} (synth+loc={last_stats['synth_loc']:.4f}, con={last_stats['con']:.4f}) "
            f"{last_stats['sec']:.1f}s",
            flush=True,
        )

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp_ck = ckpt_path + ".tmp"
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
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
    print(f"--- saved {preset}+k13.10 encoder -> {out_path} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats


def evaluate_spwnet_frozen_and_geometry(
    preset: str, enc_path: str, ds: WM811K, lab_idx: np.ndarray, device: torch.device
) -> tuple[dict, dict]:
    spec = dict(TOURNEY_PRESETS[preset])
    spec["hier_head"] = False
    margs = types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24)
    enc = build_model_from_spec(spec, margs).to(device)
    sd = torch.load(enc_path, map_location="cpu", weights_only=True)
    enc.load_state_dict({k: v for k, v in sd.items() if not k.startswith("head.")}, strict=False)
    enc.eval()

    y_l = torch.as_tensor(ds.labels[lab_idx], device=device)
    y_v_np = ds.labels[ds.val]
    y_t_np = ds.labels[ds.test]
    fl = encode_spwnet(enc, ds, lab_idx, device)
    fv = encode_spwnet(enc, ds, ds.val, device)
    ft = encode_spwnet(enc, ds, ds.test, device)

    knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
    knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
    lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
    lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
    print(
        f"[Frozen {preset}+k13.10] kNN={knn_val['macro_f1']:.4f}/{knn_tst['macro_f1']:.4f} "
        f"(S={knn_val['scratch_f1']:.4f}/{knn_tst['scratch_f1']:.4f}) | "
        f"Lin(cw)={lin_cw['val_macro_mean']:.4f}/{lin_cw['test_macro_mean']:.4f} | "
        f"Lin(unw)={lin_unw['val_macro_mean']:.4f}/{lin_unw['test_macro_mean']:.4f} "
        f"(S={lin_unw['val_scratch_mean']:.4f}/{lin_unw['test_scratch_mean']:.4f})",
        flush=True,
    )
    frozen = {
        "ckpt": enc_path,
        "knn_val": knn_val,
        "knn_test": knn_tst,
        "linear_cw_inv": lin_cw,
        "linear_unweighted": lin_unw,
    }

    # Geometry on val
    f = fv.cpu()
    fr_val = fail_ratio(ds)[ds.val]
    f_c = f - f.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(f_c)
    p = (sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(p * p.log()).sum()))
    _, _, vh = torch.linalg.svd(f_c, full_matrices=False)
    pc1 = (f_c @ vh[0]).numpy()
    corr_pc1 = float(abs(np.corrcoef(pc1, fr_val)[0, 1]))
    means = {}
    for ci, cname in enumerate(CLASSES):
        m_c = y_v_np == ci
        if m_c.any():
            means[cname] = F.normalize(f[m_c].mean(0, keepdim=True), dim=-1).squeeze(0)
    cos_sn = float((means["Scratch"] * means["none"]).sum())
    cos_dl = float((means["Donut"] * means["Loc"]).sum())
    geom = {
        "dim": int(f.shape[1]),
        "eff_rank": round(eff_rank, 2),
        "abs_corr_pc1_fail_ratio": round(corr_pc1, 4),
        "cos_scratch_none": round(cos_sn, 4),
        "cos_donut_loc": round(cos_dl, 4),
    }
    print(
        f"[Geometry {preset}+k13.10] eff_rank={eff_rank:.1f}/{f.shape[1]} "
        f"|corr(PC1,fr)|={corr_pc1:.3f} cos(S,n)={cos_sn:.4f} cos(D,L)={cos_dl:.4f}",
        flush=True,
    )
    return frozen, geom


def run_smoke_test(args, device: torch.device) -> None:
    print(f"=== SPWNet k13.10 Smoke Test (preset={args.preset}, device={device}) ===", flush=True)
    set_seed(args.seed)
    B, H, W = 16, 96, 96
    coords = _get_grid_coords(H, device)
    _, _, rr, _ = coords
    disk = rr <= 0.95
    x = torch.zeros((B, 1, H, W), dtype=torch.float32, device=device)
    x[:, 0, disk] = 1.0
    x[(torch.rand(B, 1, H, W, device=device) < 0.08) & disk.view(1, 1, H, W)] = 2.0

    model = SPWNetK13SSL(preset=args.preset).to(device)
    x_out, y_syn, actual = inject_synthetic_defects(
        x, coords, bg_noise_max=args.bg_noise_max, hard_neg_clean=True, scanline_hn=True
    )
    tgt_loc = F.max_pool2d(actual.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
    cls_l, loc_l, z1 = model(to_input(x_out))
    z2 = model.forward_proj(to_input(A.rotate(x_out)))
    loss = (
        F.cross_entropy(cls_l, y_syn)
        + args.loc_weight * (F.binary_cross_entropy_with_logits(loc_l, tgt_loc) + _dice_loss_from_logits(loc_l, tgt_loc))
        + args.con_weight * _nt_xent(z1, z2, temp=V3["ssl_temp"])
    )
    assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"
    loss.backward()
    g_norm = sum(p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None)
    assert g_norm > 0.0, "Zero encoder grad!"

    # Verify clean state_dict load into fresh flat SPWNet for eval_ver3_ft
    spec = dict(TOURNEY_PRESETS[args.preset])
    spec["hier_head"] = False
    margs = types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24)
    ft_model = build_model_from_spec(spec, margs)
    bb_sd = {k: v for k, v in model.encoder.state_dict().items() if not k.startswith("head.")}
    missing, unexpected = ft_model.load_state_dict(bb_sd, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"
    assert all(k.startswith("head.") for k in missing), f"Missing non-head keys: {missing}"
    print(
        f"[smoke {args.preset}+k13.10] params={sum(p.numel() for p in ft_model.parameters()):,} "
        f"loss={loss.item():.4f} grad_norm={g_norm:.3f} ver3_ft_compat=OK",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="topo_ch1_nomlp_noattn", choices=list(TOURNEY_PRESETS))
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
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
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if args.smoke_test:
        run_smoke_test(args, device)
        return

    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, args.seed)
    sub_path = os.path.join(args.cache, "ver3", "ssl_subset_random.npy")
    if os.path.exists(sub_path):
        sub = np.load(sub_path)
    else:
        sub, _ = selfsup.select_subset(ds, V3["r0"], V3["n_sub"], args.seed)
        os.makedirs(os.path.dirname(sub_path), exist_ok=True)
        np.save(sub_path, sub)

    dies_path = _resolve_dies_path(args.cache, args.dies)
    dies_all = np.load(dies_path)[:, 2] if dies_path else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None

    enc_path = os.path.join(
        args.cache,
        "ver3",
        "runs",
        "spwnet_v2",
        f"p{args.frac:g}",
        f"seed{args.seed}",
        f"spwnet_v2_{args.preset}_k13_10_e{args.ssl_epochs}.pt",
    )
    out_json = args.out or os.path.join(REPO_ROOT, "results", f"spwnet_v2_{args.preset}_k13_10_eval.json")
    out_dir = os.path.dirname(os.path.abspath(out_json))

    t_start = time.time()
    ssl_stats = {}
    if not os.path.exists(enc_path):
        ssl_stats = pretrain_k13_spwnet(args.preset, ds, sub, args, device, enc_path)
    else:
        print(f"=== Reusing existing SSL encoder: {enc_path} ===", flush=True)

    frozen, geometry = evaluate_spwnet_frozen_and_geometry(args.preset, enc_path, ds, lab_idx, device)

    # Exact unmodified ver3 default fine-tuning (bs=256, 90ep, lr=1e-3, wd=3e-4, pow=0.0, rotate_only, flat head)
    ft_res = run_ver3_ft_one(
        name=f"{args.preset}_k13_10",
        backbone="spwnet",
        preset=args.preset,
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
        "preset": args.preset,
        "ssl_mode": "k13.10",
        "ft_recipe": "exact_ver3_simclr_ft",
        "frac": args.frac,
        "seed": args.seed,
        "ssl_epochs": args.ssl_epochs,
        "ft_epochs": args.ft_epochs,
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
