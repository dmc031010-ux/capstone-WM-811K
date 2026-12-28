"""Origin-preserving SimCLR (no shift/crop) vs RZP 3-zone pooling ablation + exact_ver3_simclr_ft.

Tests whether RadialZonePool2d (RZP) genuinely improves standard SimCLR once origin-breaking
augmentations (crop, shift) are removed, using the exact same evaluation pipeline as run_hybrid_ssl.py.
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

from scripts.eval_ver3_ft import run_ver3_ft_one
from scripts.run_k13_ssl import evaluate_encoder_geometry, evaluate_frozen_encoder
from scripts.run_spwnet_v2_ssl import _resolve_dies_path
from scripts.run_wafer_recl import _build_resnet18_encoder
from wafer import augment as A
from wafer import selfsup
from wafer.data import WM811K
from wafer.engine import set_seed
from wafer.models import to_input
from wafer.selfsup import V3

AUG_MODES = {
    "full": ("crop", "cutout", "noise", "rotate", "shift"),
    "origin_safe": ("cutout", "noise", "rotate"),
    "rot_noise": ("noise", "rotate"),
}

ARCH_CHOICES = [
    "resnet18",
    "resnet18_zpool",
    "resnet18_zpool_b128",
    "resnet18_zpool_b256",
    "resnet18_l3",
    "resnet18_l3_zpool_b128",
    "resnet18_s16",
    "resnet18_s16_zpool_b128",
]


def _simclr_view(x: torch.Tensor, ops: tuple[str, ...]) -> torch.Tensor:
    return A.strong(A.rotate(x), None, 0.0, keep=False, ops=ops)


def pretrain_simclr_ablation(
    backbone: str,
    ds: WM811K,
    sub: np.ndarray,
    args,
    device: torch.device,
    out_ckpt: str,
) -> dict:
    set_seed(args.seed)
    enc = _build_resnet18_encoder(num_classes=None, arch=backbone)
    with torch.no_grad():
        dim = enc(torch.zeros(2, 1, ds.size, ds.size)).shape[1]
    proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, 128))
    model = nn.Sequential(enc, proj).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.ssl_lr, weight_decay=args.ssl_wd)
    B = args.batch_size
    steps = max(1, len(sub) // B)
    total_steps = steps * args.ssl_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1.0 + math.cos(math.pi * k / max(total_steps, 1))))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    ops = AUG_MODES[args.aug_mode]
    ckpt_path = out_ckpt + ".ckpt"
    start_ep = 1
    rng = np.random.default_rng(args.seed)
    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler.is_enabled() and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        start_ep = int(ck["epoch"]) + 1
        print(f"--- Resuming SimCLR ({args.aug_mode}) from ep {start_ep}/{args.ssl_epochs} ---", flush=True)

    labels = torch.arange(B, device=device)
    print(
        f"=== SimCLR [{args.aug_mode}] {backbone} (params={sum(p.numel() for p in enc.parameters()):,}, "
        f"dim={dim}, ep={args.ssl_epochs}, B={B}, steps={steps}, ops={ops}) ===",
        flush=True,
    )

    last_stats = {}
    for ep in range(start_ep, args.ssl_epochs + 1):
        model.train()
        t0 = time.time()
        tot = 0.0
        perm = rng.permutation(sub)
        for s in range(steps):
            idx = np.sort(perm[s * B : (s + 1) * B])
            with torch.no_grad():
                x = ds.fetch(idx, device)
                v = to_input(torch.cat([_simclr_view(x, ops), _simclr_view(x, ops)], dim=0))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                z = F.normalize(model(v).float(), dim=1)
            sim = z @ z.T / V3["ssl_temp"]
            sim.fill_diagonal_(-1e4)
            target = torch.cat([labels + B, labels], dim=0)
            loss = F.cross_entropy(sim, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SimCLR loss at ep={ep} step={s}: {loss.item()}")
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            sched.step()
            tot += float(loss.item())

        dt = time.time() - t0
        last_stats = {"epoch": ep, "loss": round(tot / steps, 4), "sec": round(dt, 1)}
        print(f"[simclr:{args.aug_mode} {backbone}] ep {ep:02d}/{args.ssl_epochs} loss={last_stats['loss']:.4f} {dt:.1f}s", flush=True)

        os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
        tmp_ck = ckpt_path + ".tmp"
        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "rng": rng.bit_generator.state,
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
    print(f"--- Saved SimCLR encoder -> {out_ckpt} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats


def run_smoke_test(device: torch.device) -> None:
    print(f"=== SimCLR Origin-Safe + RZP Smoke Test (device={device}) ===", flush=True)
    set_seed(0)
    B, H, W = 8, 96, 96
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=device), torch.linspace(-1, 1, W, device=device), indexing="ij")
    disk = (xx * xx + yy * yy) <= 0.90
    x = torch.zeros((B, 1, H, W), device=device)
    x[:, 0, disk] = 1.0
    x[(torch.rand(B, 1, H, W, device=device) < 0.06) & disk.view(1, 1, H, W)] = 2.0

    for bb, exp_dim in [("resnet18", 512), ("resnet18_zpool_b128", 128)]:
        enc = _build_resnet18_encoder(num_classes=None, arch=bb).to(device)
        dim = enc(to_input(x)).shape[1]
        assert dim == exp_dim, f"Expected {exp_dim}, got {dim}"
        proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, 128)).to(device)
        model = nn.Sequential(enc, proj)
        ops = AUG_MODES["origin_safe"]
        v = to_input(torch.cat([_simclr_view(x, ops), _simclr_view(x, ops)], dim=0))
        z = F.normalize(model(v).float(), dim=1)
        sim = z @ z.T / V3["ssl_temp"]
        sim.fill_diagonal_(-1e4)
        labels = torch.arange(B, device=device)
        loss = F.cross_entropy(sim, torch.cat([labels + B, labels], dim=0))
        assert torch.isfinite(loss)
        loss.backward()
        g_norm = sum(p.grad.norm().item() for p in enc.parameters() if p.grad is not None)
        assert g_norm > 0.0
        ft_m = _build_resnet18_encoder(num_classes=9, arch=bb).to(device)
        bb_sd = {k: v for k, v in enc.state_dict().items() if not k.startswith("fc.")}
        miss, unexp = ft_m.load_state_dict(bb_sd, strict=False)
        assert len(unexp) == 0 and set(miss) == {"fc.weight", "fc.bias"}
        assert ft_m(to_input(x)).shape == (B, 9)
        print(f"[smoke simclr/{bb:20s}] params={sum(p.numel() for p in enc.parameters()):,} dim={dim} loss={loss.item():.4f} OK", flush=True)
    print("=== SimCLR RZP smoke test PASSED ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Origin-safe SimCLR + RZP ablation")
    p.add_argument("--backbone", choices=ARCH_CHOICES, default="resnet18_zpool_b128")
    p.add_argument("--aug_mode", choices=list(AUG_MODES), default="origin_safe")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ssl_lr", type=float, default=V3["ssl_lr"])
    p.add_argument("--ssl_wd", type=float, default=1e-4)
    p.add_argument("--tag", default=None)
    p.add_argument("--no_resume", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if args.smoke_test:
        run_smoke_test(device)
        return

    slug = args.tag or f"simclr_{args.aug_mode}"
    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, args.seed)

    sub_path = os.path.join(args.cache, "ver3", "ssl_subset_random.npy") if args.seed == 0 else os.path.join(
        args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{args.seed}", "ssl_subset_random.npy"
    )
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
        args.cache, "ver3", "runs", args.backbone, f"p{args.frac:g}", f"seed{args.seed}",
        f"{slug}_{args.backbone}_e{args.ssl_epochs}.pt",
    )
    out_json = args.out or os.path.join(REPO_ROOT, "results", f"{slug}_{args.backbone}_p{args.frac:g}_s{args.seed}_eval.json")
    out_dir = os.path.dirname(os.path.abspath(out_json))

    t_start = time.time()
    ssl_stats = {}
    if not os.path.exists(enc_path):
        ssl_stats = pretrain_simclr_ablation(args.backbone, ds, sub, args, device, enc_path)
    else:
        print(f"=== Reusing existing SimCLR encoder: {enc_path} ===", flush=True)

    frozen = evaluate_frozen_encoder(enc_path, ds, lab_idx, device, arch=args.backbone, tag=slug)
    geometry = evaluate_encoder_geometry(enc_path, ds, device, arch=args.backbone, tag=slug)
    ft_res = run_ver3_ft_one(
        name=f"{args.backbone}_{slug}",
        backbone=args.backbone,
        preset=None,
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
        "mode": f"simclr_{args.aug_mode}",
        "slug": slug,
        "backbone": args.backbone,
        "aug_mode": args.aug_mode,
        "ops": list(AUG_MODES[args.aug_mode]),
        "ft_recipe": "exact_ver3_simclr_ft",
        "frac": args.frac,
        "seed": args.seed,
        "ssl_epochs": args.ssl_epochs,
        "ft_epochs": args.ft_epochs,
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
