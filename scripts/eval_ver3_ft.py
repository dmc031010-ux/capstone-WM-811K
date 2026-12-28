"""Exact ver3 SimCLR Fine-Tuning evaluator for apples-to-apples comparison across backbones & SSL checkpoints.

Replicates wafer/selfsup.py::finetune() for method='ver3' (--v3_nopl):
  - 90 epochs (3 rounds x 30 ep), B=256, steps=ceil(len(lab_idx)/B)
  - AdamW(lr=1e-3, weight_decay=3e-4), constant LR (cosine=False, warmup=0)
  - BalancedSampler(y_lab, seed=0, power=0.0)
  - Weak augmentation: A.weak(..., "rotate") ONLY (no hflip)
  - Standard flat 9-class linear head + CrossEntropyLoss (no label smoothing, no grad_clip)
  - Best checkpoint selected by Val Macro F1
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
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs
from run_spwnet_v2_tournament import NONE_IDX, SCRATCH_IDX, TOURNEY_PRESETS, _stratify, build_model_from_spec
from scripts.run_spwnet_v2_ssl import _resolve_dies_path, _select_amp_dtype
from scripts.run_wafer_recl import _build_resnet18_encoder
from sp_wnet import optimize_class_scales
from wafer import augment as A
from wafer import models as wmodels
from wafer.data import NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed


def run_ver3_ft_one(
    name: str,
    backbone: str,
    preset: str | None,
    enc_ckpt: str | None,
    ds: WM811K,
    lab_idx: np.ndarray,
    dies_val,
    dies_test,
    device: torch.device,
    out_dir: str,
    epochs: int = 90,
    batch_size: int = 256,
    lr: float = 1e-3,
    wd: float = 3e-4,
    seed: int = 0,
):
    set_seed(seed)
    if backbone.startswith(("resnet18", "wmr131k")):
        model = _build_resnet18_encoder(num_classes=NUM_CLASSES, arch=backbone).to(device)
        if enc_ckpt is not None:
            sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
            bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
            missing, unexpected = model.load_state_dict(bb_sd, strict=False)
            print(f"[ver3-FT:{name}] loaded {enc_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    else:
        assert preset is not None and preset in TOURNEY_PRESETS
        spec = dict(TOURNEY_PRESETS[preset])
        spec["hier_head"] = False  # strict ver3 flat 9-class linear head
        margs = types.SimpleNamespace(dropout=0.1, hidden_dim=128, n_blocks=2, polar_r=12, polar_t=24)
        model = build_model_from_spec(spec, margs).to(device)
        if enc_ckpt is not None:
            sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
            bb_sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
            missing, unexpected = model.load_state_dict(bb_sd, strict=False)
            print(f"[ver3-FT:{name}] loaded {enc_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    y_lab = ds.labels[lab_idx]
    steps = math.ceil(len(lab_idx) / batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device) if not backbone.startswith("resnet18") else torch.float16
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    sampler = BalancedSampler(y_lab, seed, power=0.0)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"ver3ft_{name}_s{seed}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0
    t0 = time.time()

    print(
        f"=== [ver3-FT:{name}] backbone={backbone} preset={preset} ep={epochs} B={batch_size} "
        f"lr={lr} wd={wd} pow=0.0 aug=rotate_only head=flat dtype={str(amp_dtype).split('.')[-1]} ===",
        flush=True,
    )
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps):
            li = lab_idx[sampler(batch_size)]
            yl = torch.from_numpy(ds.labels[li]).to(device).long()
            with torch.no_grad():
                xl = A.weak(ds.fetch(li, device), "rotate")
                xin = wmodels.to_input(xl)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xin).float()
            loss = F.cross_entropy(logits, yl)
            if not torch.isfinite(loss):
                raise RuntimeError(f"[ver3-FT:{name}] non-finite loss at ep={ep}: {loss.item()}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tot += float(loss.item())

        val_probs = predict_probs(model, ds, ds.val, device)
        val_m = compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if ep % 15 == 0 or ep == epochs:
            cm = val_m["confusion"]
            print(
                f"  ep={ep:02d}/{epochs} loss={tot/steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                f"best={best_val_f1:.4f}@{best_ep} S_F1={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    ft_sec = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_probs = predict_probs(model, ds, ds.val, device)
    test_probs = predict_probs(model, ds, ds.test, device)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    val_strat = _stratify(ds.labels[ds.val], val_probs, dies_val)
    val_tuned_strat = _stratify(ds.labels[ds.val], val_probs, dies_val, scales=scales)
    test_strat = _stratify(ds.labels[ds.test], test_probs, dies_test)
    test_tuned_strat = _stratify(ds.labels[ds.test], test_probs, dies_test, scales=scales)
    lat_ms = benchmark_latency_ms(model, device)

    va, ta, tt = val_strat["all"], test_strat["all"], test_tuned_strat["all"]
    cm_t = ta["confusion"]
    print(
        f"[DONE ver3-FT:{name}] sec={ft_sec:.1f}s ms={lat_ms:.4f} | "
        f"Val={va['macro_f1']:.4f} (S={va['per_class_f1']['Scratch']:.4f}) | "
        f"Test={ta['macro_f1']:.4f} (T={tt['macro_f1']:.4f}, S={ta['per_class_f1']['Scratch']:.4f}, "
        f"S->n={cm_t[SCRATCH_IDX][NONE_IDX]}, n->S={cm_t[NONE_IDX][SCRATCH_IDX]}) | "
        f"<1200={test_strat['small_lt1200']['macro_f1']:.4f} >=1200={test_strat['large_ge1200']['macro_f1']:.4f}",
        flush=True,
    )
    return {
        "name": name,
        "backbone": backbone,
        "preset": preset,
        "enc_ckpt": enc_ckpt,
        "params": sum(p.numel() for p in model.parameters()),
        "ft_sec": round(ft_sec, 1),
        "ms_per_wafer": round(lat_ms, 5),
        "best_epoch": best_ep,
        "val": val_strat,
        "val_tuned": val_tuned_strat,
        "test_argmax": test_strat,
        "test_tuned": test_tuned_strat,
        "scales": [float(s) for s in scales],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True)
    p.add_argument("--dies", default=None)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--enc_seed", type=int, default=None, help="Seed directory of pretrained encoder ckpt (defaults to --seed)")
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--out", default="results/ver3_ft_fair_comparison.json")
    p.add_argument(
        "--targets",
        default="resnet18_recl_nc,r4d_recl_nc,r4d_fast_recl_nc,r4d_fast_nossl",
        help="Comma-separated target names to evaluate under exact ver3 FT",
    )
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

    enc_seed = args.seed if args.enc_seed is None else args.enc_seed
    r_base = os.path.join(args.cache, "ver3", "runs", "resnet18", "p0.05", f"seed{enc_seed}")
    s_base = os.path.join(args.cache, "ver3", "runs", "spwnet_v2", "p0.05", f"seed{enc_seed}")
    registry = {
        "resnet18_nossl": ("resnet18", None, None),
        "resnet18_s16_nossl": ("resnet18_s16", None, None),
        "resnet18_l3_zpool_nossl": ("resnet18_l3_zpool", None, None),
        "resnet18_ms_zpool_nossl": ("resnet18_ms_zpool", None, None),
        "resnet18_s16_zpool_nossl": ("resnet18_s16_zpool", None, None),
        "resnet18_s16_zpool_b128_nossl": ("resnet18_s16_zpool_b128", None, None),
        "resnet18_s16_zpool_b128_z45_65_nossl": ("resnet18_s16_zpool_b128_z45_65", None, None),
        "resnet18_s16_zpool_b128_z45_90_nossl": ("resnet18_s16_zpool_b128_z45_90", None, None),
        "resnet18_s16_zpool_b128_z60_80_nossl": ("resnet18_s16_zpool_b128_z60_80", None, None),
        "resnet18_s16_zpool_b128_zavg_nossl": ("resnet18_s16_zpool_b128_zavg", None, None),
        "resnet18_s16_zpool_b128_top3_nossl": ("resnet18_s16_zpool_b128_top3", None, None),
        "resnet18_s16_zpool_b192_nossl": ("resnet18_s16_zpool_b192", None, None),
        "resnet18_s16_zpool_b256_nossl": ("resnet18_s16_zpool_b256", None, None),
        "resnet18_s16_zpool_b128_dil2_nossl": ("resnet18_s16_zpool_b128_dil2", None, None),
        "resnet18_s16_zpool_b64_nossl": ("resnet18_s16_zpool_b64", None, None),
        "resnet18_s16_zpool_b36_nossl": ("resnet18_s16_zpool_b36", None, None),
        "resnet18_s16_zpool_ln_nossl": ("resnet18_s16_zpool_ln", None, None),
        "resnet18_s16_zpool_cshared_nossl": ("resnet18_s16_zpool_cshared", None, None),
        "resnet18_s16_zpool_r70_nossl": ("resnet18_s16_zpool_r70", None, None),
        "resnet18_s16_zpool_r40_nossl": ("resnet18_s16_zpool_r40", None, None),
        "resnet18_simclr": ("resnet18", None, os.path.join(r_base, "simclr_random_cut_e50.pt")),
        "resnet18_recl_nc": ("resnet18", None, os.path.join(r_base, "recl_nc_resnet18_e50.pt")),
        "r4d_recl_nc": ("spwnet", "r4d_topo_attn", os.path.join(s_base, "spwnet_v2_r4d_topo_attn_recl_nc_e50.pt")),
        "r4d_fast_recl_nc": ("spwnet", "r4d_fast", os.path.join(s_base, "spwnet_v2_r4d_fast_recl_nc_e50.pt")),
        "r4d_fast_nossl": ("spwnet", "r4d_fast", None),
        "topo_min_recl_nc": ("spwnet", "topo_ch1_nomlp_noattn", os.path.join(s_base, "spwnet_v2_topo_ch1_nomlp_noattn_recl_nc_e50.pt")),
        "topo_min_nossl": ("spwnet", "topo_ch1_nomlp_noattn", None),
        "nof12_nossl": ("spwnet", "topo_min_avg_nof12", None),
        "nof12_recl_nc": ("spwnet", "topo_min_avg_nof12", os.path.join(s_base, "spwnet_v2_topo_min_avg_nof12_recl_nc_e50.pt")),
        "nof12_recl_nc_4view": ("spwnet", "topo_min_avg_nof12", os.path.join(s_base, "spwnet_v2_topo_min_avg_nof12_recl_nc_4view_e50.pt")),
        "nof12_recl_nc_1twin": ("spwnet", "topo_min_avg_nof12", os.path.join(s_base, "spwnet_v2_topo_min_avg_nof12_recl_nc_1twin_e50.pt")),
        "nof12_recl_nc_noloc": ("spwnet", "topo_min_avg_nof12", os.path.join(s_base, "spwnet_v2_topo_min_avg_nof12_recl_nc_noloc_e50.pt")),
        "nof12_recl_nc_min": ("spwnet", "topo_min_avg_nof12", os.path.join(s_base, "spwnet_v2_topo_min_avg_nof12_recl_nc_min_e50.pt")),
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    results = {}
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as fh:
            results = json.load(fh).get("results", {})

    for tgt in [t.strip() for t in args.targets.split(",") if t.strip()]:
        if tgt not in registry:
            raise ValueError(f"Unknown target {tgt!r}, valid={list(registry)}")
        bb, preset, ckpt = registry[tgt]
        if ckpt is not None and not os.path.exists(ckpt):
            raise FileNotFoundError(f"Missing encoder checkpoint for {tgt}: {ckpt}")
        results[tgt] = run_ver3_ft_one(
            tgt, bb, preset, ckpt, ds, lab_idx, dies_val, dies_test, device, out_dir,
            epochs=args.epochs, seed=args.seed,
        )
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "recipe": "exact_ver3_simclr_ft",
                    "frac": args.frac,
                    "seed": args.seed,
                    "epochs": args.epochs,
                    "lr": 1e-3,
                    "wd": 3e-4,
                    "sample_pow": 0.0,
                    "aug": "rotate_only",
                    "head": "flat_linear_9",
                    "ver3_simclr_reference": {
                        "source": "runs/resnet18/p0.05/seed0/ver3_ssl50_ft30/metrics.json",
                        "val_macro_f1": 0.8202,
                        "val_s_f1": 0.5526,
                        "test_macro_f1": 0.8391,
                        "test_s_f1": 0.6161,
                        "test_s_to_n": 30,
                        "test_n_to_s": 19,
                    },
                    "results": results,
                },
                fh,
                indent=2,
            )
    print(f"=== Saved {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
