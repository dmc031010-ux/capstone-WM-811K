"""Unified benchmark and ablation runner for CNN, TinyViT, and SP-WNet variants.

Reuses existing WM-811K dataset caching/splits, augmentations, and metrics without modifying existing files.
Example:
  python run_spwnet_bench.py --cache F:\\umm_export\\umm_models\\wafer_cache --frac 0.05 --seed 0
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from sp_wnet import ClassBalancedFocalLoss, SPWNet, TinyViT, optimize_class_scales
from wafer import augment as A
from wafer import models as wmodels
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed
from wafer.progress import log_line, pbar


def build_benchmark_model(name: str, num_classes: int, full_stem: str, dropout: float):
    if name == "cnn":
        wmodels.USE_SA = False
        wmodels.SOFT_STEM = False
        wmodels.INPUT_DILATE = 0
        wmodels.IMAGENET = False
        return wmodels.build_model("resnet18", num_classes)
    if name == "vit":
        return TinyViT(num_classes=num_classes, img_size=96, patch_size=8, dim=192, depth=4, heads=4, dropout=dropout)
    if name == "spwnet_1d":
        return SPWNet(num_classes=num_classes, stem_mode="1d", hidden_dim=128, n_blocks=3, use_gate=False, dropout=dropout)
    if name == "spwnet_2d":
        return SPWNet(num_classes=num_classes, stem_mode="2d", hidden_dim=128, n_blocks=3, use_gate=False, dropout=dropout)
    if name == "spwnet_gate":
        return SPWNet(num_classes=num_classes, stem_mode=full_stem, hidden_dim=128, n_blocks=3, use_gate=True, dropout=dropout)
    if name == "spwnet_full":
        return SPWNet(num_classes=num_classes, stem_mode=full_stem, hidden_dim=128, n_blocks=3, use_gate=True, dropout=dropout)
    raise ValueError(f"Unknown model {name!r}")


@torch.no_grad()
def predict_probs(model, ds, idx, device, bs: int = 1024):
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(idx), bs):
        xb = wmodels.to_input(ds.fetch(idx[i:i + bs], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(xb).float()
        probs.append(F.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, scales=None):
    pred = (probs * scales[None, :]).argmax(1) if scales is not None else probs.argmax(1)
    labels = list(range(NUM_CLASSES))
    pc = f1_score(y_true, pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=labels)
    return dict(
        macro_f1=float(pc.mean()),
        weighted_f1=float(f1_score(y_true, pred, labels=labels, average="weighted", zero_division=0)),
        acc=float((y_true == pred).mean()),
        per_class_f1={CLASSES[i]: round(float(pc[i]), 4) for i in range(NUM_CLASSES)},
        confusion=cm.tolist(),
    )


@torch.no_grad()
def benchmark_latency_ms(model, device, n_batch: int = 128, n_iters: int = 30) -> float:
    model.eval()
    x = torch.rand(n_batch, 1, 96, 96, device=device)
    use_amp = device.type == "cuda"
    for _ in range(5):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / (n_iters * n_batch)


def train_epochs(model, ds, lab_idx, sampler, criterion, opt, sched, scaler, device, epochs, batch_size, lr_gate_reg=1e-3, best_path=None, desc="SP-WNet"):
    steps = math.ceil(len(lab_idx) / batch_size)
    best_val_f1 = -1.0
    use_amp = device.type == "cuda"
    is_sp = isinstance(model, SPWNet)

    ep_bar = pbar(range(1, epochs + 1), total=epochs, desc=desc, unit="ep", leave=True)
    for ep in ep_bar:
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = lab_idx[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if is_sp and model.use_gate:
                    logits, z_in, g = model(x, return_aux=True)
                    loss = criterion(logits, y) + lr_gate_reg * g.float().mean()
                else:
                    logits = model(x)
                    loss = criterion(logits, y)
                    z_in = None

            scaler.scale(loss).backward()
            if is_sp and model.use_gate and z_in is not None and z_in.grad is not None:
                model.update_sensitivity(z_in.grad, y)
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            tot += float(loss.item())

        val_probs = predict_probs(model, ds, ds.val, device)
        val_m = compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            if best_path:
                torch.save(model.state_dict(), best_path)
        if ep % 5 == 0 or ep == epochs:
            log_line(f"  ep={ep:02d}/{epochs} loss={tot / steps:.4f} val_macro_f1={val_m['macro_f1']:.4f} val_scratch_f1={val_m['per_class_f1']['Scratch']:.4f}")
        ep_bar.set_postfix(loss=f"{tot / steps:.4f}", val_f1=f"{val_m['macro_f1']:.4f}", best=f"{best_val_f1:.4f}")


def save_sensitivity_heatmap(sens_matrix: np.ndarray, factor_names: list, out_png: str):
    """Visualize normalized class x top-factor gradient sensitivity (matplotlib or Pillow fallback)."""
    top_indices = np.argsort(sens_matrix.max(axis=0))[::-1][:24]
    sub = sens_matrix[:, top_indices]
    sub_norm = sub / np.maximum(sub.max(axis=1, keepdims=True), 1e-8)
    f_labels = [factor_names[i] for i in top_indices]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 5.5))
        im = ax.imshow(sub_norm, aspect="auto", cmap="YlOrRd")
        ax.set_yticks(range(len(CLASSES)))
        ax.set_yticklabels(CLASSES)
        ax.set_xticks(range(len(f_labels)))
        ax.set_xticklabels(f_labels, rotation=45, ha="right", fontsize=8)
        ax.set_title("SP-WNet Class-Normalized Gradient Sensitivity (Top-24 Geometric Factors)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
    except ImportError:
        from PIL import Image, ImageDraw
        left_w, top_h, cell_w, cell_h, bot_h = 110, 36, 42, 32, 110
        w = left_w + len(f_labels) * cell_w + 20
        h = top_h + len(CLASSES) * cell_h + bot_h
        img = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((left_w, 10), "SP-WNet Class-Normalized Gradient Sensitivity (Top-24)", fill=(20, 20, 20))
        for r, cname in enumerate(CLASSES):
            y0 = top_h + r * cell_h
            draw.text((10, y0 + 10), cname, fill=(20, 20, 20))
            for c, val in enumerate(sub_norm[r]):
                x0 = left_w + c * cell_w
                # YlOrRd-like gradient: light yellow (255,255,204) -> orange (253,141,60) -> dark red (189,0,38)
                v = float(np.clip(val, 0.0, 1.0))
                if v < 0.5:
                    t = v * 2.0
                    rgb = (int(255 - 2 * t), int(255 - 114 * t), int(204 - 144 * t))
                else:
                    t = (v - 0.5) * 2.0
                    rgb = (int(253 - 64 * t), int(141 - 141 * t), int(60 - 22 * t))
                draw.rectangle([x0, y0, x0 + cell_w - 2, y0 + cell_h - 2], fill=rgb, outline=(220, 220, 220))
                txt_col = (255, 255, 255) if v > 0.65 else (20, 20, 20)
                draw.text((x0 + 6, y0 + 10), f"{v:.2f}", fill=txt_col)
        for c, fl in enumerate(f_labels):
            x0 = left_w + c * cell_w
            y_base = top_h + len(CLASSES) * cell_h + 6
            lbl = Image.new("RGBA", (105, 16), (255, 255, 255, 0))
            ImageDraw.Draw(lbl).text((0, 0), fl[:16], fill=(20, 20, 20, 255))
            rot = lbl.rotate(45, expand=True)
            img.paste(rot, (max(0, x0 - 12), y_base), rot)
        img.save(out_png)


def run_benchmark(args):
    device = torch.device(args.device)
    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, args.seed)
    counts = np.bincount(ds.labels[lab_idx], minlength=NUM_CLASSES)
    os.makedirs(args.out_dir, exist_ok=True)
    criterion = ClassBalancedFocalLoss(counts, beta=0.999, gamma=1.5).to(device)

    summary_rows = []
    eff_rows = []
    interp_payload = {}

    for mname in args.models:
        print(f"\n=== Training {mname} (frac={args.frac}, seed={args.seed}, N={len(lab_idx)}) ===", flush=True)
        set_seed(args.seed)
        model = build_benchmark_model(mname, NUM_CLASSES, args.full_stem, args.dropout).to(device)
        params_total = sum(p.numel() for p in model.parameters())
        steps = math.ceil(len(lab_idx) / args.batch_size)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps))
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
        sampler = BalancedSampler(ds.labels[lab_idx], args.seed, power=args.sample_pow)
        ckpt_best = os.path.join(args.out_dir, f"{mname}_best.pt")

        t0 = time.time()
        train_epochs(model, ds, lab_idx, sampler, criterion, opt, sched, scaler, device, args.epochs, args.batch_size, args.gate_reg, ckpt_best, desc=mname)
        model.load_state_dict(torch.load(ckpt_best, map_location=device, weights_only=True))

        val_probs = predict_probs(model, ds, ds.val, device)
        test_probs = predict_probs(model, ds, ds.test, device)
        pre_val = compute_metrics(ds.labels[ds.val], val_probs)
        pre_test = compute_metrics(ds.labels[ds.test], test_probs)
        scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
        pre_test_tuned = compute_metrics(ds.labels[ds.test], test_probs, scales=scales)
        lat_pre = benchmark_latency_ms(model, device)

        if mname == "spwnet_full":
            p_info = model.prune_by_sensitivity(args.prune_ratio)
            print(f"  [Pruning] kept={p_info['kept']}/{model.in_dim}, pruned={p_info['pruned']}", flush=True)
            ft_opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.3, weight_decay=args.wd)
            ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=max(1, args.prune_epochs * steps))
            ft_ckpt = os.path.join(args.out_dir, f"{mname}_pruned_best.pt")
            train_epochs(model, ds, lab_idx, sampler, criterion, ft_opt, ft_sched, scaler, device, args.prune_epochs, args.batch_size, args.gate_reg, ft_ckpt, desc=f"{mname} (prune)")
            model.load_state_dict(torch.load(ft_ckpt, map_location=device, weights_only=True))

            val_probs_p = predict_probs(model, ds, ds.val, device)
            test_probs_p = predict_probs(model, ds, ds.test, device)
            post_val = compute_metrics(ds.labels[ds.val], val_probs_p)
            post_test = compute_metrics(ds.labels[ds.test], test_probs_p)
            scales_p, _ = optimize_class_scales(val_probs_p, ds.labels[ds.val])
            post_test_tuned = compute_metrics(ds.labels[ds.test], test_probs_p, scales=scales_p)
            lat_post = benchmark_latency_ms(model, device)

            eff_rows.append(dict(
                model="spwnet_full",
                params=params_total,
                active_factors=f"{p_info['kept']}/{model.in_dim}",
                pre_macro_f1=round(pre_test["macro_f1"], 4),
                post_argmax_f1=round(post_test["macro_f1"], 4),
                post_tuned_f1=round(post_test_tuned["macro_f1"], 4),
                ms_per_wafer_pre=round(lat_pre, 5),
                ms_per_wafer_post=round(lat_post, 5),
            ))
            interp_payload["top5"] = model.top_class_factors(CLASSES, top_k=5)
            interp_payload["pruned_names"] = p_info["pruned_names"]
            sens_np = (model.class_sens_ema.detach().cpu() * model.prune_mask.detach().cpu().unsqueeze(0)).numpy()
            save_sensitivity_heatmap(sens_np, model.stem.factor_names, os.path.join(args.out_dir, "class_factor_sensitivity.png"))
            final_val, final_test, final_tuned, lat_final = post_val, post_test, post_test_tuned, lat_post
        else:
            if mname == "spwnet_gate":
                interp_payload.setdefault("top5", model.top_class_factors(CLASSES, top_k=5))
                sens_np = model.class_sens_ema.detach().cpu().numpy()
                save_sensitivity_heatmap(sens_np, model.stem.factor_names, os.path.join(args.out_dir, "class_factor_sensitivity.png"))
            eff_rows.append(dict(
                model=mname,
                params=params_total,
                active_factors=f"{model.active_factor_count()}/{model.in_dim}" if isinstance(model, SPWNet) else "-",
                pre_macro_f1=round(pre_test["macro_f1"], 4),
                post_argmax_f1=round(pre_test["macro_f1"], 4),
                post_tuned_f1=round(pre_test_tuned["macro_f1"], 4),
                ms_per_wafer_pre=round(lat_pre, 5),
                ms_per_wafer_post=round(lat_pre, 5),
            ))
            final_val, final_test, final_tuned, lat_final = pre_val, pre_test, pre_test_tuned, lat_pre

        row = dict(
            model=mname,
            params=params_total,
            train_sec=round(time.time() - t0, 1),
            ms_per_wafer=round(lat_final, 5),
            val_macro_f1=round(final_val["macro_f1"], 4),
            test_argmax_macro_f1=round(final_test["macro_f1"], 4),
            test_argmax_weighted_f1=round(final_test["weighted_f1"], 4),
            test_tuned_macro_f1=round(final_tuned["macro_f1"], 4),
            test_tuned_weighted_f1=round(final_tuned["weighted_f1"], 4),
        )
        for c in CLASSES:
            row[f"F1_{c}"] = final_test["per_class_f1"][c]
            row[f"TunedF1_{c}"] = final_tuned["per_class_f1"][c]
        summary_rows.append(row)

        with open(os.path.join(args.out_dir, f"{mname}_metrics.json"), "w", encoding="utf-8") as jf:
            json.dump(dict(val=final_val, test_argmax=final_test, test_tuned=final_tuned, scales=scales.tolist()), jf, indent=2)

    # Export CSV & Markdown reports
    sum_csv = os.path.join(args.out_dir, "benchmark_summary.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    eff_csv = os.path.join(args.out_dir, "efficiency_summary.csv")
    with open(eff_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys()))
        w.writeheader()
        w.writerows(eff_rows)

    md_lines = [
        "# SP-WNet Benchmark Summary",
        "",
        "| Model | Params | Val Macro-F1 | Test Argmax Macro-F1 | Test Tuned Macro-F1 | Test Weighted-F1 (Argmax) | Scratch F1 (Argmax/Tuned) | ms/wafer |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| `{r['model']}` | {r['params']:,} | {r['val_macro_f1']:.4f} | {r['test_argmax_macro_f1']:.4f} | "
            f"{r['test_tuned_macro_f1']:.4f} | {r['test_argmax_weighted_f1']:.4f} | "
            f"{r['F1_Scratch']:.4f} / {r['TunedF1_Scratch']:.4f} | {r['ms_per_wafer']:.5f} |"
        )
    with open(os.path.join(args.out_dir, "benchmark_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    if interp_payload:
        it_lines = ["# SP-WNet Top-5 Sensitivity Geometric Factors per Class", ""]
        if "pruned_names" in interp_payload:
            it_lines.append(f"- Pruned low-sensitivity factors ({len(interp_payload['pruned_names'])}): `{', '.join(interp_payload['pruned_names'])}`")
            it_lines.append("")
        for cname, items in interp_payload.get("top5", {}).items():
            joined = ", ".join(f"`{fn}` ({val:.4f})" for fn, val in items)
            it_lines.append(f"- **{cname}**: {joined}")
        with open(os.path.join(args.out_dir, "interpretability_top5.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(it_lines) + "\n")

    print("\nSaved benchmark outputs to", args.out_dir)


def main():
    p = argparse.ArgumentParser(description="SP-WNet vs CNN/ViT Benchmark")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out_dir", default="results/sp_wnet_bench")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--prune_epochs", type=int, default=15)
    p.add_argument("--prune_ratio", type=float, default=0.3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--sample_pow", type=float, default=0.35)
    p.add_argument("--gate_reg", type=float, default=1e-3)
    p.add_argument("--full_stem", default="2d", choices=["1d", "2d"])
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--models", nargs="+",
        default=["cnn", "vit", "spwnet_1d", "spwnet_2d", "spwnet_gate", "spwnet_full"],
        choices=["cnn", "vit", "spwnet_1d", "spwnet_2d", "spwnet_gate", "spwnet_full"],
    )
    args = p.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
