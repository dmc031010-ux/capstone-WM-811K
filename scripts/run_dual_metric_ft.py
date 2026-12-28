"""Pre-registered 5% fixed-split ablation for DualMetric-WNet (Track B).

Conditions (exact 130,961 params, identical strong recipe, no SSL, fixed 5% stratified split):
  --mode b0 : standard wmr131k_rzp on 96x96 nearest-resized wafers
  --mode b1 : DualMetricWMRNet (same 130,961 params) on 96x96 nearest-resized wafers (architecture control)
  --mode b2 : DualMetricWMRNet (same 130,961 params) on native (h, w) die grid -> canonical 48x48 disk warp
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer import dual_metric as DM
from wafer import grid_shift as G
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


@torch.no_grad()
def predict_probs_dm(model, ds, sizes_t, indices, device, mode: str, batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(indices), batch_size):
        idx = indices[i:i + batch_size]
        x = ds.fetch(idx, device)
        hw = sizes_t[idx, :2].to(device)
        if mode == "b2":
            x_in = wm.to_input(G.native_cells(x, hw.clamp(max=96)).unsqueeze(1))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_in, hw=hw, warp_aug=False)
        elif mode == "b1":
            x_in = wm.to_input(x)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_in, hw=None, warp_aug=False)
        else:
            x_in = wm.to_input(x)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x_in)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def run_one(
    mode: str, seed: int, frac: float, epochs: int, ds: WM811K, sizes: np.ndarray, sizes_t: torch.Tensor,
    out_root: str, ckpt_root: str, device: torch.device, overwrite: bool = False, warp_mode: str = "bilinear",
):
    out_dir = os.path.join(out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    suffix = "" if (mode == "b0" or warp_mode == "bilinear") else f"_{warp_mode}"
    tag = f"dm_{mode}{suffix}"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)

    if mode == "b0":
        model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
    elif mode == "b1":
        model = DM.DualMetricWMRNet(NUM_CLASSES, in_ch=1, out_dim=36, native_mode=False, warp_mode=warp_mode).to(device)
    elif mode == "b2":
        model = DM.DualMetricWMRNet(NUM_CLASSES, in_ch=1, out_dim=36, native_mode=True, warp_mode=warp_mode).to(device)
    else:
        raise ValueError(mode)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{tag}] seed={seed} frac={frac} n_lab={len(lab)} params={n_params} ===", flush=True)

    # Exact same strong recipe as tourney_ft_wmr131k_rzp / run_grid_shift_ft.py
    batch_size = 256
    lr = 1.5e-3
    wd = 3e-4
    warmup_epochs = 5
    sample_pow = 0.35

    sampler = T.BalancedSampler(ds.labels[lab], seed, power=sample_pow)
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = math.ceil(len(lab) / batch_size)
    sched = T._make_scheduler(opt, total_steps=epochs * steps, warmup_steps=warmup_epochs * steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = lab[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = ds.fetch(idx, device)
                hw = sizes_t[idx, :2].to(device)
                if mode == "b2":
                    cells = G.native_cells(x, hw.clamp(max=96)).unsqueeze(1)
                    cells, hw_aug = DM.d4_augment_native(cells, hw.clamp(max=96))
                    x_in = wm.to_input(cells)
                elif mode == "b1":
                    # Same D4 before stem + continuous warp_aug in bridge (exact match to b2!)
                    cells, _ = DM.d4_augment_native(x, torch.full_like(hw, 96))
                    x_in = wm.to_input(cells)
                    hw_aug = None
                else:
                    x_in = wm.to_input(A.hflip(A.rotate(x)))
                    hw_aug = None

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if mode == "b2":
                    logits = model(x_in, hw=hw_aug, warp_aug=True)
                elif mode == "b1":
                    logits = model(x_in, hw=None, warp_aug=True)
                else:
                    logits = model(x_in)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            tot += float(loss.item())

        val_probs = predict_probs_dm(model, ds, sizes_t, ds.val, device, mode)
        val_m = T.compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if ep % 15 == 0 or ep == epochs:
            cm = val_m["confusion"]
            print(
                f"  ep={ep:02d}/{epochs} loss={tot/steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                f"best={best_val_f1:.4f} S_F1={val_m['per_class_f1']['Scratch']:.4f} "
                f"S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    train_sec = time.time() - t0
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_probs = predict_probs_dm(model, ds, sizes_t, ds.val, device, mode)
    test_probs = predict_probs_dm(model, ds, sizes_t, ds.test, device, mode)
    dies_val, dies_test = sizes[ds.val, 2], sizes[ds.test, 2]

    val_res = T._stratify(ds.labels[ds.val], val_probs, dies_val)
    test_res = T._stratify(ds.labels[ds.test], test_probs, dies_test)

    payload = {
        "tag": tag,
        "mode": mode,
        "warp_mode": warp_mode,
        "seed": seed,
        "frac": frac,
        "n_lab": len(lab),
        "params": n_params,
        "epochs": epochs,
        "best_epoch": best_ep,
        "train_sec": round(train_sec, 1),
        "val": val_res,
        "test": test_res,
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    va = val_res["all"]; ta = test_res["all"]
    print(
        f"[DONE {tag} s{seed}] {train_sec:.1f}s | Val Macro={va['macro_f1']:.4f} S_F1={va['per_class_f1']['Scratch']:.4f} "
        f"(Sm={val_res['small_lt1200']['scratch_f1']:.4f} Lg={val_res['large_ge1200']['scratch_f1']:.4f}) "
        f"S->n={va['confusion'][6][8]} n->S={va['confusion'][8][6]} | "
        f"Test Macro={ta['macro_f1']:.4f} S_F1={ta['per_class_f1']['Scratch']:.4f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["b0", "b1", "b2"], choices=["b0", "b1", "b2"])
    p.add_argument("--seeds", nargs="+", type=int, default=[3])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\dual_metric_ft")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\dual_metric_ft")
    p.add_argument("--device", default="cuda")
    p.add_argument("--warp_mode", default="bilinear", choices=["bilinear", "nearest"])
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    device = torch.device(a.device)
    sizes = np.load(T.DEFAULT_DIES)
    sizes_t = torch.from_numpy(sizes)
    ds = WM811K(a.cache, size=96, split_seed=0)
    for seed in a.seeds:
        for mode in a.modes:
            run_one(mode, seed, a.frac, a.epochs, ds, sizes, sizes_t, a.out, a.ckpt_dir, device, overwrite=a.overwrite, warp_mode=a.warp_mode)


if __name__ == "__main__":
    main()
