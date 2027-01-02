"""Stage 1 Pre-Registered GPU Ablation for EQ-Quadratic (Val-ONLY; Test strictly locked).

Exact strong recipe (identical to run_strong_recipe_audit.py / wmr131k_rzp):
  frac=0.05, seeds=0,1,2, 60ep, batch_size=256, AdamW(lr=1.5e-3, wd=3e-4),
  5ep warmup + cosine decay, BalancedSampler(power=0.35), A.hflip(A.rotate(x)), AMP fp16.

4 single-variable modes (id_only / p0_only / p0_dp1 have IDENTICAL parameter count 133,762):
  - b0_base : wmr131k_rzp (130,961 params, baseline)
  - id_only : WMREQNet(eq_mode="id_only")  -> K = I (classical Bilinear Pooling)
  - p0_only : WMREQNet(eq_mode="p0_only")  -> K = P_0 (exact 8-CC quadratic form)
  - p0_dp1  : WMREQNet(eq_mode="p0_dp1")   -> K = (P_0, P_1 - P_0) (proposed full method)

Pre-registered Stage 1 Pass Gate (Val ONLY):
  p0_dp1 beats b0_base by mean >= +0.50%p Val Macro F1 AND 3/3 seeds,
  AND beats id_only (K=I) on mean Val Macro F1,
  AND does not worsen empty-wafer false positive rate b0.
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

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.eq_quadratic import WMREQNet

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
MODES = ("b0_base", "id_only", "p0_only", "p0_dp1")


def build_stage1_model(mode: str) -> nn.Module:
    if mode == "b0_base":
        return wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
    return WMREQNet(num_classes=NUM_CLASSES, in_ch=1, out_dim=36, eq_mode=mode)


@torch.no_grad()
def eval_val_and_empty(model: nn.Module, ds: WM811K, device: torch.device, batch_size: int = 512) -> dict:
    model.eval()
    use_amp = device.type == "cuda"
    preds = []
    for i in range(0, len(ds.val), batch_size):
        x = wm.to_input(ds.fetch(ds.val[i : i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x)
        preds.append(lg.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)
    y_true = ds.labels[ds.val]

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    f1s = []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        f1s.append(float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))
    sc_f1 = f1s[SCRATCH_IDX]
    s_to_none = int(cm[SCRATCH_IDX, NONE_IDX])
    none_to_s = int(cm[NONE_IDX, SCRATCH_IDX])
    any_fp = int(cm[NONE_IDX, :].sum() - cm[NONE_IDX, NONE_IDX])
    any_fn = int(cm[:, NONE_IDX].sum() - cm[NONE_IDX, NONE_IDX])

    # Empty-wafer b0 check (200 real val wafer shapes with all failing dies erased to pass=1)
    x_e = ds.fetch(ds.val[:200], device)
    x_e = torch.where(x_e > 0.5, torch.ones_like(x_e), torch.zeros_like(x_e))  # {0, 1} only
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        lg_e = model(wm.to_input(x_e))
    b0_fp_rate = float((lg_e.argmax(dim=1) != NONE_IDX).float().mean().item())

    return {
        "val_macro_f1": macro_f1,
        "val_scratch_f1": sc_f1,
        "val_s_to_none": s_to_none,
        "val_none_to_s": none_to_s,
        "val_any_fp": any_fp,
        "val_any_fn": any_fn,
        "empty_b0_fp_rate": b0_fp_rate,
        "per_class_f1": {CLASSES[c]: f1s[c] for c in range(NUM_CLASSES)},
    }


def run_one(mode: str, seed: int, frac: float, epochs: int, ds: WM811K, out_root: str, ckpt_root: str, device: torch.device, overwrite: bool = False):
    out_dir = os.path.join(out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    m_path = os.path.join(out_dir, f"{mode}_metrics.json")
    c_path = os.path.join(ckpt_dir, f"{mode}_best.pt")
    if os.path.exists(m_path) and not overwrite:
        print(f"[skip] {m_path} exists", flush=True)
        return json.load(open(m_path, encoding="utf-8"))

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model = build_stage1_model(mode).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{mode}] seed={seed} frac={frac} n_lab={len(lab)} params={n_params:,} ===", flush=True)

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
    best_val = -1.0
    best_ep = 0
    best_metrics = None
    best_gamma = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps):
            idx = lab[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wm.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            tot_loss += float(loss.item())

        if ep in (1, 15, 30, 45, 50, 55, 58, 59, 60) or ep >= epochs - 5:
            m = eval_val_and_empty(model, ds, device)
            gamma_val = float(model.eq_branch.gamma.item()) if hasattr(model, "eq_branch") else 0.0
            if m["val_macro_f1"] > best_val:
                best_val = m["val_macro_f1"]
                best_ep = ep
                best_metrics = m
                best_gamma = gamma_val
                torch.save(model.state_dict(), c_path)
            if ep in (15, 30, 45, 60):
                print(
                    f"  ep={ep:2d} loss={tot_loss/steps:.4f} val_macro={m['val_macro_f1']:.4f} "
                    f"S_f1={m['val_scratch_f1']:.4f} S->n={m['val_s_to_none']:2d} n->S={m['val_none_to_s']:2d} "
                    f"b0={m['empty_b0_fp_rate']*100:.1f}% gamma={gamma_val:+.3f}",
                    flush=True,
                )

    elapsed = time.time() - t0
    final_metrics = eval_val_and_empty(model, ds, device)
    rec = {
        "mode": mode,
        "seed": seed,
        "frac": frac,
        "epochs": epochs,
        "params": n_params,
        "elapsed_sec": elapsed,
        "best_ep": best_ep,
        "best_gamma": best_gamma,
        "best_val": best_metrics,
        "final_val": final_metrics,
    }
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(
        f"[DONE {mode} s{seed}] best_ep={best_ep} ValMacro={best_metrics['val_macro_f1']:.4f} "
        f"S_F1={best_metrics['val_scratch_f1']:.4f} S->n={best_metrics['val_s_to_none']} "
        f"n->S={best_metrics['val_none_to_s']} AnyFP={best_metrics['val_any_fp']} "
        f"b0={best_metrics['empty_b0_fp_rate']*100:.1f}% gamma={best_gamma:+.3f} ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


def summarize(out_root: str, frac: float, seeds: list[int], modes: tuple[str, ...]):
    print("\n================ STAGE 1 SUMMARY (Val ONLY, Test locked) ================", flush=True)
    rows = {}
    for mode in modes:
        recs = []
        for s in seeds:
            p = os.path.join(out_root, f"p{frac:g}", f"seed{s}", f"{mode}_metrics.json")
            if os.path.exists(p):
                recs.append(json.load(open(p, encoding="utf-8")))
        if not recs:
            continue
        rows[mode] = recs

    print(f"{'Mode':10s} | {'Params':7s} | {'ValMacro (s0/s1/s2)':28s} | {'S_F1':6s} | {'S->n':5s} {'n->S':5s} | {'AnyFP':6s} | {'b0%':5s} | {'gamma':6s}")
    b0_vals = [r["best_val"]["val_macro_f1"] for r in rows.get("b0_base", [])]
    for mode, recs in rows.items():
        vm = [r["best_val"]["val_macro_f1"] for r in recs]
        sf = [r["best_val"]["val_scratch_f1"] for r in recs]
        sn = [r["best_val"]["val_s_to_none"] for r in recs]
        ns = [r["best_val"]["val_none_to_s"] for r in recs]
        af = [r["best_val"]["val_any_fp"] for r in recs]
        b0 = [r["best_val"]["empty_b0_fp_rate"] * 100.0 for r in recs]
        gm = [r["best_gamma"] for r in recs]
        s_str = "/".join(f"{v:.4f}" for v in vm)
        delta_s = ""
        if mode != "b0_base" and len(b0_vals) == len(vm):
            d = np.mean([a - b for a, b in zip(vm, b0_vals)]) * 100.0
            wins = sum(a > b for a, b in zip(vm, b0_vals))
            delta_s = f" ({d:+.2f}pp {wins}/{len(vm)})"
        print(
            f"{mode:10s} | {recs[0]['params']:7d} | {np.mean(vm):.4f} [{s_str}]{delta_s:14s} | "
            f"{np.mean(sf):.4f} | {np.mean(sn):5.1f} {np.mean(ns):5.1f} | {np.mean(af):6.1f} | "
            f"{np.mean(b0):5.1f} | {np.mean(gm):+6.3f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--modes", nargs="+", default=list(MODES))
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\eq_quadratic_stage1")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\eq_quadratic_stage1")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()

    if args.summarize:
        summarize(args.out, args.frac, args.seeds, tuple(args.modes))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = WM811K(args.cache, size=96, split_seed=0)
    for seed in args.seeds:
        for mode in args.modes:
            run_one(mode, seed, args.frac, args.epochs, ds, args.out, args.ckpt_dir, device, overwrite=args.overwrite)
    summarize(args.out, args.frac, args.seeds, tuple(args.modes))


if __name__ == "__main__":
    main()
