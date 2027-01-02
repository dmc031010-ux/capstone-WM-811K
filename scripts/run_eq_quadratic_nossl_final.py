"""Standalone No-SSL 4-Way Fair Benchmark for EQ-Quadratic (F P_0 F^T).

Strict controls (every-epoch Val, Best-Val & Last ep=60, Test locked until Val gate passes):
  - nossl_b0   : wmr131k_rzp (130,961 params, baseline)
  - nossl_id   : WMREQNet(id_compact, K=I, 36->36, 132,466 params, +1,505)
  - nossl_ctrl : WMRCtrlGeomNet(handcrafted ctrl_geom MLP, 132,402 params, +1,441)
  - nossl_p0   : WMREQNet(p0_compact, K=P_0, 36->36, 132,466 params, +1,505, proposed)

Exact spwnet_v2_tournament_60ep recipe:
  frac=0.05, seeds=0,1,2, 60ep, B=256, AdamW(lr=1.5e-3, wd=3e-4), warmup=5, warmcos,
  BalancedSampler(power=0.35), A.hflip(A.rotate(x)), AMP fp16.

Usage:
  --check      : CPU smoke test (shapes, finite loss, non-zero grads, empty-wafer zero)
  (default)    : Train & evaluate Val ONLY (Test strictly untouched!)
  --eval_test  : Unlock Test + Small(<1200)/Large(>=1200) stratification on saved best/last ckpts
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
from wafer.eq_quadratic import WMRCtrlGeomNet, WMREQNet

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
NEARFULL_IDX = CLASSES.index("Near-full")
MODES = ("nossl_b0", "nossl_id", "nossl_ctrl", "nossl_p0")


def build_nossl_model(mode: str, device: torch.device) -> nn.Module:
    if mode == "nossl_b0":
        m = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
    elif mode == "nossl_id":
        m = WMREQNet(num_classes=NUM_CLASSES, in_ch=1, out_dim=36, eq_mode="id_compact")
    elif mode == "nossl_p0":
        m = WMREQNet(num_classes=NUM_CLASSES, in_ch=1, out_dim=36, eq_mode="p0_compact")
    elif mode == "nossl_ctrl":
        m = WMRCtrlGeomNet(num_classes=NUM_CLASSES, in_ch=1, out_dim=36)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return m.to(device)


@torch.no_grad()
def predict_logits(model: nn.Module, ds: WM811K, indices: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    use_amp = device.type == "cuda"
    outs = []
    for i in range(0, len(indices), batch_size):
        x = wm.to_input(ds.fetch(indices[i : i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(x)
        outs.append(lg.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def compute_split_metrics(y_true: np.ndarray, logits: np.ndarray, exclude_empty_classes: bool = False) -> dict:
    y_pred = logits.argmax(axis=1)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    f1s = {}
    present = []
    for c in range(NUM_CLASSES):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        support = int(cm[c, :].sum())
        f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        f1s[CLASSES[c]] = f1
        if support > 0:
            present.append(c)
    if exclude_empty_classes:
        macro_all = float(np.mean([f1s[CLASSES[c]] for c in present])) if present else 0.0
    else:
        macro_all = float(np.mean([f1s[CLASSES[c]] for c in range(NUM_CLASSES)]))
    f1_8 = [f1s[CLASSES[c]] for c in range(NUM_CLASSES) if c != NEARFULL_IDX and (not exclude_empty_classes or c in present)]
    return {
        "macro_f1": macro_all,
        "macro_f1_8cls": float(np.mean(f1_8)) if f1_8 else 0.0,
        "scratch_f1": f1s["Scratch"],
        "s_to_none": int(cm[SCRATCH_IDX, NONE_IDX]),
        "none_to_s": int(cm[NONE_IDX, SCRATCH_IDX]),
        "any_fp": int(cm[NONE_IDX, :].sum() - cm[NONE_IDX, NONE_IDX]),
        "any_fn": int(cm[:, NONE_IDX].sum() - cm[NONE_IDX, NONE_IDX]),
        "per_class_f1": f1s,
    }


def find_real_empty_wafers(ds: WM811K, limit: int = 1000) -> np.ndarray:
    unlab = ds.unlabeled
    found = []
    for i in range(0, min(len(unlab), 20000), 1000):
        idx = unlab[i : i + 1000]
        x = ds.fetch(idx, torch.device("cpu"))
        is_empty = (x > 1.5).sum(dim=(1, 2, 3)) == 0
        if is_empty.any():
            found.append(idx[is_empty.numpy()])
            if sum(len(a) for a in found) >= limit:
                break
    return np.concatenate(found, axis=0)[:limit] if found else np.array([], dtype=np.int64)


@torch.no_grad()
def eval_empty_b0(model: nn.Module, ds: WM811K, empty_idx: np.ndarray, device: torch.device) -> float:
    lg = predict_logits(model, ds, empty_idx, device, batch_size=512)
    return float((lg.argmax(axis=1) != NONE_IDX).mean())


def get_gamma(model: nn.Module) -> float:
    if hasattr(model, "eq_branch"):
        return float(model.eq_branch.gamma.item())
    if hasattr(model, "ctrl_branch"):
        return float(model.ctrl_branch.gamma.item())
    return 0.0


def cpu_smoke_check(cache: str):
    print("=== CPU SMOKE CHECK (No-SSL 4-Way) ===", flush=True)
    dev = torch.device("cpu")
    ds = WM811K(cache, size=96, split_seed=0)
    x = wm.to_input(ds.fetch(ds.train[:8], dev))
    x_empty = torch.full((2, 1, 96, 96), 0.5)
    y = torch.arange(8) % NUM_CLASSES
    for mode in MODES:
        T.set_seed(0)
        m = build_nossl_model(mode, dev)
        n_p = sum(p.numel() for p in m.parameters())
        m.eval()
        with torch.no_grad():
            if hasattr(m, "eq_branch"):
                m.eq_branch.gamma.fill_(2.0)
                assert m.eq_branch(torch.randn(2, 24, 48, 48), x_empty).abs().max().item() == 0.0
                m.eq_branch.gamma.fill_(0.1)
            elif hasattr(m, "ctrl_branch"):
                m.ctrl_branch.gamma.fill_(2.0)
                assert m.ctrl_branch(x_empty).abs().max().item() == 0.0
                m.ctrl_branch.gamma.fill_(0.1)
        m.train()
        out = m(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()
        zero_g = [n for n, p in m.named_parameters() if p.grad is None or not (p.grad.abs().sum() > 0)]
        assert out.shape == (8, NUM_CLASSES) and torch.isfinite(loss) and not zero_g, (mode, loss, zero_g)
        print(f"  [PASS] {mode:10s} params={n_p:,} loss={loss.item():.4f} zero_grad=0 empty_zero=OK", flush=True)
    print("=== ALL 4 NO-SSL MODES VERIFIED ON CPU ===", flush=True)


def run_one(mode: str, seed: int, frac: float, epochs: int, ds: WM811K, empty_idx: np.ndarray,
            out_root: str, ckpt_root: str, device: torch.device, overwrite: bool = False):
    out_dir = os.path.join(out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    m_path = os.path.join(out_dir, f"{mode}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{mode}_best.pt")
    last_path = os.path.join(ckpt_dir, f"{mode}_last.pt")
    if os.path.exists(m_path) and not overwrite:
        print(f"[skip] {m_path} exists", flush=True)
        return json.load(open(m_path, encoding="utf-8"))

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model = build_nossl_model(mode, device)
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

    y_val = ds.labels[ds.val]
    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0
    best_val_m = None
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

        val_lg = predict_logits(model, ds, ds.val, device)
        val_m = compute_split_metrics(y_val, val_lg)
        g_val = get_gamma(model)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            best_val_m = val_m
            best_gamma = g_val
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, 60):
            print(
                f"  ep={ep:2d} loss={tot_loss/steps:.4f} val={val_m['macro_f1']:.4f} "
                f"(8cls={val_m['macro_f1_8cls']:.4f} best={best_val_f1:.4f}@{best_ep}) "
                f"S={val_m['scratch_f1']:.4f} S->n={val_m['s_to_none']:2d} n->S={val_m['none_to_s']:2d} "
                f"gamma={g_val:+.3f}",
                flush=True,
            )

    elapsed = time.time() - t0
    torch.save(model.state_dict(), last_path)
    last_val_m = compute_split_metrics(y_val, predict_logits(model, ds, ds.val, device))
    last_b0 = eval_empty_b0(model, ds, empty_idx, device)
    last_gamma = get_gamma(model)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_b0 = eval_empty_b0(model, ds, empty_idx, device)
    best_val_m["empty_b0_fp_rate"] = best_b0
    last_val_m["empty_b0_fp_rate"] = last_b0

    rec = {
        "mode": mode,
        "seed": seed,
        "frac": frac,
        "epochs": epochs,
        "params": n_params,
        "elapsed_sec": round(elapsed, 1),
        "best_ep": best_ep,
        "best_gamma": best_gamma,
        "last_gamma": last_gamma,
        "n_empty_eval": int(len(empty_idx)),
        "best_val": best_val_m,
        "last_val": last_val_m,
    }
    with open(m_path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2)
    print(
        f"[DONE {mode} s{seed}] Best@{best_ep}: Val={best_val_m['macro_f1']:.4f} (8cls={best_val_m['macro_f1_8cls']:.4f} "
        f"S={best_val_m['scratch_f1']:.4f} S->n={best_val_m['s_to_none']} n->S={best_val_m['none_to_s']} b0={best_b0*100:.2f}%) | "
        f"Last@60: Val={last_val_m['macro_f1']:.4f} (8cls={last_val_m['macro_f1_8cls']:.4f}) ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


def summarize_val(out_root: str, frac: float, seeds: list[int], modes: tuple[str, ...]):
    print("\n================ NO-SSL 4-WAY SUMMARY (Val ONLY, Test locked) ================", flush=True)
    rows = {}
    for mode in modes:
        recs = []
        for s in seeds:
            p = os.path.join(out_root, f"p{frac:g}", f"seed{s}", f"{mode}_metrics.json")
            if os.path.exists(p):
                recs.append(json.load(open(p, encoding="utf-8")))
        if recs:
            rows[mode] = recs

    for split_key, label in (("best_val", "BEST-VAL EPOCH"), ("last_val", "LAST EPOCH (ep=60, ZERO VAL BIAS)")):
        print(f"\n--- {label} ---", flush=True)
        print(f"{'Mode':10s} | {'Params':7s} | {'ValMacro (s0/s1/s2)':28s} | {'8-cls':6s} | {'S_F1':6s} | {'S->n':5s} {'n->S':5s} | {'AnyFP':6s} | {'b0%':5s}")
        b0_v = [r[split_key]["macro_f1"] for r in rows.get("nossl_b0", [])]
        for mode, recs in rows.items():
            vm = [r[split_key]["macro_f1"] for r in recs]
            v8 = [r[split_key]["macro_f1_8cls"] for r in recs]
            sf = [r[split_key]["scratch_f1"] for r in recs]
            sn = [r[split_key]["s_to_none"] for r in recs]
            ns = [r[split_key]["none_to_s"] for r in recs]
            af = [r[split_key]["any_fp"] for r in recs]
            b0 = [r[split_key]["empty_b0_fp_rate"] * 100.0 for r in recs]
            s_str = "/".join(f"{v:.4f}" for v in vm)
            d_str = ""
            if mode != "nossl_b0" and len(b0_v) == len(vm):
                d = np.mean([a - b for a, b in zip(vm, b0_v)]) * 100.0
                w = sum(a > b for a, b in zip(vm, b0_v))
                d_str = f" ({d:+.2f}pp {w}/{len(vm)})"
            print(
                f"{mode:10s} | {recs[0]['params']:7d} | {np.mean(vm):.4f} [{s_str}]{d_str:14s} | "
                f"{np.mean(v8):.4f} | {np.mean(sf):.4f} | {np.mean(sn):5.1f} {np.mean(ns):5.1f} | "
                f"{np.mean(af):6.1f} | {np.mean(b0):5.2f}",
                flush=True,
            )


def eval_test_stratified(out_root: str, ckpt_root: str, frac: float, seeds: list[int], modes: tuple[str, ...],
                         cache: str, dies_path: str, device: torch.device):
    ds = WM811K(cache, size=96, split_seed=0)
    dies = np.load(dies_path)[:, 2]
    dies_test = dies[ds.test]
    y_test = ds.labels[ds.test]
    sm_mask = dies_test < 1200
    lg_mask = dies_test >= 1200

    print("\n================ UNLOCKED TEST + SMALL/LARGE STRATIFICATION ================", flush=True)
    summary = {}
    for mode in modes:
        recs = []
        for s in seeds:
            m_path = os.path.join(out_root, f"p{frac:g}", f"seed{s}", f"{mode}_metrics.json")
            best_path = os.path.join(ckpt_root, f"p{frac:g}", f"seed{s}", f"{mode}_best.pt")
            last_path = os.path.join(ckpt_root, f"p{frac:g}", f"seed{s}", f"{mode}_last.pt")
            m = build_nossl_model(mode, device)
            rec = json.load(open(m_path, encoding="utf-8"))
            for tag_k, ckpt_p in (("best_test", best_path), ("last_test", last_path)):
                m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=True))
                lg = predict_logits(m, ds, ds.test, device)
                rec[tag_k] = {
                    "all": compute_split_metrics(y_test, lg, exclude_empty_classes=False),
                    "small_lt1200": compute_split_metrics(y_test[sm_mask], lg[sm_mask], exclude_empty_classes=True),
                    "large_ge1200": compute_split_metrics(y_test[lg_mask], lg[lg_mask], exclude_empty_classes=True),
                }
            with open(m_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2)
            recs.append(rec)
        summary[mode] = recs

    for tag_k, label in (("best_test", "BEST-VAL CKPT ON TEST"), ("last_test", "LAST (ep=60) CKPT ON TEST")):
        print(f"\n--- {label} ---", flush=True)
        print(f"{'Mode':10s} | {'TestMacro (s0/s1/s2)':28s} | {'8-cls':6s} | {'S_F1':6s} | {'S->n':5s} {'n->S':5s} | {'Sm<1200':7s} | {'Lg>=1200(8c)':12s}")
        b0_v = [r[tag_k]["all"]["macro_f1"] for r in summary["nossl_b0"]]
        for mode in modes:
            recs = summary[mode]
            tm = [r[tag_k]["all"]["macro_f1"] for r in recs]
            t8 = [r[tag_k]["all"]["macro_f1_8cls"] for r in recs]
            sf = [r[tag_k]["all"]["scratch_f1"] for r in recs]
            sn = [r[tag_k]["all"]["s_to_none"] for r in recs]
            ns = [r[tag_k]["all"]["none_to_s"] for r in recs]
            sm = [r[tag_k]["small_lt1200"]["macro_f1"] for r in recs]
            lg = [r[tag_k]["large_ge1200"]["macro_f1_8cls"] for r in recs]
            s_str = "/".join(f"{v:.4f}" for v in tm)
            d_str = ""
            if mode != "nossl_b0":
                d = np.mean([a - b for a, b in zip(tm, b0_v)]) * 100.0
                w = sum(a > b for a, b in zip(tm, b0_v))
                d_str = f" ({d:+.2f}pp {w}/{len(tm)})"
            print(
                f"{mode:10s} | {np.mean(tm):.4f} [{s_str}]{d_str:14s} | "
                f"{np.mean(t8):.4f} | {np.mean(sf):.4f} | {np.mean(sn):5.1f} {np.mean(ns):5.1f} | "
                f"{np.mean(sm):7.4f} | {np.mean(lg):12.4f}",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--modes", nargs="+", default=list(MODES))
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\eq_quadratic_nossl_final")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\eq_quadratic_nossl_final")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--eval_test", action="store_true")
    args = p.parse_args()

    if args.check:
        cpu_smoke_check(args.cache)
        return
    if args.summarize:
        summarize_val(args.out, args.frac, args.seeds, tuple(args.modes))
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval_test:
        eval_test_stratified(args.out, args.ckpt_dir, args.frac, args.seeds, tuple(args.modes), args.cache, args.dies, device)
        return

    ds = WM811K(args.cache, size=96, split_seed=0)
    empty_idx = find_real_empty_wafers(ds, limit=1000)
    print(f"[nossl-final] device={device} real_empty_wafers={len(empty_idx)}", flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            run_one(mode, seed, args.frac, args.epochs, ds, empty_idx, args.out, args.ckpt_dir, device, overwrite=args.overwrite)
    summarize_val(args.out, args.frac, args.seeds, tuple(args.modes))


if __name__ == "__main__":
    main()
