"""Decoupled EQ-Quadratic (+2,981 params, zero conv1/s1 interference) Final Verdict Benchmark.

Tests DecoupledEQWrapper (id_compact vs p0_compact, exact param parity) across BOTH regimes where
coupled EQ-Quadratic failed due to 1-hop stem gradient hijacking (-0.35 to -0.40pp on K=I control):
  - Suite "r18": Standard ResNet-18 No-SSL (compares against saved r18_b0=0.8375 & r18_ctrl=0.8421)
  - Suite "r1" : Pretrained R1 wmr131k_rzp (diegrid_similar_die_wmr131k_rzp_e50.pt; compares against
                 saved r1_b0=0.8702 & r1_ctrl=0.8680)

Exact strong 60ep supervised recipe matching run_strong_recipe_audit.py / run_eq_quadratic_r1_stage2.py:
  frac=0.05, seeds=0,1,2, 60ep, B=256, AdamW(lr=1.5e-3, wd=3e-4), warmup=5, warmcos,
  BalancedSampler(power=0.35), A.hflip(A.rotate(x)), CE, AMP fp16.

Test is STRICTLY LOCKED during Val evaluation (--eval_test unlocks Test only after Val gate passes).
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
from wafer.eq_quadratic import DecoupledEQWrapper

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
NEARFULL_IDX = CLASSES.index("Near-full")


def resolve_r1_encoder(cache: str, seed: int) -> str:
    return os.path.join(
        cache, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{seed}",
        "diegrid_similar_die_wmr131k_rzp_e50.pt",
    )


def build_decoupled_model(suite: str, mode: str, cache: str, seed: int, device: torch.device) -> nn.Module:
    eq_mode = "id_compact" if mode.endswith("id_dec") else "p0_compact"
    if suite == "r18":
        bb = wm.build_model("resnet18", NUM_CLASSES, in_ch=1)
        model = DecoupledEQWrapper(bb, num_classes=NUM_CLASSES, in_ch=1, eq_mode=eq_mode)
    elif suite == "r1":
        bb = wm.build_model("wmr131k_rzp", NUM_CLASSES, in_ch=1)
        enc_path = resolve_r1_encoder(cache, seed)
        if not os.path.exists(enc_path):
            raise FileNotFoundError(enc_path)
        sd = torch.load(enc_path, map_location="cpu", weights_only=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        missing, unexpected = bb.load_state_dict(sd, strict=False)
        assert len(unexpected) == 0, f"[{suite}:{mode} s{seed}] unexpected={unexpected}"
        assert set(missing) == {"fc.weight", "fc.bias"}, f"[{suite}:{mode} s{seed}] missing={missing}"
        print(f"[init {mode} s{seed}] loaded {os.path.basename(enc_path)} | missing={missing} unexpected=0", flush=True)
        model = DecoupledEQWrapper(bb, num_classes=NUM_CLASSES, in_ch=1, eq_mode=eq_mode)
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return model.to(device)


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


def cpu_smoke_check(cache: str):
    print("=== CPU SMOKE CHECK (Decoupled EQ-Quadratic: r18 + r1) ===", flush=True)
    dev = torch.device("cpu")
    torch.manual_seed(0)
    x = torch.full((4, 1, 96, 96), 0.5)
    for k in range(20, 60):
        x[0, 0, k, k] = 1.0
    x[1, 0, 40:55, 40:55] = 1.0
    x[2, 0, 10:15, 70:75] = 1.0
    x[3, 0, 12, 12] = 1.0
    y = torch.tensor([6, 0, 2, 8], dtype=torch.long)
    x_empty = torch.full((2, 1, 96, 96), 0.5)

    for suite, modes in (("r18", ("r18_id_dec", "r18_p0_dec")), ("r1", ("r1_id_dec", "r1_p0_dec"))):
        p_counts = {}
        for mode in modes:
            T.set_seed(0)
            m = build_decoupled_model(suite, mode, cache, seed=0, device=dev)
            n_p = sum(p.numel() for p in m.parameters())
            n_eq = sum(p.numel() for p in m.eq_branch.parameters())
            p_counts[mode] = (n_p, n_eq)

            # 1. Exact identity at gamma=0 + exact zero on empty wafers for non-zero gamma
            m.eval()
            with torch.no_grad():
                diff_g0 = float((m(x) - m.backbone(x)).abs().max().item())
                assert diff_g0 == 0.0, f"{mode} gamma=0 diff={diff_g0}"
                m.eq_branch.gamma.fill_(2.5)
                emp_max = float(m.eq_branch(x_empty).abs().max().item())
                assert emp_max == 0.0, f"{mode} empty_max={emp_max}"
                m.eq_branch.gamma.fill_(0.1)

            # 2. Verify ZERO gradient interference between eq_branch loss and backbone params
            m.train()
            m.zero_grad(set_to_none=True)
            eq_loss = m.eq_branch(x).pow(2).mean()
            eq_loss.backward()
            bb_leak = [n for n, p in m.backbone.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
            assert not bb_leak, f"{mode} leaked grad into backbone: {bb_leak}"

            # 3. Full forward/backward finite loss & non-zero grads on all parameters
            m.zero_grad(set_to_none=True)
            out = m(x)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward()
            zero_g = [n for n, p in m.named_parameters() if p.grad is None or not (p.grad.abs().sum() > 0)]
            assert out.shape == (4, NUM_CLASSES) and torch.isfinite(loss) and not zero_g, (mode, loss, zero_g)
            print(
                f"  [PASS] {mode:11s} total={n_p:,} (+{n_eq:,}) loss={loss.item():.4f} "
                f"g0_diff=0 empty=0 bb_leak=0 zero_grad=0",
                flush=True,
            )
        assert p_counts[modes[0]] == p_counts[modes[1]], p_counts
    print("=== ALL DECOUPLED MODES VERIFIED ON CPU ===", flush=True)


def run_one(suite: str, mode: str, seed: int, frac: float, epochs: int, ds: WM811K, empty_idx: np.ndarray,
            cache: str, out_root: str, ckpt_root: str, device: torch.device, overwrite: bool = False):
    out_dir = os.path.join(out_root, suite, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, suite, f"p{frac:g}", f"seed{seed}")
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
    model = build_decoupled_model(suite, mode, cache, seed=seed, device=device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{suite}:{mode}] seed={seed} frac={frac} n_lab={len(lab)} params={n_params:,} ===", flush=True)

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
        g_val = float(model.eq_branch.gamma.item())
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
    last_gamma = float(model.eq_branch.gamma.item())

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_b0 = eval_empty_b0(model, ds, empty_idx, device)
    best_val_m["empty_b0_fp_rate"] = best_b0
    last_val_m["empty_b0_fp_rate"] = last_b0

    rec = {
        "suite": suite,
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
        f"Last@60: Val={last_val_m['macro_f1']:.4f} (8cls={last_val_m['macro_f1_8cls']:.4f} S={last_val_m['scratch_f1']:.4f}) ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


def summarize_suite(suite: str, out_root: str, frac: float, seeds: list[int]):
    if suite == "r18":
        ref_root = os.path.join(REPO_ROOT, "results", "eq_quadratic_resnet18", f"p{frac:g}")
        ref_modes = [("r18_b0", ref_root), ("r18_ctrl", ref_root), ("r18_p0", ref_root)]
        dec_modes = [("r18_id_dec", os.path.join(out_root, "r18", f"p{frac:g}")),
                     ("r18_p0_dec", os.path.join(out_root, "r18", f"p{frac:g}"))]
        base_key = "r18_b0"
    else:
        ref_root = os.path.join(REPO_ROOT, "results", "eq_quadratic_r1_stage2", f"p{frac:g}")
        ref_modes = [("r1_b0", ref_root), ("r1_ctrl", ref_root), ("r1_p0", ref_root)]
        dec_modes = [("r1_id_dec", os.path.join(out_root, "r1", f"p{frac:g}")),
                     ("r1_p0_dec", os.path.join(out_root, "r1", f"p{frac:g}"))]
        base_key = "r1_b0"

    rows = {}
    for m, root in ref_modes + dec_modes:
        recs = []
        for s in seeds:
            p = os.path.join(root, f"seed{s}", f"{m}_metrics.json")
            if os.path.exists(p):
                recs.append(json.load(open(p, encoding="utf-8")))
        if recs:
            rows[m] = recs

    print(f"\n================ DECOUPLED SUMMARY [{suite.upper()}] (Val ONLY, Test locked) ================", flush=True)
    for split_key, label in (("best_val", "BEST-VAL EPOCH"), ("last_val", "LAST EPOCH (ep=60, ZERO VAL BIAS)")):
        print(f"\n--- {label} ---", flush=True)
        print(f"{'Mode':11s} | {'Params':10s} | {'ValMacro (s0/s1/s2)':28s} | {'8-cls':6s} | {'S_F1':6s} | {'S->n':5s} {'n->S':5s} | {'AnyFP':6s} | {'b0%':5s} | {'|g|':5s}")
        b0_v = [r[split_key]["macro_f1"] for r in rows.get(base_key, [])]
        for m, recs in rows.items():
            vm = [r[split_key]["macro_f1"] for r in recs]
            v8 = [r[split_key]["macro_f1_8cls"] for r in recs]
            sf = [r[split_key]["scratch_f1"] for r in recs]
            sn = [r[split_key]["s_to_none"] for r in recs]
            ns = [r[split_key]["none_to_s"] for r in recs]
            af = [r[split_key]["any_fp"] for r in recs]
            b0 = [r[split_key].get("empty_b0_fp_rate", 0.0) * 100.0 for r in recs]
            gk = "best_gamma" if split_key == "best_val" else "last_gamma"
            gv = [abs(r.get(gk, 0.0)) for r in recs]
            s_str = "/".join(f"{v:.4f}" for v in vm)
            d_str = ""
            if m != base_key and len(b0_v) == len(vm):
                d = np.mean([a - b for a, b in zip(vm, b0_v)]) * 100.0
                w = sum(a > b for a, b in zip(vm, b0_v))
                d_str = f" ({d:+.2f}pp {w}/{len(vm)})"
            print(
                f"{m:11s} | {recs[0]['params']:10,d} | {np.mean(vm):.4f} [{s_str}]{d_str:14s} | "
                f"{np.mean(v8):.4f} | {np.mean(sf):.4f} | {np.mean(sn):5.1f} {np.mean(ns):5.1f} | "
                f"{np.mean(af):6.1f} | {np.mean(b0):5.2f} | {np.mean(gv):5.3f}",
                flush=True,
            )


def eval_test_suite(suite: str, out_root: str, ckpt_root: str, frac: float, seeds: list[int],
                    cache: str, dies_path: str, device: torch.device):
    ds = WM811K(cache, size=96, split_seed=0)
    dies = np.load(dies_path)[:, 2]
    dies_test = dies[ds.test]
    y_test = ds.labels[ds.test]
    sm_mask = dies_test < 1200
    lg_mask = dies_test >= 1200
    modes = ("r18_id_dec", "r18_p0_dec") if suite == "r18" else ("r1_id_dec", "r1_p0_dec")

    print(f"\n================ UNLOCKED TEST [{suite.upper()}] + SMALL/LARGE ================", flush=True)
    for mode in modes:
        recs = []
        for s in seeds:
            m_path = os.path.join(out_root, suite, f"p{frac:g}", f"seed{s}", f"{mode}_metrics.json")
            best_path = os.path.join(ckpt_root, suite, f"p{frac:g}", f"seed{s}", f"{mode}_best.pt")
            last_path = os.path.join(ckpt_root, suite, f"p{frac:g}", f"seed{s}", f"{mode}_last.pt")
            m = build_decoupled_model(suite, mode, cache, seed=s, device=device)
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
        for tag_k in ("best_test", "last_test"):
            tm = np.mean([r[tag_k]["all"]["macro_f1"] for r in recs])
            t8 = np.mean([r[tag_k]["all"]["macro_f1_8cls"] for r in recs])
            sf = np.mean([r[tag_k]["all"]["scratch_f1"] for r in recs])
            sm = np.mean([r[tag_k]["small_lt1200"]["macro_f1"] for r in recs])
            lg = np.mean([r[tag_k]["large_ge1200"]["macro_f1_8cls"] for r in recs])
            print(f"  {mode:11s} {tag_k:9s}: Test={tm:.4f} 8c={t8:.4f} S={sf:.4f} Sm={sm:.4f} Lg8c={lg:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", choices=["r18", "r1"], default=["r18", "r1"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\eq_quadratic_decoupled")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\eq_quadratic_decoupled")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--eval_test", action="store_true")
    args = p.parse_args()

    if args.check:
        cpu_smoke_check(args.cache)
        return
    if args.summarize:
        for suite in args.suites:
            summarize_suite(suite, args.out, args.frac, args.seeds)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval_test:
        for suite in args.suites:
            eval_test_suite(suite, args.out, args.ckpt_dir, args.frac, args.seeds, args.cache, args.dies, device)
        return

    ds = WM811K(args.cache, size=96, split_seed=0)
    empty_idx = find_real_empty_wafers(ds, limit=1000)
    print(f"[decoupled-eq] device={device} suites={args.suites} real_empty_wafers={len(empty_idx)}", flush=True)
    for suite in args.suites:
        modes = ("r18_id_dec", "r18_p0_dec") if suite == "r18" else ("r1_id_dec", "r1_p0_dec")
        for seed in args.seeds:
            for mode in modes:
                run_one(suite, mode, seed, args.frac, args.epochs, ds, empty_idx, args.cache, args.out, args.ckpt_dir, device, overwrite=args.overwrite)
        summarize_suite(suite, args.out, args.frac, args.seeds)


if __name__ == "__main__":
    main()
