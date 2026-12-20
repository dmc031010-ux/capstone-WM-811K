"""Track 2 Stage 2: Fair 100K SSL Pretraining + Frozen Probe + 90-Epoch FT on Winning SP-WNet v2."""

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
from sp_wnet import SPWNet, optimize_class_scales
from wafer import augment as A
from wafer import models as wmodels
from wafer import selfsup
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed


def _resolve_dies_path(cache: str, explicit_dies: str | None) -> str | None:
    if explicit_dies and os.path.exists(explicit_dies):
        return explicit_dies
    for cand in (
        os.path.join(cache, "wm811k_shapes_dies.npy"),
        r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy",
    ):
        if os.path.exists(cand):
            return cand
    return None


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


@torch.no_grad()
def encode_spwnet(model: SPWNet, ds: WM811K, idx: np.ndarray, device: torch.device, bs: int = 1024) -> torch.Tensor:
    model.eval()
    feats = []
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    for i in range(0, len(idx), bs):
        xb = wmodels.to_input(ds.fetch(idx[i:i + bs], device))
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            z = model.encode(xb).float()
        feats.append(F.normalize(z, dim=1))
    return torch.cat(feats, dim=0)


def pretrain_spwnet_ssl(
    spec: dict,
    model_args,
    ds: WM811K,
    sub: np.ndarray,
    ssl_mode: str,
    epochs: int,
    batch_size: int,
    lr: float,
    wd: float,
    temp: float,
    seed: int,
    device: torch.device,
    out_ckpt: str,
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
    preset: str = "r4b_topo_res",
):
    set_seed(seed)
    model = build_model_from_spec(spec, model_args).to(device)
    k_dim = model.in_dim
    proj = nn.Sequential(
        nn.Linear(k_dim, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Linear(256, 128),
    ).to(device)

    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = len(sub) // batch_size
    total_steps = max(1, steps * epochs)
    sched = _make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    rng = np.random.default_rng(seed)
    labels = torch.arange(batch_size, device=device)

    print(
        f"--- SP-WNet v2 SSL ({ssl_mode}) params={sum(p.numel() for p in model.parameters()):,} "
        f"in_dim={k_dim} sub={len(sub):,} ep={epochs} B={batch_size} lr={lr:g} dtype={str(amp_dtype).split('.')[-1]} ---",
        flush=True,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        proj.train()
        t0 = time.time()
        tot = 0.0
        perm = rng.permutation(sub)
        for s in range(steps):
            batch_idx = np.sort(perm[s * batch_size:(s + 1) * batch_size])
            with torch.no_grad():
                x = ds.fetch(batch_idx, device)
                if ssl_mode == "simclr":
                    v1 = A.strong(A.rotate(x), None, 0.0, keep=False, ops=A.STRONG_OPS)
                    v2 = A.strong(A.rotate(x), None, 0.0, keep=False, ops=A.STRONG_OPS)
                    v_all = wmodels.to_input(torch.cat([v1, v2], dim=0))
                elif ssl_mode == "cmv_k11_1":
                    v1a, v1b = A.complementary_checker_pair(
                        x, cell=6, s_range=(0.90, 1.22), noise_range=(0.005, 0.025)
                    )
                    v2a, v2b = A.complementary_checker_pair(
                        x, cell=6, s_range=(0.90, 1.22), noise_range=(0.005, 0.025)
                    )
                    v_all = wmodels.to_input(torch.cat([v1a, v1b, v2a, v2b], dim=0))
                elif ssl_mode == "cmv_k11_2":
                    v1a, v1b = A.complementary_checker_pair(
                        x, cell=6, s_range=(0.75, 1.15), noise_range=(0.03, 0.06)
                    )
                    v2a, v2b = A.complementary_checker_pair(
                        x, cell=6, s_range=(0.75, 1.15), noise_range=(0.03, 0.06)
                    )
                    v_all = wmodels.to_input(torch.cat([v1a, v1b, v2a, v2b], dim=0))
                elif ssl_mode == "cmv_k11_3":
                    va = A.hflip(
                        A.rotate(
                            A.whole_wafer_scale_noise(
                                x,
                                s_range=(0.82, 1.18),
                                aspect_range=(0.88, 1.14),
                                shift_frac=0.10,
                                noise_range=(0.005, 0.020),
                            )
                        )
                    )
                    vb1, vb2 = A.complementary_checker_pair(
                        A.hflip(x),
                        cell=6,
                        split_range=(0.40, 0.60),
                        apply_rotate=True,
                        s_range=(0.90, 1.22),
                        noise_range=(0.005, 0.020),
                    )
                    v_all = wmodels.to_input(torch.cat([va, vb1, vb2], dim=0))
                else:
                    raise ValueError(f"Unknown ssl_mode: {ssl_mode!r}")

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                z_all = F.normalize(proj(model.encode(v_all)).float(), dim=1)

            if ssl_mode == "simclr":
                z = z_all
            elif ssl_mode == "cmv_k11_3":
                z_a, z_b1, z_b2 = z_all.chunk(3, dim=0)
                z_b = F.normalize(0.5 * (z_b1 + z_b2), dim=1)
                z = torch.cat([z_a, z_b], dim=0)
            else:
                z1a, z1b, z2a, z2b = z_all.chunk(4, dim=0)
                z_a = F.normalize(0.5 * (z1a + z1b), dim=1)
                z_b = F.normalize(0.5 * (z2a + z2b), dim=1)
                z = torch.cat([z_a, z_b], dim=0)

            sim = (z @ z.T) / temp
            sim.fill_diagonal_(-1e4)
            target = torch.cat([labels + batch_size, labels])
            loss = F.cross_entropy(sim, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s}: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    sched.step()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
                sched.step()
            tot += float(loss.item())

        avg_loss = tot / max(steps, 1)
        print(f"ssl epoch={ep}/{epochs} loss={avg_loss:.4f} sec={time.time() - t0:.1f}", flush=True)
        if ep % 10 == 0 or ep == epochs:
            torch.save(model.state_dict(), out_ckpt)
        if live_progress_dir:
            _write_live_progress(
                live_progress_dir,
                {
                    "tag": f"{preset}+{ssl_mode} SSL",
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

    print(f"Saved SSL checkpoint -> {out_ckpt}", flush=True)
    return model


def finetune_spwnet(
    preset: str,
    spec: dict,
    model_args,
    enc_ckpt: str,
    ds: WM811K,
    lab_idx: np.ndarray,
    dies_val,
    dies_test,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    out_dir: str,
    ssl_mode: str,
    grad_clip: float = 1.0,
    live_progress_dir: str | None = None,
):
    set_seed(seed)
    model = build_model_from_spec(spec, model_args).to(device)
    sd = torch.load(enc_ckpt, map_location=device, weights_only=True)
    backbone_sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    model.load_state_dict(backbone_sd, strict=False)

    steps = math.ceil(len(lab_idx) / batch_size)
    lr = float(spec.get("lr", 1.5e-3))
    wd = float(spec.get("wd", 1e-4))
    warmup_ep = int(spec.get("warmup_epochs", 0))
    sample_pow = float(spec.get("sample_pow", 0.35))
    ls = float(spec.get("label_smoothing", 0.0))

    criterion = nn.CrossEntropyLoss(label_smoothing=ls)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = _make_scheduler(opt, epochs * steps, warmup_ep * steps)
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    sampler = BalancedSampler(ds.labels[lab_idx], seed, power=sample_pow)

    os.makedirs(out_dir, exist_ok=True)
    best_path = os.path.join(out_dir, f"spwnet_v2_{preset}_{ssl_mode}_ft{epochs}_best.pt")
    best_val_f1 = -1.0
    best_ep = 0

    print(
        f"--- SP-WNet v2 FT ({preset} + {ssl_mode}) ep={epochs} lr={lr} wd={wd} ls={ls} dtype={str(amp_dtype).split('.')[-1]} ---",
        flush=True,
    )
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for s in range(steps):
            idx = lab_idx[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits, z_in, g = model(x, return_aux=True)
                loss = criterion(logits, y)
                if model.use_gate and g is not None:
                    loss = loss + 1e-3 * g.float().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s}: {loss.item()}")
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if z_in is not None and z_in.grad is not None and torch.isfinite(z_in.grad).all():
                    model.update_sensitivity(z_in.grad, y)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= scale_before:
                    sched.step()
            else:
                loss.backward()
                if z_in is not None and z_in.grad is not None and torch.isfinite(z_in.grad).all():
                    model.update_sensitivity(z_in.grad, y)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                sched.step()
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
                    "tag": f"{preset}+{ssl_mode} FT",
                    "preset_idx": 2,
                    "preset_total": 2,
                    "ep": ep,
                    "total_ep": epochs,
                    "loss": round(tot / steps, 4),
                    "val_macro": round(val_m["macro_f1"], 4),
                    "best_val_macro": round(best_val_f1, 4),
                    "s_f1": round(val_m["per_class_f1"]["Scratch"], 4),
                    "status": "done" if ep == epochs else "running",
                },
            )
        if ep % 5 == 0 or ep == epochs:
            cm = val_m["confusion"]
            print(
                f"[FT] ep={ep}/{epochs} loss={tot / steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                f"S_F1={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    val_probs = predict_probs(model, ds, ds.val, device)
    test_probs = predict_probs(model, ds, ds.test, device)
    scales, _ = optimize_class_scales(val_probs, ds.labels[ds.val])
    lat_ms = benchmark_latency_ms(model, device)

    tag = f"{preset}_{ssl_mode}_ssl_ft{epochs}"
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

    return {
        "ft_ckpt": best_path,
        "best_epoch": best_ep,
        "ft_sec": round(time.time() - t0, 1),
        "ms_per_wafer": round(lat_ms, 5),
        "scales": scales.tolist(),
        "val": _stratify(ds.labels[ds.val], val_probs, dies_val),
        "val_tuned": _stratify(ds.labels[ds.val], val_probs, dies_val, scales=scales),
        "test_argmax": _stratify(ds.labels[ds.test], test_probs, dies_test),
        "test_tuned": _stratify(ds.labels[ds.test], test_probs, dies_test, scales=scales),
        "sensitivity_png": sens_png,
        "top5_md": top5_md,
        "top5": top5,
    }


def main():
    p = argparse.ArgumentParser(description="SP-WNet v2 100K SSL + Frozen Probe + 90ep FT")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=None)
    p.add_argument("--preset", default="r3a_curv_ev", choices=list(TOURNEY_PRESETS))
    p.add_argument("--ssl_mode", default="cmv_k11_1", choices=["simclr", "cmv_k11_1", "cmv_k11_2", "cmv_k11_3"])
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--ft_epochs", type=int, default=90)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--ssl_lr", type=float, default=1e-3)
    p.add_argument("--ssl_wd", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--live_progress_dir", default=None)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--polar_r", type=int, default=12)
    p.add_argument("--polar_t", type=int, default=24)
    p.add_argument("--out", default="results/spwnet_v2_ssl_eval.json")
    p.add_argument("--skip_ssl_if_exists", action="store_true")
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

    sub_path = os.path.join(args.cache, "ver3", "runs", "resnet18", f"p{args.frac:g}", f"seed{args.seed}", "ssl_subset_random.npy")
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
    enc_ckpt = os.path.join(
        args.cache,
        "ver3",
        "runs",
        "spwnet_v2",
        f"p{args.frac:g}",
        f"seed{args.seed}",
        f"spwnet_v2_{args.preset}_{args.ssl_mode}_e{args.ssl_epochs}.pt",
    )

    if os.path.exists(enc_ckpt) and args.skip_ssl_if_exists:
        print(f"Reusing existing SSL encoder: {enc_ckpt}", flush=True)
        model = build_model_from_spec(spec, model_args).to(device)
        model.load_state_dict(torch.load(enc_ckpt, map_location=device, weights_only=True))
    else:
        model = pretrain_spwnet_ssl(
            spec,
            model_args,
            ds,
            sub,
            args.ssl_mode,
            args.ssl_epochs,
            args.batch_size,
            args.ssl_lr,
            args.ssl_wd,
            args.temp,
            args.seed,
            device,
            enc_ckpt,
            grad_clip=args.grad_clip,
            live_progress_dir=args.live_progress_dir,
            preset=args.preset,
        )

    y_l = torch.as_tensor(ds.labels[lab_idx], device=device)
    y_v_np = ds.labels[ds.val]
    y_t_np = ds.labels[ds.test]

    fl = encode_spwnet(model, ds, lab_idx, device)
    fv = encode_spwnet(model, ds, ds.val, device)
    ft = encode_spwnet(model, ds, ds.test, device)
    knn_val = _compute_detail(y_v_np, _knn_predict(fl, y_l, fv))
    knn_tst = _compute_detail(y_t_np, _knn_predict(fl, y_l, ft))
    lin_cw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "cw_inv") for s in range(3)])
    lin_unw = _summarize_probe_runs([_linear_probe_once(fl, y_l, fv, y_v_np, ft, y_t_np, s, "unweighted") for s in range(3)])
    print(
        f"[Frozen {args.preset}+{args.ssl_mode}] kNN Val/Tst={knn_val['macro_f1']:.4f}/{knn_tst['macro_f1']:.4f} | "
        f"Lin(cw) Val/Tst={lin_cw['val_macro_mean']:.4f}/{lin_cw['test_macro_mean']:.4f} S={lin_cw['val_scratch_mean']:.4f} | "
        f"Lin(unw) Val={lin_unw['val_macro_mean']:.4f} S={lin_unw['val_scratch_mean']:.4f}",
        flush=True,
    )

    ft_dir = os.path.dirname(os.path.abspath(args.out))
    ft_res = finetune_spwnet(
        args.preset,
        spec,
        model_args,
        enc_ckpt,
        ds,
        lab_idx,
        dies_val,
        dies_test,
        args.ft_epochs,
        args.batch_size,
        args.seed,
        device,
        ft_dir,
        args.ssl_mode,
        grad_clip=args.grad_clip,
        live_progress_dir=args.live_progress_dir,
    )

    va = ft_res["val"]["all"]
    ta = ft_res["test_argmax"]["all"]
    vt = ft_res["val_tuned"]["all"]
    tt = ft_res["test_tuned"]["all"]
    print(
        f"[FT {args.preset}+{args.ssl_mode}] Val={va['macro_f1']:.4f}(Tuned={vt['macro_f1']:.4f}, S={va['per_class_f1']['Scratch']:.4f}) | "
        f"Test={ta['macro_f1']:.4f}(Tuned={tt['macro_f1']:.4f}, S={ta['per_class_f1']['Scratch']:.4f}, "
        f"S->n={ta['confusion'][SCRATCH_IDX][NONE_IDX]}, n->S={ta['confusion'][NONE_IDX][SCRATCH_IDX]})",
        flush=True,
    )

    payload = {
        "preset": args.preset,
        "ssl_mode": args.ssl_mode,
        "params": sum(p.numel() for p in model.parameters()),
        "active_factors": f"{model.active_factor_count()}/{model.in_dim}",
        "enc_ckpt": enc_ckpt,
        "frozen": {
            "knn_val": knn_val,
            "knn_test": knn_tst,
            "linear_cw_inv": lin_cw,
            "linear_unweighted": lin_unw,
        },
        "finetuned": ft_res,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"=== {args.out} ===", flush=True)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
