"""Teacher-guided unlabeled learning (3 methods) + decoupled cRT on 0.13M wmr131k_rzp.

All 4 methods produce the EXACT same single 130,961-param wmr131k_rzp model at inference
(1x single forward pass, NO ensemble, NO TTA at test time), evaluated against dm_b0
(Val 0.8573 / Test 0.8708 across seeds 0, 1, 2).

Methods:
  --modes crt         : Freeze dm_b0 backbone, retrain fc only for 15ep with true distribution (pow=1.0).
  --modes soft_kd     : Soft-target self-distillation from D4-TTA teacher probs on 100k unlabeled + rot/hflip consistency.
  --modes label_prop  : k-NN cosine graph label propagation in teacher's 36-d feature space (lab + 100k unlab) -> student KD.
  --modes da_boundary : Distribution-Aligned teacher probs + entropy-weighted boundary sampling on 100k unlabeled -> student KD.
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
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")

DEFAULT_TEACHER_ROOT = r"F:\umm_export\umm_models\wafer_cache\dual_metric_ft"


def d4_views(x: torch.Tensor):
    """Yield all 8 D4 dihedral views of (B, 1, H, W)."""
    for k in range(4):
        xk = torch.rot90(x, k, dims=(-2, -1)) if k > 0 else x
        yield xk
        yield torch.flip(xk, dims=(-1,))


@torch.no_grad()
def predict_probs_single(model: nn.Module, ds: WM811K, indices: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    """Standard single-forward inference (NO TTA)."""
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(indices), batch_size):
        x_in = wm.to_input(ds.fetch(indices[i:i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x_in)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def extract_teacher_cache(
    teacher: nn.Module,
    ds: WM811K,
    lab_idx: np.ndarray,
    unlab_idx: np.ndarray,
    device: torch.device,
    use_tta: bool = True,
    batch_size: int = 512,
) -> dict:
    """Compute teacher soft probs and L2-normalized 36-d embeddings on lab + unlab once per seed."""
    teacher.eval()
    use_amp = device.type == "cuda"
    t0 = time.time()

    def _run_pool(indices: np.ndarray, need_probs: bool):
        n = len(indices)
        probs_out = np.zeros((n, NUM_CLASSES), dtype=np.float32) if need_probs else None
        feats_out = np.zeros((n, teacher.feat_dim), dtype=np.float32)
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            x_raw = ds.fetch(indices[i:j], device)
            x_in = wm.to_input(x_raw)
            if use_tta:
                p_acc = torch.zeros((j - i, NUM_CLASSES), device=device, dtype=torch.float32)
                f_acc = torch.zeros((j - i, teacher.feat_dim), device=device, dtype=torch.float32)
                for xv in d4_views(x_in):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        feat, _, _ = teacher.encode_with_spatial(xv)
                        logits = teacher.fc(feat)
                    f_acc += F.normalize(feat.float(), dim=1)
                    if need_probs:
                        p_acc += torch.softmax(logits.float(), dim=1)
                f_acc = F.normalize(f_acc / 8.0, dim=1)
                feats_out[i:j] = f_acc.cpu().numpy()
                if need_probs:
                    probs_out[i:j] = (p_acc / 8.0).cpu().numpy()
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    feat, _, _ = teacher.encode_with_spatial(x_in)
                    logits = teacher.fc(feat)
                feats_out[i:j] = F.normalize(feat.float(), dim=1).cpu().numpy()
                if need_probs:
                    probs_out[i:j] = torch.softmax(logits.float(), dim=1).cpu().numpy()
        return probs_out, feats_out

    _, z_lab = _run_pool(lab_idx, need_probs=False)
    p_unlab, z_unlab = _run_pool(unlab_idx, need_probs=True)
    dt = time.time() - t0
    pred_cnt = np.bincount(p_unlab.argmax(axis=1), minlength=NUM_CLASSES)
    print(f"[teacher_cache] {len(lab_idx)} lab + {len(unlab_idx)} unlab (tta={use_tta}) in {dt:.1f}s | unlab pred={pred_cnt.tolist()}", flush=True)
    return {"z_lab": z_lab, "z_unlab": z_unlab, "p_unlab": p_unlab, "cache_sec": dt}


@torch.no_grad()
def run_knn_label_propagation(
    z_lab: np.ndarray,
    y_lab: np.ndarray,
    z_unlab: np.ndarray,
    p_fallback: np.ndarray,
    device: torch.device,
    k: int = 15,
    alpha: float = 0.9,
    gamma: float = 3.0,
    n_iter: int = 20,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Symmetric normalized k-NN graph label propagation on (z_lab + z_unlab) on GPU."""
    t0 = time.time()
    n_lab = len(z_lab)
    n_unlab = len(z_unlab)
    n_all = n_lab + n_unlab

    Z = torch.from_numpy(np.concatenate([z_lab, z_unlab], axis=0)).to(device=device, dtype=torch.float32)
    Z = F.normalize(Z, dim=1)

    rows_list, cols_list, vals_list = [], [], []
    for i in range(0, n_all, chunk_size):
        j = min(i + chunk_size, n_all)
        sim = Z[i:j] @ Z.T  # (chunk, n_all)
        # exclude self
        ar = torch.arange(j - i, device=device)
        sim[ar, ar + i] = -1e9
        topv, topi = torch.topk(sim, k=k, dim=1)
        w = topv.clamp_min(0.0).pow(gamma)
        r = (ar + i).unsqueeze(1).expand_as(topi)
        rows_list.append(r.reshape(-1))
        cols_list.append(topi.reshape(-1))
        vals_list.append(w.reshape(-1))

    rows = torch.cat(rows_list)
    cols = torch.cat(cols_list)
    vals = torch.cat(vals_list)

    # Symmetrize W = 0.5 * (A + A^T)
    sym_rows = torch.cat([rows, cols])
    sym_cols = torch.cat([cols, rows])
    sym_vals = 0.5 * torch.cat([vals, vals])

    # Degree D
    deg = torch.zeros(n_all, device=device, dtype=torch.float32)
    deg.scatter_add_(0, sym_rows, sym_vals)
    inv_sqrt_deg = deg.clamp_min(1e-12).rsqrt()
    norm_vals = sym_vals * inv_sqrt_deg[sym_rows] * inv_sqrt_deg[sym_cols]

    S = torch.sparse_coo_tensor(
        torch.stack([sym_rows, sym_cols]), norm_vals, size=(n_all, n_all), device=device
    ).coalesce()

    Y = torch.zeros((n_all, NUM_CLASSES), device=device, dtype=torch.float32)
    y_t = torch.from_numpy(y_lab).to(device=device, dtype=torch.long)
    Y[:n_lab].scatter_(1, y_t.unsqueeze(1), 1.0)

    F_mat = Y.clone()
    for _ in range(n_iter):
        F_mat = alpha * torch.sparse.mm(S, F_mat) + (1.0 - alpha) * Y
        F_mat[:n_lab] = Y[:n_lab]

    F_u = F_mat[n_lab:].clamp_min(0.0)
    row_sum = F_u.sum(dim=1, keepdim=True)
    valid_row = (row_sum.squeeze(1) > 1e-12)
    p_lp = torch.zeros_like(F_u)
    p_lp[valid_row] = F_u[valid_row] / row_sum[valid_row]
    p_lp_np = p_lp.cpu().numpy()
    if not bool(valid_row.all()):
        bad = (~valid_row).cpu().numpy()
        p_lp_np[bad] = p_fallback[bad]

    # Temperature sharpen slightly? Keep raw normalized propagated probabilities for clean comparison
    dt = time.time() - t0
    lp_cnt = np.bincount(p_lp_np.argmax(axis=1), minlength=NUM_CLASSES)
    print(f"[label_prop] k={k} iter={n_iter} in {dt:.1f}s | unlab lp pred={lp_cnt.tolist()}", flush=True)
    return p_lp_np


def compute_da_boundary(p_unlab: np.ndarray, y_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distribution-Aligned soft targets + entropy-focused class-balanced sampling weights."""
    prior_true = np.bincount(y_lab, minlength=NUM_CLASSES).astype(np.float64)
    prior_true = prior_true / prior_true.sum()
    p_mean = np.clip(p_unlab.mean(axis=0).astype(np.float64), 1e-6, 1.0)

    ratio = (prior_true / p_mean).astype(np.float64)
    p_da = p_unlab.astype(np.float64) * ratio[None, :]
    p_da = p_da / np.clip(p_da.sum(axis=1, keepdims=True), 1e-12, None)
    p_da = p_da.astype(np.float32)

    # Normalized entropy in [0, 1]
    ent = -(p_da * np.log(np.clip(p_da, 1e-8, 1.0))).sum(axis=1) / math.log(NUM_CLASSES)
    # Class-balanced (pow=0.35) * boundary focus (0.15 + ent)
    cls = p_da.argmax(axis=1)
    cnt = np.bincount(cls, minlength=NUM_CLASSES).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    cls_w = (cnt[cls] ** (0.35 - 1.0))
    w = cls_w * (0.15 + ent)
    w = w / w.sum()
    da_cnt = np.bincount(cls, minlength=NUM_CLASSES)
    print(f"[da_boundary] ratio={np.round(ratio, 3).tolist()} | da pred={da_cnt.tolist()} | mean_ent={ent.mean():.3f}", flush=True)
    return p_da, w


def make_unlab_weights_pow(p_soft: np.ndarray, power: float = 0.35) -> np.ndarray:
    cls = p_soft.argmax(axis=1)
    cnt = np.bincount(cls, minlength=NUM_CLASSES).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    w = cnt[cls] ** (power - 1.0)
    return w / w.sum()


def eval_full(model: nn.Module, ds: WM811K, dies: np.ndarray, device: torch.device) -> tuple[dict, dict]:
    val_probs = predict_probs_single(model, ds, ds.val, device)
    test_probs = predict_probs_single(model, ds, ds.test, device)
    val_s = T._stratify(ds.labels[ds.val], val_probs, dies[ds.val])
    test_s = T._stratify(ds.labels[ds.test], test_probs, dies[ds.test])
    return val_s, test_s


def run_crt(
    seed: int, frac: float, ds: WM811K, dies: np.ndarray, teacher_ckpt: str,
    out_root: str, ckpt_root: str, device: torch.device, crt_epochs: int = 15, overwrite: bool = False,
):
    out_dir = os.path.join(out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    tag = "tu_crt"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
    n_params = sum(p.numel() for p in model.parameters())

    # Freeze everything except fc
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")

    print(f"\n=== [{tag}] seed={seed} frac={frac} n_lab={len(lab)} params={n_params} (fc-only pow=1.0, {crt_epochs}ep) ===", flush=True)
    batch_size = 256
    sampler = T.BalancedSampler(ds.labels[lab], seed + 100, power=1.0)
    opt = torch.optim.AdamW(model.fc.parameters(), lr=5e-3, weight_decay=1e-4)
    steps = math.ceil(len(lab) / batch_size)
    sched = T._make_scheduler(opt, total_steps=crt_epochs * steps, warmup_steps=2 * steps)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    # Evaluate initial (epoch 0 = dm_b0) so best can never be worse than init on val
    best_val_f1 = T.compute_metrics(ds.labels[ds.val], predict_probs_single(model, ds, ds.val, device))["macro_f1"]
    best_ep = 0
    torch.save(model.state_dict(), best_path)

    for ep in range(1, crt_epochs + 1):
        model.eval()  # keep BN running stats frozen!
        model.fc.train()
        for _ in range(steps):
            idx = lab[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x_in = wm.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    feat, _, _ = model.encode_with_spatial(x_in)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model.fc(feat.detach()), y)
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()

        val_m = T.compute_metrics(ds.labels[ds.val], predict_probs_single(model, ds, ds.val, device))
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)
        if ep in (5, 10, crt_epochs):
            cm = val_m["confusion"]
            print(f"  ep={ep:2d}/{crt_epochs} val_macro={val_m['macro_f1']:.4f} best={best_val_f1:.4f} (ep={best_ep}) S_F1={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}", flush=True)

    last_val_s, last_test_s = eval_full(model, ds, dies, device)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    best_val_s, best_test_s = eval_full(model, ds, dies, device)
    elapsed = time.time() - t0

    out = {
        "mode": "crt", "seed": seed, "frac": frac, "n_lab": int(len(lab)),
        "params": int(n_params), "best_epoch": int(best_ep), "elapsed_sec": round(elapsed, 1),
        "val": best_val_s, "test_argmax": best_test_s,
        "last_val": last_val_s, "last_test": last_test_s,
    }
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)
    va = best_val_s["all"]; ta = best_test_s["all"]
    print(f"[DONE {tag} s{seed}] {elapsed:.1f}s | Val={va['macro_f1']:.4f} S={va['per_class_f1']['Scratch']:.4f} (S->n={va['confusion'][6][8]} n->S={va['confusion'][8][6]}) | Test={ta['macro_f1']:.4f} S={ta['per_class_f1']['Scratch']:.4f} (S->n={ta['confusion'][6][8]} n->S={ta['confusion'][8][6]})", flush=True)


def run_student_kd(
    mode: str, seed: int, frac: float, epochs: int, ds: WM811K, dies: np.ndarray,
    lab: np.ndarray, unlab: np.ndarray, p_target: np.ndarray, u_weights: np.ndarray,
    out_root: str, ckpt_root: str, device: torch.device,
    temp: float = 2.0, lam_u: float = 1.0, steps_per_ep: int = 56, overwrite: bool = False,
):
    out_dir = os.path.join(out_root, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    tag = f"tu_{mode}"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{tag}] seed={seed} frac={frac} n_lab={len(lab)} n_unlab={len(unlab)} params={n_params} steps/ep={steps_per_ep} ===", flush=True)

    batch_size = 256
    lr = 1.5e-3
    wd = 3e-4
    warmup_epochs = 5
    sample_pow = 0.35

    lab_sampler = T.BalancedSampler(ds.labels[lab], seed, power=sample_pow)
    u_rng = np.random.default_rng(seed + 777)
    u_cdf = np.cumsum(u_weights)
    u_cdf[-1] = 1.0

    # Precompute temperature-scaled teacher targets on GPU for fast KL
    p_t = torch.from_numpy(p_target).to(device=device, dtype=torch.float32)
    if temp != 1.0:
        p_t = torch.pow(p_t.clamp_min(1e-8), 1.0 / temp)
        p_t = p_t / p_t.sum(dim=1, keepdim=True)

    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = T._make_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_steps=warmup_epochs * steps_per_ep)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    best_val_f1 = -1.0
    best_ep = 0

    for ep in range(1, epochs + 1):
        model.train()
        tot_sup = 0.0
        tot_u = 0.0
        w_u = lam_u * min(1.0, ep / 10.0)
        for _ in range(steps_per_ep):
            l_idx = lab[lab_sampler(batch_size)]
            y_l = torch.from_numpy(ds.labels[l_idx]).to(device).long()

            u_pos = np.searchsorted(u_cdf, u_rng.random(batch_size))
            u_pos = np.clip(u_pos, 0, len(unlab) - 1)
            u_idx = unlab[u_pos]
            p_u = p_t[torch.from_numpy(u_pos).to(device)]

            with torch.no_grad():
                x_l = wm.to_input(A.hflip(A.rotate(ds.fetch(l_idx, device))))
                x_u = wm.to_input(A.hflip(A.rotate(ds.fetch(u_idx, device))))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits_all = model(torch.cat([x_l, x_u], dim=0))
                logits_l, logits_u = logits_all[:batch_size], logits_all[batch_size:]
                loss_sup = criterion(logits_l, y_l)
                log_q = F.log_softmax(logits_u.float() / temp, dim=1)
                loss_u = F.kl_div(log_q, p_u, reduction="batchmean") * (temp * temp)
                loss = loss_sup + w_u * loss_u

            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                sched.step()
            tot_sup += float(loss_sup.item())
            tot_u += float(loss_u.item())

        val_m = T.compute_metrics(ds.labels[ds.val], predict_probs_single(model, ds, ds.val, device))
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), best_path)

        if ep in (15, 30, 45, epochs):
            cm = val_m["confusion"]
            print(
                f"  ep={ep:2d}/{epochs} sup={tot_sup/steps_per_ep:.4f} kd={tot_u/steps_per_ep:.4f} "
                f"val_macro={val_m['macro_f1']:.4f} best={best_val_f1:.4f} "
                f"S_F1={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )

    last_val_s, last_test_s = eval_full(model, ds, dies, device)
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    best_val_s, best_test_s = eval_full(model, ds, dies, device)
    elapsed = time.time() - t0

    out = {
        "mode": mode, "seed": seed, "frac": frac, "n_lab": int(len(lab)), "n_unlab": int(len(unlab)),
        "params": int(n_params), "best_epoch": int(best_ep), "elapsed_sec": round(elapsed, 1),
        "temp": temp, "lam_u": lam_u, "steps_per_ep": steps_per_ep,
        "val": best_val_s, "test_argmax": best_test_s,
        "last_val": last_val_s, "last_test": last_test_s,
    }
    with open(metrics_path, "w") as f:
        json.dump(out, f, indent=2)
    va = best_val_s["all"]; ta = best_test_s["all"]
    print(
        f"[DONE {tag} s{seed}] {elapsed:.1f}s | "
        f"Val={va['macro_f1']:.4f} S={va['per_class_f1']['Scratch']:.4f} (Sm={best_val_s['small_lt1200']['scratch_f1']:.4f} Lg={best_val_s['large_ge1200']['scratch_f1']:.4f} S->n={va['confusion'][6][8]} n->S={va['confusion'][8][6]}) | "
        f"Test={ta['macro_f1']:.4f} S={ta['per_class_f1']['Scratch']:.4f} (S->n={ta['confusion'][6][8]} n->S={ta['confusion'][8][6]})",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["soft_kd", "label_prop", "da_boundary", "crt"],
                   choices=["soft_kd", "label_prop", "da_boundary", "crt"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--crt_epochs", type=int, default=15)
    p.add_argument("--n_unlab", type=int, default=100000)
    p.add_argument("--steps_per_ep", type=int, default=56)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lam_u", type=float, default=1.0)
    p.add_argument("--no_tta", action="store_true")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--teacher_root", default=DEFAULT_TEACHER_ROOT)
    p.add_argument("--out_root", default=r"F:\umm_export\capstone-WM-811K\results\teacher_unlabeled_ft")
    p.add_argument("--ckpt_root", default=r"F:\umm_export\umm_models\wafer_cache\teacher_unlabeled_ft")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = WM811K(a.cache, size=96, split_seed=0)
    dies = np.load(T.DEFAULT_DIES)[:, 2]
    unlab = ds.unlabeled[:a.n_unlab]

    need_cache_modes = {"soft_kd", "label_prop", "da_boundary"}

    for seed in a.seeds:
        teacher_ckpt = os.path.join(a.teacher_root, f"p{a.frac:g}", f"seed{seed}", "dm_b0_best.pt")
        if not os.path.exists(teacher_ckpt):
            raise FileNotFoundError(f"Missing teacher ckpt: {teacher_ckpt}")
        lab = ds.labeled_subset(a.frac, seed=seed)

        # Check if any unlabeled mode still needs to run for this seed
        active_unlab = []
        for m in a.modes:
            if m in need_cache_modes:
                mp = os.path.join(a.out_root, f"p{a.frac:g}", f"seed{seed}", f"tu_{m}_metrics.json")
                if a.overwrite or not os.path.exists(mp):
                    active_unlab.append(m)

        cache = None
        if active_unlab:
            teacher = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
            teacher.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
            cache = extract_teacher_cache(teacher, ds, lab, unlab, device, use_tta=(not a.no_tta))
            del teacher
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for mode in a.modes:
            if mode == "crt":
                run_crt(seed, a.frac, ds, dies, teacher_ckpt, a.out_root, a.ckpt_root, device,
                        crt_epochs=a.crt_epochs, overwrite=a.overwrite)
            elif mode == "soft_kd":
                if cache is None:
                    continue
                w = make_unlab_weights_pow(cache["p_unlab"], power=0.35)
                run_student_kd("soft_kd", seed, a.frac, a.epochs, ds, dies, lab, unlab, cache["p_unlab"], w,
                               a.out_root, a.ckpt_root, device, temp=a.temp, lam_u=a.lam_u,
                               steps_per_ep=a.steps_per_ep, overwrite=a.overwrite)
            elif mode == "label_prop":
                if cache is None:
                    continue
                p_lp = run_knn_label_propagation(
                    cache["z_lab"], ds.labels[lab], cache["z_unlab"], cache["p_unlab"], device
                )
                w = make_unlab_weights_pow(p_lp, power=0.35)
                run_student_kd("label_prop", seed, a.frac, a.epochs, ds, dies, lab, unlab, p_lp, w,
                               a.out_root, a.ckpt_root, device, temp=a.temp, lam_u=a.lam_u,
                               steps_per_ep=a.steps_per_ep, overwrite=a.overwrite)
            elif mode == "da_boundary":
                if cache is None:
                    continue
                p_da, w = compute_da_boundary(cache["p_unlab"], ds.labels[lab])
                run_student_kd("da_boundary", seed, a.frac, a.epochs, ds, dies, lab, unlab, p_da, w,
                               a.out_root, a.ckpt_root, device, temp=a.temp, lam_u=a.lam_u,
                               steps_per_ep=a.steps_per_ep, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
