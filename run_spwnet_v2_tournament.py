"""Fair same-recipe backbone tournament for SP-WNet v2 vs CNN and TinyViT."""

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

from run_spwnet_bench import benchmark_latency_ms, compute_metrics, predict_probs, save_sensitivity_heatmap
from sp_wnet import SPWNet, TinyViT, optimize_class_scales
from wafer import augment as A
from wafer import models as wmodels
from wafer.data import CLASSES, NUM_CLASSES, WM811K
from wafer.engine import BalancedSampler, set_seed

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")
DEFAULT_DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"


TOURNEY_PRESETS = {
    # Round 0: Fair Clean Baseline (CrossEntropyLoss, BalancedSampler(0.35), 60ep + 20ep prune)
    "r0_cnn": dict(arch="cnn"),
    "r0_vit": dict(arch="vit"),
    "r0_sp1d": dict(arch="spwnet", stem_mode="1d", use_gate=False),
    "r0_sp2d": dict(arch="spwnet", stem_mode="2d", use_gate=False),
    "r0_spfull": dict(arch="spwnet", stem_mode="2d", use_gate=True, do_prune=True, prune_ratio=0.30),
    "r0_sp2d_m1b": dict(arch="spwnet", stem_mode="2d", use_gate=False, loss_mode="logit_adj", sample_pow=0.50),
    # Round 1: Single-variable ablation of M2..M6 under identical clean CE + BalancedSampler(0.35)
    "r1_m2_bn": dict(arch="spwnet", stem_mode="2d", use_gate=False, norm_mode="bn"),
    "r1_m3_aniso": dict(arch="spwnet", stem_mode="2d", use_gate=False, aniso_scale=True),
    "r1_m4_cradon": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True),
    "r1_m5_ptopo": dict(arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True),
    "r1_m6_spec": dict(arch="spwnet", stem_mode="2d", use_gate=True, specialist_prune=True, do_prune=True, prune_ratio=0.30),
    # Round 2: Combine Round 1 winners
    "r2_m4_m5": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True),
    # Round 3: CurvilinearEvidenceBranch + High-res Polar + Combined / Regularized polish
    "r3a_curv_ev": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, curv_ev=True),
    "r3b_polar_hi": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, polar_hi=True),
    "r3c_combo": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, polar_hi=True, curv_ev=True),
    "r3d_curv_wide": dict(arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, curv_ev=True, curv_width="wide"),
    "r3e_curv_reg": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, curv_ev=True,
        hidden_dim=192, dropout=0.15, wd=3e-4, warmup_epochs=5, label_smoothing=0.05,
    ),
    "r3f_combo_reg": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, polar_hi=True,
        curv_ev=True, curv_width="wide", hidden_dim=192, dropout=0.15, wd=3e-4, warmup_epochs=5, label_smoothing=0.05,
    ),
    # Round 4: WaferTopoResBranch (physics channels + true-3x3 residual) & Group-wise LN + clean CE
    "r4b_topo_res": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True, topo_res=True, group_ln=True,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "r4c_topo_res_cradon": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, topo_res=True, group_ln=True,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "r4a_curv_gfn": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, curved_radon=True, polar_topo=True, curv_ev=True, group_ln=True,
        hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    # Round 4d: WaferTopoResBranch + 12x12 spatial attention (+ optional 4-root hierarchical criterion head)
    "r4d_topo_attn": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True, topo_res=True, topo_attn=True, group_ln=True,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "r4d_topo_attn_hier": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True, topo_res=True, topo_attn=True, group_ln=True,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
        hier_head=True, hier_hidden=48, within_weight=0.5,
    ),
    # Round 4d-Fast: stride=2 Stage1 in TopoResBranch + drop redundant 2D line_k9/k5 convs
    "r4d_fast": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True, topo_res=True, topo_attn=True, group_ln=True,
        use_2d_lines=False, topo_s1_stride=2,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "r4d_fast_hier": dict(
        arch="spwnet", stem_mode="2d", use_gate=False, polar_topo=True, topo_res=True, topo_attn=True, group_ln=True,
        use_2d_lines=False, topo_s1_stride=2,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
        hier_head=True, hier_hidden=48, within_weight=0.5,
    ),
    # Ablation: WaferTopoResBranch ONLY (drop all 5 geometric branches: Radial/Sector/Radon/Polar2D/PolarTopo)
    "r4d_topo_only": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="6ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch1": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch1_nomlp": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch1_nomlp_noattn": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_topk4": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_pool_topk=4,
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_avgpool": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_avg_nof12": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False,
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_p1_zmaxavg": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False,
        topo_zone_mode="3zone", topo_zone_stat="max_avg",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_p2_2zone": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False,
        topo_zone_mode="2zone", topo_zone_stat="max",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_p3_soft3": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False,
        topo_zone_mode="soft3", topo_zone_stat="max",
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_avg_nof12_nozone": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False, topo_zone_pool=False,
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_avg_nof12_nomask": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_fine_pool=False, topo_valid_mask=False,
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_min_avg_noproj": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_down_pool="avg", topo_use_proj=False,
        n_blocks=0, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch1_noattn": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=False, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch1_nozone": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="1ch", topo_zone_pool=False,
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch2": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="2ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch3": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="3ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
    "topo_ch4": dict(
        arch="spwnet", stem_mode="topo_only", use_gate=False, polar_topo=False, topo_res=True, topo_attn=True, group_ln=False,
        use_2d_lines=False, topo_s1_stride=2, topo_in_mode="4ch",
        n_blocks=2, hidden_dim=128, dropout=0.1, wd=3e-4, warmup_epochs=5, label_smoothing=0.0,
    ),
}


class LogitAdjustedCELoss(nn.Module):
    """Balanced Softmax / Logit-Adjusted Cross-Entropy for long-tail class counts."""

    def __init__(self, class_counts, tau: float = 1.0):
        super().__init__()
        priors = np.asarray(class_counts, dtype=np.float64).clip(min=1.0)
        priors = priors / priors.sum()
        self.register_buffer("log_prior", torch.tensor(np.log(priors) * float(tau), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        adj = logits.float() + self.log_prior.to(logits.device).unsqueeze(0)
        return F.cross_entropy(adj, target)


def build_model_from_spec(spec: dict, args) -> nn.Module:
    arch = spec["arch"]
    dropout = spec.get("dropout", args.dropout)
    if arch == "cnn":
        wmodels.USE_SA = False
        wmodels.SOFT_STEM = False
        wmodels.POOL_MODE = None
        wmodels.INPUT_DILATE = 0
        wmodels.IMAGENET = False
        return wmodels.build_model("resnet18", NUM_CLASSES)
    if arch == "vit":
        return TinyViT(num_classes=NUM_CLASSES, img_size=96, patch_size=8, dim=192, depth=4, heads=4, dropout=dropout)
    if arch == "spwnet":
        return SPWNet(
            num_classes=NUM_CLASSES,
            img_size=96,
            stem_mode=spec.get("stem_mode", "2d"),
            hidden_dim=spec.get("hidden_dim", args.hidden_dim),
            n_blocks=spec.get("n_blocks", args.n_blocks),
            use_gate=spec.get("use_gate", False),
            dropout=dropout,
            norm_mode=spec.get("norm_mode", "ln"),
            aniso_scale=spec.get("aniso_scale", False),
            curved_radon=spec.get("curved_radon", False),
            polar_topo=spec.get("polar_topo", False),
            polar_r=spec.get("polar_r", args.polar_r),
            polar_t=spec.get("polar_t", args.polar_t),
            polar_hi=spec.get("polar_hi", False),
            curv_ev=spec.get("curv_ev", False),
            curv_width=spec.get("curv_width", "base"),
            topo_res=spec.get("topo_res", False),
            topo_attn=spec.get("topo_attn", False),
            use_2d_lines=spec.get("use_2d_lines", True),
            topo_s1_stride=spec.get("topo_s1_stride", 1),
            topo_in_mode=spec.get("topo_in_mode", "6ch"),
            topo_zone_pool=spec.get("topo_zone_pool", True),
            topo_pool_topk=spec.get("topo_pool_topk", 1),
            topo_down_pool=spec.get("topo_down_pool", "max"),
            topo_fine_pool=spec.get("topo_fine_pool", True),
            topo_use_proj=spec.get("topo_use_proj", True),
            topo_valid_mask=spec.get("topo_valid_mask", True),
            topo_zone_mode=spec.get("topo_zone_mode", "3zone"),
            topo_zone_stat=spec.get("topo_zone_stat", "max"),
            group_ln=spec.get("group_ln", False),
            specialist_prune=spec.get("specialist_prune", False),
            hier_head=spec.get("hier_head", False),
            hier_hidden=spec.get("hier_hidden", 48),
        )
    raise ValueError(f"Unknown arch {arch!r}")


def _make_scheduler(opt, total_steps: int, warmup_steps: int):
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    def _lr_lam(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)


def _write_live_progress(out_dir: str, payload: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "live_progress.json")
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, dst)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def train_clean_epochs(
    model, ds, lab_idx, sampler, criterion, opt, sched, scaler, device,
    epochs: int, batch_size: int, gate_reg: float, best_path: str,
    track_sens: bool = True, progress_ctx: dict | None = None,
    within_weight: float = 0.5, label_smoothing: float = 0.0,
):
    steps = math.ceil(len(lab_idx) / batch_size)
    best_val_f1 = -1.0
    use_amp = device.type == "cuda"
    is_sp = isinstance(model, SPWNet)
    want_aux = is_sp and (model.use_gate or track_sens)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = lab_idx[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wmodels.to_input(A.hflip(A.rotate(ds.fetch(idx, device))))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if is_sp and model.hier_head:
                    if want_aux:
                        loss, logits, z_in, g = model.compute_loss(
                            x, y, criterion, return_aux=True,
                            within_weight=within_weight, label_smoothing=label_smoothing,
                        )
                        if model.use_gate and g is not None:
                            loss = loss + gate_reg * g.float().mean()
                    else:
                        loss, logits = model.compute_loss(
                            x, y, criterion, return_aux=False,
                            within_weight=within_weight, label_smoothing=label_smoothing,
                        )
                        z_in = None
                elif want_aux:
                    logits, z_in, g = model(x, return_aux=True)
                    loss = criterion(logits, y)
                    if model.use_gate and g is not None:
                        loss = loss + gate_reg * g.float().mean()
                else:
                    logits = model(x)
                    loss = criterion(logits, y)
                    z_in = None

            scaler.scale(loss).backward()
            if want_aux and z_in is not None and z_in.grad is not None:
                model.update_sensitivity(z_in.grad, y)
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if sched is not None and scaler.get_scale() >= scale_before:
                sched.step()
            tot += float(loss.item())

        val_probs = predict_probs(model, ds, ds.val, device)
        val_m = compute_metrics(ds.labels[ds.val], val_probs)
        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            torch.save(model.state_dict(), best_path)
        if progress_ctx is not None:
            _write_live_progress(
                progress_ctx["out_dir"],
                {
                    "tag": progress_ctx["tag"],
                    "preset_idx": progress_ctx["preset_idx"],
                    "preset_total": progress_ctx["preset_total"],
                    "ep": ep,
                    "total_ep": epochs,
                    "loss": round(tot / steps, 4),
                    "val_macro": round(val_m["macro_f1"], 4),
                    "best_val_macro": round(best_val_f1, 4),
                    "s_f1": round(val_m["per_class_f1"]["Scratch"], 4),
                    "status": progress_ctx.get("status", "train"),
                },
            )
        if ep % 10 == 0 or ep == epochs:
            cm = val_m["confusion"]
            print(
                f"  ep={ep:02d}/{epochs} loss={tot / steps:.4f} val_macro={val_m['macro_f1']:.4f} "
                f"S_F1={val_m['per_class_f1']['Scratch']:.4f} S->n={cm[SCRATCH_IDX][NONE_IDX]} n->S={cm[NONE_IDX][SCRATCH_IDX]}",
                flush=True,
            )


def _stratify(y_true: np.ndarray, probs: np.ndarray, dies_split: np.ndarray | None, scales=None) -> dict:
    res = {"all": compute_metrics(y_true, probs, scales=scales)}
    if dies_split is not None:
        for tag, mask in (("small_lt1200", dies_split < 1200), ("large_ge1200", dies_split >= 1200)):
            m = compute_metrics(y_true[mask], probs[mask], scales=scales)
            res[tag] = {
                "n": int(mask.sum()),
                "macro_f1": m["macro_f1"],
                "scratch_f1": m["per_class_f1"]["Scratch"],
                "s_to_none": m["confusion"][SCRATCH_IDX][NONE_IDX],
                "none_to_s": m["confusion"][NONE_IDX][SCRATCH_IDX],
            }
    return res


def run_one_config(
    tag: str, spec: dict, ds: WM811K, lab_idx: np.ndarray, dies_val, dies_test, args, device: torch.device,
    preset_idx: int = 0, preset_total: int = 1,
):
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    mjson_path = os.path.join(out_dir, f"{tag}_metrics.json")
    if os.path.exists(mjson_path) and not args.overwrite:
        print(f"[skip] {tag} already exists ({mjson_path})", flush=True)
        with open(mjson_path, encoding="utf-8") as fh:
            return json.load(fh)["summary_row"]

    set_seed(args.seed)
    model = build_model_from_spec(spec, args).to(device)
    params_total = sum(p.numel() for p in model.parameters())
    epochs = int(spec.get("epochs", args.epochs))
    steps = math.ceil(len(lab_idx) / args.batch_size)
    lr = float(spec.get("lr", args.lr))
    wd = float(spec.get("wd", args.wd))
    warmup_ep = int(spec.get("warmup_epochs", args.warmup_epochs))
    sample_pow = float(spec.get("sample_pow", args.sample_pow))
    loss_mode = spec.get("loss_mode", "ce")
    label_smoothing = float(spec.get("label_smoothing", args.label_smoothing))
    track_sens = bool(spec.get("track_sensitivity", True))

    counts = np.bincount(ds.labels[lab_idx], minlength=NUM_CLASSES)
    criterion = (
        LogitAdjustedCELoss(counts, tau=1.0).to(device)
        if loss_mode == "logit_adj"
        else nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = _make_scheduler(opt, epochs * steps, warmup_ep * steps)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
    sampler = BalancedSampler(ds.labels[lab_idx], args.seed, power=sample_pow)
    best_path = os.path.join(out_dir, f"{tag}_best.pt")

    print(f"\n=== [{tag}] params={params_total:,} loss={loss_mode} pow={sample_pow} ep={epochs} ===", flush=True)
    t0 = time.time()
    prog_ctx = dict(out_dir=out_dir, tag=tag, preset_idx=preset_idx, preset_total=preset_total, status="train")
    within_weight = float(spec.get("within_weight", 0.5))
    train_clean_epochs(
        model, ds, lab_idx, sampler, criterion, opt, sched, scaler, device,
        epochs, args.batch_size, args.gate_reg, best_path, track_sens=track_sens, progress_ctx=prog_ctx,
        within_weight=within_weight, label_smoothing=label_smoothing,
    )
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    val_probs = predict_probs(model, ds, ds.val, device)
    test_probs = predict_probs(model, ds, ds.test, device)
    scales, val_tuned_f1 = optimize_class_scales(val_probs, ds.labels[ds.val])
    val_strat = _stratify(ds.labels[ds.val], val_probs, dies_val)
    val_tuned_strat = _stratify(ds.labels[ds.val], val_probs, dies_val, scales=scales)
    test_strat = _stratify(ds.labels[ds.test], test_probs, dies_test)
    test_tuned_strat = _stratify(ds.labels[ds.test], test_probs, dies_test, scales=scales)
    lat_ms = benchmark_latency_ms(model, device)
    active_factors = f"{model.active_factor_count()}/{model.in_dim}" if isinstance(model, SPWNet) else "-"
    pruned_names = []

    if spec.get("do_prune", False) and isinstance(model, SPWNet):
        p_ratio = float(spec.get("prune_ratio", args.prune_ratio))
        p_ep = int(spec.get("prune_epochs", args.prune_epochs))
        p_info = model.prune_by_sensitivity(p_ratio)
        pruned_names = p_info["pruned_names"]
        active_factors = f"{p_info['kept']}/{model.in_dim}"
        print(f"  [Prune] kept={active_factors} pruned={p_info['pruned']}", flush=True)
        ft_opt = torch.optim.AdamW(model.parameters(), lr=lr * 0.3, weight_decay=wd)
        ft_sched = _make_scheduler(ft_opt, p_ep * steps, 0)
        ft_scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))
        ft_best = os.path.join(out_dir, f"{tag}_pruned_best.pt")
        prog_prune = dict(out_dir=out_dir, tag=tag, preset_idx=preset_idx, preset_total=preset_total, status="prune_ft")
        train_clean_epochs(
            model, ds, lab_idx, sampler, criterion, ft_opt, ft_sched, ft_scaler, device,
            p_ep, args.batch_size, args.gate_reg, ft_best, track_sens=track_sens, progress_ctx=prog_prune,
        )
        model.load_state_dict(torch.load(ft_best, map_location=device, weights_only=True))

        val_probs = predict_probs(model, ds, ds.val, device)
        test_probs = predict_probs(model, ds, ds.test, device)
        scales, val_tuned_f1 = optimize_class_scales(val_probs, ds.labels[ds.val])
        val_strat = _stratify(ds.labels[ds.val], val_probs, dies_val)
        val_tuned_strat = _stratify(ds.labels[ds.val], val_probs, dies_val, scales=scales)
        test_strat = _stratify(ds.labels[ds.test], test_probs, dies_test)
        test_tuned_strat = _stratify(ds.labels[ds.test], test_probs, dies_test, scales=scales)
        lat_ms = benchmark_latency_ms(model, device)

    interp = {}
    if isinstance(model, SPWNet) and (model.use_gate or track_sens):
        interp["top5"] = model.top_class_factors(CLASSES, top_k=5)
        interp["pruned_names"] = pruned_names
        sens_np = (model.class_sens_ema.detach().cpu() * model.prune_mask.detach().cpu().unsqueeze(0)).numpy()
        save_sensitivity_heatmap(sens_np, model.stem.factor_names, os.path.join(out_dir, f"{tag}_sensitivity.png"))
        with open(os.path.join(out_dir, f"{tag}_top5.md"), "w", encoding="utf-8") as fh:
            lines = [f"# {tag} Top-5 Sensitivity Geometric Factors per Class", ""]
            if pruned_names:
                lines.append(f"- Pruned ({len(pruned_names)}): `{', '.join(pruned_names)}`")
                lines.append("")
            for cname, items in interp["top5"].items():
                lines.append(f"- **{cname}**: " + ", ".join(f"`{fn}` ({v:.4f})" for fn, v in items))
            fh.write("\n".join(lines) + "\n")

    va, vt, ta, tt = val_strat["all"], val_tuned_strat["all"], test_strat["all"], test_tuned_strat["all"]
    row = dict(
        model=tag,
        params=params_total,
        active_factors=active_factors,
        train_sec=round(time.time() - t0, 1),
        ms_per_wafer=round(lat_ms, 5),
        val_macro_f1=round(va["macro_f1"], 4),
        val_tuned_macro_f1=round(vt["macro_f1"], 4),
        test_argmax_macro_f1=round(ta["macro_f1"], 4),
        test_tuned_macro_f1=round(tt["macro_f1"], 4),
        val_s_f1=va["per_class_f1"]["Scratch"],
        test_s_f1=ta["per_class_f1"]["Scratch"],
        test_tuned_s_f1=tt["per_class_f1"]["Scratch"],
        val_s_to_n=va["confusion"][SCRATCH_IDX][NONE_IDX],
        val_n_to_s=va["confusion"][NONE_IDX][SCRATCH_IDX],
        test_s_to_n=ta["confusion"][SCRATCH_IDX][NONE_IDX],
        test_n_to_s=ta["confusion"][NONE_IDX][SCRATCH_IDX],
        test_small_f1=round(test_strat.get("small_lt1200", {}).get("macro_f1", 0.0), 4),
        test_large_f1=round(test_strat.get("large_ge1200", {}).get("macro_f1", 0.0), 4),
    )
    for c in CLASSES:
        row[f"F1_{c}"] = ta["per_class_f1"][c]
        row[f"TunedF1_{c}"] = tt["per_class_f1"][c]

    payload = dict(
        tag=tag,
        spec=spec,
        params=params_total,
        active_factors=active_factors,
        val=val_strat,
        val_tuned=val_tuned_strat,
        test_argmax=test_strat,
        test_tuned=test_tuned_strat,
        scales=scales.tolist(),
        interpretability=interp,
        summary_row=row,
    )
    with open(mjson_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(
        f"-> [{tag}] Val={row['val_macro_f1']:.4f} (Tuned={row['val_tuned_macro_f1']:.4f}, S={row['val_s_f1']:.4f}) | "
        f"Test={row['test_argmax_macro_f1']:.4f} (Tuned={row['test_tuned_macro_f1']:.4f}, S={row['test_s_f1']:.4f}/{row['test_tuned_s_f1']:.4f}, "
        f"S->n={row['test_s_to_n']}, n->S={row['test_n_to_s']}) | <1200={row['test_small_f1']:.4f} >=1200={row['test_large_f1']:.4f}",
        flush=True,
    )
    return row


def refresh_reports(out_dir: str):
    rows = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith("_metrics.json"):
            with open(os.path.join(out_dir, fn), encoding="utf-8") as fh:
                data = json.load(fh)
            if "summary_row" in data:
                rows.append(data["summary_row"])
    if not rows:
        return

    csv_path = os.path.join(out_dir, "tourney_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# SP-WNet v2 Fair Tournament Summary",
        "",
        "| Model | Params | Active | Val Macro | Val Tuned | Test Argmax | Test Tuned | Val/Test S_F1 (Tuned S_F1) | Test S->n / n->S | Small(<1200) / Large |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['model']}` | {r['params']:,} | {r['active_factors']} | {r['val_macro_f1']:.4f} | {r['val_tuned_macro_f1']:.4f} | "
            f"{r['test_argmax_macro_f1']:.4f} | {r['test_tuned_macro_f1']:.4f} | "
            f"{r['val_s_f1']:.4f} / {r['test_s_f1']:.4f} ({r['test_tuned_s_f1']:.4f}) | "
            f"{r['test_s_to_n']} / {r['test_n_to_s']} | {r['test_small_f1']:.4f} / {r['test_large_f1']:.4f} |"
        )
    with open(os.path.join(out_dir, "tourney_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")


def main():
    p = argparse.ArgumentParser(description="Fair SP-WNet v2 Tournament")
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=DEFAULT_DIES)
    p.add_argument("--out_dir", default="results/sp_wnet_v2_tourney")
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--prune_epochs", type=int, default=20)
    p.add_argument("--prune_ratio", type=float, default=0.30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--sample_pow", type=float, default=0.35)
    p.add_argument("--gate_reg", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--n_blocks", type=int, default=3)
    p.add_argument("--polar_r", type=int, default=12)
    p.add_argument("--polar_t", type=int, default=24)
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--presets", nargs="*", default=[], choices=list(TOURNEY_PRESETS))
    p.add_argument("--custom_tag", default=None)
    p.add_argument("--stem_mode", default="2d", choices=["1d", "2d"])
    p.add_argument("--norm_mode", default="ln", choices=["ln", "bn"])
    p.add_argument("--aniso_scale", action="store_true")
    p.add_argument("--curved_radon", action="store_true")
    p.add_argument("--polar_topo", action="store_true")
    p.add_argument("--polar_hi", action="store_true")
    p.add_argument("--curv_ev", action="store_true")
    p.add_argument("--curv_width", default="base", choices=["base", "wide"])
    p.add_argument("--topo_res", action="store_true")
    p.add_argument("--group_ln", action="store_true")
    p.add_argument("--specialist_prune", action="store_true")
    p.add_argument("--use_gate", action="store_true")
    p.add_argument("--do_prune", action="store_true")
    p.add_argument("--loss_mode", default="ce", choices=["ce", "logit_adj"])
    p.add_argument("--label_smoothing", type=float, default=0.0)
    args = p.parse_args()

    device = torch.device(args.device)
    ds = WM811K(args.cache, size=96, split_seed=0)
    lab_idx = ds.labeled_subset(args.frac, seed=args.seed)
    dies_all = np.load(args.dies)[:, 2] if args.dies and os.path.exists(args.dies) else None
    dies_val = dies_all[ds.val] if dies_all is not None else None
    dies_test = dies_all[ds.test] if dies_all is not None else None

    queue = [(pname, TOURNEY_PRESETS[pname]) for pname in args.presets]
    if args.custom_tag:
        custom_spec = dict(
            arch="spwnet",
            stem_mode=args.stem_mode,
            norm_mode=args.norm_mode,
            aniso_scale=args.aniso_scale,
            curved_radon=args.curved_radon,
            polar_topo=args.polar_topo,
            polar_hi=args.polar_hi,
            curv_ev=args.curv_ev,
            curv_width=args.curv_width,
            topo_res=args.topo_res,
            group_ln=args.group_ln,
            specialist_prune=args.specialist_prune,
            use_gate=args.use_gate,
            do_prune=args.do_prune,
            prune_ratio=args.prune_ratio,
            loss_mode=args.loss_mode,
            label_smoothing=args.label_smoothing,
        )
        queue.append((args.custom_tag, custom_spec))

    q_total = max(len(queue), 1)
    for idx, (tag, spec) in enumerate(queue):
        _write_live_progress(
            args.out_dir,
            {
                "tag": tag,
                "preset_idx": idx,
                "preset_total": q_total,
                "ep": 0,
                "total_ep": int(spec.get("epochs", args.epochs)),
                "loss": 0.0,
                "val_macro": 0.0,
                "best_val_macro": 0.0,
                "s_f1": 0.0,
                "status": "starting",
            },
        )
        run_one_config(tag, spec, ds, lab_idx, dies_val, dies_test, args, device, preset_idx=idx, preset_total=q_total)

    if queue:
        last_tag, last_spec = queue[-1]
        _write_live_progress(
            args.out_dir,
            {
                "tag": last_tag,
                "preset_idx": q_total,
                "preset_total": q_total,
                "ep": int(last_spec.get("epochs", args.epochs)),
                "total_ep": int(last_spec.get("epochs", args.epochs)),
                "status": "done",
            },
        )

    refresh_reports(args.out_dir)


if __name__ == "__main__":
    main()
