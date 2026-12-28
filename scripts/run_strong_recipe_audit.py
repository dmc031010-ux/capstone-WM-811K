"""Table 1 Empirical Audit: Strong-recipe (60ep, warmcos, pow=0.35, rot+hflip) comparison on ResNet-18 & ResNet-18-L3.

Tests whether SSL/pretraining gains vanish or survive on larger standard backbones (2.8M resnet18_l3, 11.2M resnet18)
under the exact same strong supervised recipe where 0.13M wmr131k_rzp reaches 0.8708 Test Macro without SSL.

Records BOTH best-Val-epoch and final-epoch (ep=60) Val/Test metrics + Small(<1200)/Large(>=1200) stratification.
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
import torchvision.models as tv_models

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")

SSL_ROOT = r"F:\umm_export\umm_models\wafer_cache\ver3\runs"


def resolve_ckpt(arch: str, init: str, seed: int) -> tuple[str | None, str]:
    """Return (checkpoint_path_or_None, ckpt_note). Uses per-seed SSL ckpt when present, else seed0 ckpt."""
    if init in ("nossl", "imagenet"):
        return None, init
    if arch == "resnet18_l3":
        if init == "simclr":
            p = os.path.join(SSL_ROOT, "resnet18_l3", "p0.05", f"seed{seed}", "exp0_simclr_full_resnet18_l3_e50.pt")
            return p, f"per_seed_s{seed}"
        if init == "symtwin":
            p = os.path.join(SSL_ROOT, "resnet18_l3", "p0.05", f"seed{seed}", "d_m6_lin_sym_hn_resnet18_l3_e50.pt")
            return p, f"per_seed_s{seed}"
    elif arch == "resnet18":
        if init == "simclr":
            p = os.path.join(SSL_ROOT, "resnet18", "p0.05", "seed0", "simclr_e50.pt")
            return p, "shared_ssl_s0"
        if init == "k4":
            p = os.path.join(SSL_ROOT, "resnet18", "p0.05", "seed0", "k13_4_synth_hn_e50.pt")
            return p, "shared_ssl_s0"
        if init == "symtwin":
            p = os.path.join(SSL_ROOT, "resnet18", "p0.05", "seed0", "d_m6_lin_sym_hn_resnet18_e50.pt")
            return p, "shared_ssl_s0"
    raise ValueError(f"Unsupported (arch={arch}, init={init})")


def build_and_init(arch: str, init: str, seed: int, device: torch.device) -> tuple[nn.Module, str | None, str]:
    model = wm.build_model(arch, NUM_CLASSES, in_ch=1)
    ckpt_path, note = resolve_ckpt(arch, init, seed)
    if init == "imagenet":
        ref = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        sd = ref.state_dict()
        # Convert 3-ch conv1 -> 1-ch by summing RGB weights (standard grayscale transfer preserving activation scale)
        sd["conv1.weight"] = sd["conv1.weight"].sum(dim=1, keepdim=True)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        if arch == "resnet18_l3":
            sd = {k: v for k, v in sd.items() if not k.startswith("layer4.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"}, f"Unexpected missing keys for imagenet {arch}: {missing}"
        assert len(unexpected) == 0, f"Unexpected keys for imagenet {arch}: {unexpected}"
        print(f"[init:{arch}:{init}] loaded IMAGENET1K_V1 (missing={missing})", flush=True)
    elif ckpt_path is not None:
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(ckpt_path)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        if arch == "resnet18_l3":
            bb_sd = {k: v for k, v in bb_sd.items() if not k.startswith("layer4.")}
        missing, unexpected = model.load_state_dict(bb_sd, strict=False)
        assert set(missing) == {"fc.weight", "fc.bias"}, f"Unexpected missing keys for {ckpt_path}: {missing}"
        print(f"[init:{arch}:{init}] loaded {os.path.basename(ckpt_path)} ({note}, unexpected={len(unexpected)})", flush=True)
    return model.to(device), ckpt_path, note


@torch.no_grad()
def predict_probs_fast(model: nn.Module, ds: WM811K, indices: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(indices), batch_size):
        x = wm.to_input(ds.fetch(indices[i:i + batch_size], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def run_one(
    arch: str, init: str, seed: int, frac: float, epochs: int, ds: WM811K, dies: np.ndarray,
    out_root: str, ckpt_root: str, device: torch.device, overwrite: bool = False,
):
    out_dir = os.path.join(out_root, arch, f"p{frac:g}", f"seed{seed}")
    ckpt_dir = os.path.join(ckpt_root, arch, f"p{frac:g}", f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    tag = f"{arch}_{init}"
    metrics_path = os.path.join(out_dir, f"{tag}_metrics.json")
    best_path = os.path.join(ckpt_dir, f"{tag}_best.pt")
    if os.path.exists(metrics_path) and not overwrite:
        print(f"[skip] {metrics_path} exists", flush=True)
        return

    T.set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model, ckpt_path, ckpt_note = build_and_init(arch, init, seed, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== [{tag}] seed={seed} frac={frac} n_lab={len(lab)} params={n_params:,} ===", flush=True)

    # Exact same strong recipe as wmr131k_rzp (60ep, AdamW lr=1.5e-3, wd=3e-4, warmup=5, pow=0.35, rot+hflip)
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
            tot += float(loss.item())

        val_probs = predict_probs_fast(model, ds, ds.val, device)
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
    dies_val, dies_test = dies[ds.val], dies[ds.test]

    # Final-epoch (last) evaluation — zero Val selection bias
    last_val_probs = predict_probs_fast(model, ds, ds.val, device)
    last_test_probs = predict_probs_fast(model, ds, ds.test, device)
    last_val = T._stratify(ds.labels[ds.val], last_val_probs, dies_val)
    last_test = T._stratify(ds.labels[ds.test], last_test_probs, dies_test)

    # Best-Val-epoch evaluation — standard protocol
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    best_val_probs = predict_probs_fast(model, ds, ds.val, device)
    best_test_probs = predict_probs_fast(model, ds, ds.test, device)
    best_val = T._stratify(ds.labels[ds.val], best_val_probs, dies_val)
    best_test = T._stratify(ds.labels[ds.test], best_test_probs, dies_test)

    payload = {
        "tag": tag,
        "arch": arch,
        "init": init,
        "ckpt_path": ckpt_path,
        "ckpt_note": ckpt_note,
        "seed": seed,
        "frac": frac,
        "n_lab": len(lab),
        "params": n_params,
        "epochs": epochs,
        "best_epoch": best_ep,
        "train_sec": round(train_sec, 1),
        "val": best_val,
        "test": best_test,
        "val_last": last_val,
        "test_last": last_test,
    }
    with open(metrics_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    va, ta = best_val["all"], best_test["all"]
    vla, tla = last_val["all"], last_test["all"]
    print(
        f"[DONE {tag} s{seed}] {train_sec:.1f}s | Best Val={va['macro_f1']:.4f} Test={ta['macro_f1']:.4f} "
        f"(S={va['per_class_f1']['Scratch']:.4f}/{ta['per_class_f1']['Scratch']:.4f}) | "
        f"Last Val={vla['macro_f1']:.4f} Test={tla['macro_f1']:.4f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["resnet18_l3", "resnet18", "both"], default="both")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\strong_recipe_audit")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\strong_recipe_audit")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify_only", action="store_true")
    a = p.parse_args()

    plan = []
    if a.arch in ("resnet18_l3", "both"):
        for init in ("nossl", "imagenet", "simclr", "symtwin"):
            plan.append(("resnet18_l3", init))
    if a.arch in ("resnet18", "both"):
        for init in ("nossl", "imagenet", "simclr", "k4", "symtwin"):
            plan.append(("resnet18", init))

    if a.verify_only:
        dev = torch.device("cpu")
        for arch, init in plan:
            for s in a.seeds:
                m, ck, note = build_and_init(arch, init, s, dev)
                x = torch.zeros(2, 1, 96, 96)
                out = m(x)
                assert out.shape == (2, NUM_CLASSES)
        print(f"ALL {len(plan) * len(a.seeds)} MODEL/CKPT LOADS VERIFIED ON CPU!")
        return

    device = torch.device(a.device)
    dies = np.load(T.DEFAULT_DIES)[:, 2]
    ds = WM811K(a.cache, size=96, split_seed=0)
    for arch, init in plan:
        for seed in a.seeds:
            run_one(arch, init, seed, a.frac, a.epochs, ds, dies, a.out, a.ckpt_dir, device, overwrite=a.overwrite)


if __name__ == "__main__":
    main()
