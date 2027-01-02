"""Unified Gate 1 & Gate 2 Evaluator for LotFact-SSL (mmap-safe, low RAM).

Evaluates a pretrained encoder checkpoint on:
  1. y5_s0 frozen linear probe (ceiling 9-class Macro F1, per-class F1, K=10/20/30 cold-start)
  2. Strong-recipe 5% FT (60ep, exact parity with run_strong_recipe_audit.py) + optional 1% FT
  3. Optional weak ver3_ft (90ep, exact parity with scripts/eval_ver3_ft.py: AdamW lr=1e-3, wd=3e-4, pow=0.0, rotate only)
  4. Empty-wafer false-positive rate b0 (5,000 unlabeled wafers with fr == 0)
  5. Small (<1200 dies) vs Large (>=1200 dies) stratification EXCLUDING absent classes from Macro F1!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "4"
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
for _p in (ROOT, PEAKMEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wafer import augment as A
from wafer.data import CLASSES, NUM_CLASSES, unpack2bit
from wafer.engine import BalancedSampler, set_seed
from wafer.models import build_model, to_input

try:
    from peakmem import cap, peak
except Exception:
    def cap(_gb):
        return None
    def peak():
        return (0.0, 0.0)

CACHE = r"F:\umm_export\umm_models\wafer_cache"
DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
FAIL_RATIO = r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy"
Y5_DIR = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\a199de6b93e9ff9ec5f0b0b7a8aa726b\unl"
DEFAULT_OUT = os.path.join(ROOT, "results", "lotfact_ssl")
DEFAULT_CKPT_DIR = os.path.join(CACHE, "lotfact_ssl")

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


class MmapWM811K:
    def __init__(self, cache=CACHE, size=96, split_seed=0):
        self.size = size
        self.packed = np.load(os.path.join(cache, f"wm811k_{size}_packed.npy"), mmap_mode="r")
        self.labels = np.load(os.path.join(cache, "wm811k_labels.npy"))
        self.unlabeled = np.nonzero(self.labels < 0)[0]
        self.train, self.val, self.test = self._split(split_seed)

    def _split(self, seed):
        rng = np.random.default_rng(seed)
        tr, va, te = [], [], []
        for c in range(NUM_CLASSES):
            idx = rng.permutation(np.nonzero(self.labels == c)[0])
            n_tr = int(round(0.8 * len(idx)))
            n_va = int(round(0.1 * len(idx)))
            tr.append(idx[:n_tr])
            va.append(idx[n_tr:n_tr + n_va])
            te.append(idx[n_tr + n_va:])
        return np.concatenate(tr), np.concatenate(va), np.concatenate(te)

    def labeled_subset(self, frac, seed=0):
        if frac >= 1.0:
            return self.train
        rng = np.random.default_rng(seed)
        out = []
        for c in range(NUM_CLASSES):
            idx = rng.permutation(self.train[self.labels[self.train] == c])
            out.append(idx[:max(1, int(round(frac * len(idx))))])
        return np.concatenate(out)

    def fetch(self, idx, device):
        arr = np.array(self.packed[idx], copy=True)
        return unpack2bit(torch.from_numpy(arr).to(device))


def compute_metrics_clean(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute Macro F1 over PRESENT classes only (excludes absent classes like Near-full on Large split)."""
    preds = probs.argmax(axis=1)
    present = np.unique(y_true)
    per_f1 = f1_score(y_true, preds, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    macro_present = float(per_f1[present].mean())
    macro_all9 = float(per_f1.mean())
    cm = confusion_matrix(y_true, preds, labels=list(range(NUM_CLASSES)))
    return {
        "macro_f1": macro_present,
        "macro_f1_all9": macro_all9,
        "n_present_classes": int(len(present)),
        "per_class_f1": {CLASSES[c]: round(float(per_f1[c]), 4) for c in range(NUM_CLASSES)},
        "scratch_f1": float(per_f1[SCRATCH_IDX]),
        "s_to_none": int(cm[SCRATCH_IDX, NONE_IDX]),
        "none_to_s": int(cm[NONE_IDX, SCRATCH_IDX]),
        "confusion": cm.tolist(),
    }


def stratify_metrics(y_true: np.ndarray, probs: np.ndarray, dies_split: np.ndarray) -> dict:
    res = {"all": compute_metrics_clean(y_true, probs)}
    for tag, mask in (("small_lt1200", dies_split < 1200), ("large_ge1200", dies_split >= 1200)):
        m = compute_metrics_clean(y_true[mask], probs[mask])
        res[tag] = {
            "n": int(mask.sum()),
            "n_present_classes": m["n_present_classes"],
            "macro_f1": m["macro_f1"],
            "scratch_f1": m["scratch_f1"],
            "s_to_none": m["s_to_none"],
            "none_to_s": m["none_to_s"],
        }
    return res


def load_encoder(arch: str, ckpt_path: str | None, device: torch.device) -> nn.Module:
    m = build_model(arch, NUM_CLASSES, in_ch=1)
    if ckpt_path is not None:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        bb_sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        res = m.load_state_dict(bb_sd, strict=False)
        print(f"  [load] {os.path.basename(ckpt_path)}: missing={res.missing_keys} unexpected={res.unexpected_keys}", flush=True)
        assert set(res.missing_keys) == {"fc.weight", "fc.bias"} and not res.unexpected_keys, (res.missing_keys, res.unexpected_keys)
    return m.to(device)


@torch.no_grad()
def extract_features(model: nn.Module, arch: str, packed_mmap, indices: np.ndarray, device: torch.device, bs: int = 256) -> np.ndarray:
    model.eval()
    chunks = []
    use_amp = (device.type == "cuda")
    for st in range(0, len(indices), bs):
        ix = indices[st:st + bs]
        x = to_input(unpack2bit(torch.from_numpy(np.array(packed_mmap[ix], copy=True)).to(device)))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if arch == "wmr131k_rzp":
                feat, _, _ = model.encode_with_spatial(x)
            else:
                t = model.maxpool(model.relu(model.bn1(model.conv1(x))))
                t = model.layer1(t)
                t = model.layer2(t)
                t = model.layer3(t)
                t = model.layer4(t)
                feat = torch.flatten(model.avgpool(t), 1)
        chunks.append(feat.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def run_y5_probe(arch: str, ckpt_path: str | None, seed: int, ds: MmapWM811K, device: torch.device) -> dict:
    z_path = os.path.join(Y5_DIR, f"y5_s{seed}.npz")
    if not os.path.exists(z_path):
        print(f"[y5] skipped: {z_path} not found", flush=True)
        return {}
    z = np.load(z_path)
    iu, ie = z["Ui"], z["Ei"]
    u, e = ds.labels[iu], ds.labels[ie]
    b = np.load(os.path.join(Y5_DIR, "y5_blob.npy"))
    N = len(u)
    i_top = np.flatnonzero((b + np.random.default_rng(0).random(N) * 0.5).argsort().argsort() / N >= 0.8)
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.0)

    model = load_encoder(arch, ckpt_path, device)
    U = extract_features(model, arch, ds.packed, iu, device)
    E = extract_features(model, arch, ds.packed, ie, device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mu, sd = U.mean(0), U.std(0) + 1e-6
    U = ((U - mu) / sd).astype(np.float32)
    E = ((E - mu) / sd).astype(np.float32)

    def metrics(pred):
        c = np.zeros((9, 9))
        np.add.at(c, (e, pred), w)
        f = 2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)
        return float(100.0 * f.mean()), float(100.0 * f[6]), {CLASSES[k]: round(float(100.0 * f[k]), 2) for k in range(9)}

    def lin_pred(t):
        return LogisticRegression(C=1.0, max_iter=100).fit(U, t).predict(E)

    cmac, cscr, cpc = metrics(lin_pred(u))
    res = {"ceiling_macro": cmac, "ceiling_scr": cscr, "ceiling_per_class": cpc}
    for K in (10, 20, 30):
        vals = []
        for r in range(6):
            km = KMeans(K, n_init=1, random_state=100 * seed + r, max_iter=40).fit(U[i_top])
            med = km.transform(U[i_top]).argmin(0)
            t = np.full(N, 8)
            t[i_top] = u[i_top[med]][km.labels_]
            mac, scr, _ = metrics(lin_pred(t))
            vals.append([mac, scr])
        res[f"K{K}"] = {
            "mean_macro": float(np.mean([v[0] for v in vals])),
            "mean_scr": float(np.mean([v[1] for v in vals])),
        }
    print(
        f"[y5_s{seed}] ceiling={cmac:.2f} (Scr={cscr:.2f}) | "
        f"K10={res['K10']['mean_macro']:.2f} K20={res['K20']['mean_macro']:.2f} K30={res['K30']['mean_macro']:.2f}",
        flush=True,
    )
    print(f"         per_class={cpc}", flush=True)
    return res


@torch.no_grad()
def predict_probs(model: nn.Module, ds: MmapWM811K, indices: np.ndarray, device: torch.device, bs: int = 512) -> np.ndarray:
    model.eval()
    probs = []
    use_amp = (device.type == "cuda")
    for st in range(0, len(indices), bs):
        x = to_input(ds.fetch(indices[st:st + bs], device))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


@torch.no_grad()
def eval_b0(model: nn.Module, ds: MmapWM811K, empty_idx: np.ndarray, device: torch.device) -> float:
    probs = predict_probs(model, ds, empty_idx, device)
    preds = probs.argmax(axis=1)
    return float(100.0 * (preds != NONE_IDX).mean())


def make_warmcos_sched(opt, total_steps: int, warmup_steps: int):
    def lr_lam(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)


def run_finetune(
    name: str,
    arch: str,
    ckpt_path: str | None,
    seed: int,
    frac: float,
    recipe: str,
    ds: MmapWM811K,
    dies: np.ndarray,
    empty_idx: np.ndarray,
    save_path: str,
    device: torch.device,
) -> dict:
    set_seed(seed)
    lab = ds.labeled_subset(frac, seed=seed)
    model = load_encoder(arch, ckpt_path, device)
    use_amp = (device.type == "cuda")
    batch_size = 256
    steps = math.ceil(len(lab) / batch_size)

    if recipe == "strong":
        epochs, lr, wd, warmup_ep, pow_s, do_hflip = 60, 1.5e-3, 3e-4, 5, 0.35, True
    elif recipe == "ver3_ft":
        epochs, lr, wd, warmup_ep, pow_s, do_hflip = 90, 1e-3, 3e-4, 0, 0.0, False
    else:
        raise ValueError(recipe)

    sampler = BalancedSampler(ds.labels[lab], seed, power=pow_s)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = make_warmcos_sched(opt, epochs * steps, warmup_ep * steps) if warmup_ep > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t0 = time.time()
    best_val = -1.0
    best_ep = 0
    print(f"\n=== [FT:{name}] arch={arch} recipe={recipe} frac={frac} n_lab={len(lab)} ep={epochs} ===", flush=True)

    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for _ in range(steps):
            idx = lab[sampler(batch_size)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x_raw = ds.fetch(idx, device)
                x = A.hflip(A.rotate(x_raw)) if do_hflip else A.weak(x_raw, "rotate")
                x = to_input(x)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x).float()
                loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite FT loss at ep={ep}: {loss.item()}")
            scaler.scale(loss).backward()
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if sched is not None and scaler.get_scale() >= scale_before:
                sched.step()
            tot += float(loss.item())

        vp = predict_probs(model, ds, ds.val, device)
        vm = compute_metrics_clean(ds.labels[ds.val], vp)
        if vm["macro_f1"] > best_val:
            best_val = vm["macro_f1"]
            best_ep = ep
            torch.save(model.state_dict(), save_path)
        if ep % 15 == 0 or ep == epochs:
            print(
                f"  ep={ep:02d}/{epochs} loss={tot/steps:.4f} val={vm['macro_f1']:.4f} "
                f"best={best_val:.4f}(e{best_ep}) S={vm['scratch_f1']:.4f} "
                f"S->n={vm['s_to_none']} n->S={vm['none_to_s']}",
                flush=True,
            )

    last_val = stratify_metrics(ds.labels[ds.val], predict_probs(model, ds, ds.val, device), dies[ds.val])
    last_test = stratify_metrics(ds.labels[ds.test], predict_probs(model, ds, ds.test, device), dies[ds.test])
    b0_last = eval_b0(model, ds, empty_idx, device)

    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    best_val_m = stratify_metrics(ds.labels[ds.val], predict_probs(model, ds, ds.val, device), dies[ds.val])
    best_test_m = stratify_metrics(ds.labels[ds.test], predict_probs(model, ds, ds.test, device), dies[ds.test])
    b0_best = eval_b0(model, ds, empty_idx, device)

    va, ta = best_val_m["all"], best_test_m["all"]
    print(
        f"[DONE {name}] {time.time()-t0:.1f}s | Best(e{best_ep}) Val={va['macro_f1']:.4f} (S={va['scratch_f1']:.4f}, "
        f"S->n={va['s_to_none']}, n->S={va['none_to_s']}) Test={ta['macro_f1']:.4f} (S={ta['scratch_f1']:.4f}, "
        f"S->n={ta['s_to_none']}, n->S={ta['none_to_s']}) b0={b0_best:.2f}% | "
        f"Last Val={last_val['all']['macro_f1']:.4f} Test={last_test['all']['macro_f1']:.4f} b0={b0_last:.2f}%",
        flush=True,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "name": name,
        "recipe": recipe,
        "frac": frac,
        "n_lab": int(len(lab)),
        "epochs": epochs,
        "best_epoch": best_ep,
        "train_sec": round(time.time() - t0, 1),
        "b0_best_pct": round(b0_best, 3),
        "b0_last_pct": round(b0_last, 3),
        "val": best_val_m,
        "test": best_test_m,
        "val_last": last_val,
        "test_last": last_test,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["wmr131k_rzp", "resnet18"], required=True)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--also_1pct", action="store_true")
    p.add_argument("--also_weak_ft", action="store_true")
    p.add_argument("--only_weak_ft", action="store_true")
    p.add_argument("--skip_y5", action="store_true")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--ckpt_dir", default=DEFAULT_CKPT_DIR)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ram_cap_gb", type=float, default=3.5)
    args = p.parse_args()

    if args.ram_cap_gb > 0:
        cap(args.ram_cap_gb)
    dev = torch.device(args.device)
    ds = MmapWM811K(CACHE, size=96, split_seed=0)
    dies = np.load(DIES)[:, 2]
    fr = np.load(FAIL_RATIO)
    empty_all = ds.unlabeled[fr[ds.unlabeled] == 0]
    rng = np.random.default_rng(0)
    empty_idx = np.sort(rng.choice(empty_all, size=min(5000, len(empty_all)), replace=False))
    print(f"[eval] empty fr==0 sample: {len(empty_idx)} / {len(empty_all)}", flush=True)

    tag = args.tag or f"lotfact_{args.arch}_s{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    report = {
        "tag": tag,
        "arch": args.arch,
        "ckpt": args.ckpt,
        "seed": args.seed,
        "y5": None,
        "ft": {},
    }
    if not args.skip_y5:
        report["y5"] = run_y5_probe(args.arch, args.ckpt, args.seed, ds, dev)

    if args.only_weak_ft:
        ft_plan = [("ver3ft_p0.05", 0.05, "ver3_ft")]
    else:
        ft_plan = [("strong_p0.05", 0.05, "strong")]
        if args.also_1pct:
            ft_plan.append(("strong_p0.01", 0.01, "strong"))
        if args.also_weak_ft:
            ft_plan.append(("ver3ft_p0.05", 0.05, "ver3_ft"))

    for key, frac, recipe in ft_plan:
        save_p = os.path.join(args.ckpt_dir, f"{tag}_{key}_best.pt")
        report["ft"][key] = run_finetune(
            f"{tag}_{key}", args.arch, args.ckpt, args.seed, frac, recipe, ds, dies, empty_idx, save_p, dev
        )

    out_path = os.path.join(args.out_dir, f"{tag}_eval.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[eval] saved -> {out_path} | peakRAM={peak()[0]:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
