"""Step 1: 5 %-label fine-tuning where half of the Donut / Random / Near-full samples are swapped for extra wafers.
Prereg: 사전등록.md. Same recipe as scripts/run_condredraw_ft.py; arms differ only in the swapped images."""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import CACHE, CLASSES, DS, NUM_CLASSES, ROOT, Maker, peak_gb
import run_spwnet_v2_tournament as T
from run_spwnet_bench import compute_metrics, predict_probs
from wafer import augment as A
from wafer import models as wm
from wafer.engine import BalancedSampler, set_seed

ARMS = ("base", "copy", "move")
USE = [CLASSES.index(c) for c in ("Donut", "Random", "Near-full")]
OUT = ROOT + "/results/name_moves"
P = 0.5


def build(seed, dev):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    ck = torch.load(f"{CACHE}ver3/runs/wmr131k_rzp/p0.05/seed{seed}/diegrid_similar_die_wmr131k_rzp_e50.pt", map_location="cpu", weights_only=True)
    ck = next((ck[k] for k in ("enc", "model", "state_dict", "encoder") if k in ck and isinstance(ck[k], dict)), ck)
    miss, unexp = m.load_state_dict({k: v for k, v in ck.items() if not k.startswith("fc.")}, strict=False)
    assert set(miss) == {"fc.weight", "fc.bias"} and not unexp, (miss, unexp)
    return m.to(dev)


def swap(x, y, mk, arm):
    for c in USE:
        j = torch.nonzero((y == c) & (torch.rand(len(y), device=y.device) < P))[:, 0]
        if arm != "base" and len(j):
            x[j, 0] = mk(arm, c, len(j))
    return x


def run(ds, arm, seed, k, epochs, dev):
    out = f"{OUT}/seed{seed}_k{k}"
    os.makedirs(out, exist_ok=True)
    mj, pt = f"{out}/{arm}_metrics.json", f"{out}/{arm}_best.pt"
    if os.path.exists(mj):
        return print("[skip]", mj, flush=True)
    rs, t0 = seed + 1000 * k, time.time()
    lab = ds.labeled_subset(0.05, seed)
    set_seed(rs)
    model, mk = build(seed, dev), Maker(ds, lab, dev)
    steps = math.ceil(len(lab) / 256)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, epochs * steps, 5 * steps)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    sampler = BalancedSampler(ds.labels[lab], rs, power=0.35)
    best, best_ep = -1.0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps):
            idx = lab[sampler(256)]
            y = torch.from_numpy(ds.labels[idx]).to(dev).long()
            with torch.no_grad():
                x = wm.to_input(A.hflip(A.rotate(swap(ds.fetch(idx, dev), y, mk, arm))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                sched.step()
        if ep <= epochs // 3:
            continue
        v = compute_metrics(ds.labels[ds.val], predict_probs(model, ds, ds.val, dev))["macro_f1"]
        if v > best:
            best, best_ep = v, ep
            torch.save(model.state_dict(), pt)
    model.load_state_dict(torch.load(pt, map_location=dev, weights_only=True))
    res = dict(arm=arm, seed=seed, k=k, best_ep=best_ep)
    for name, idx in (("val", ds.val), ("hidden", ds.hidden(seed))):
        res[name] = T._stratify(ds.labels[idx], predict_probs(model, ds, idx, dev), ds.shapes[idx, 2])
    res["sec"], res["peak_gb"] = round(time.time() - t0, 1), peak_gb()
    json.dump(res, open(mj, "w", encoding="utf-8"), indent=1)
    h = res["hidden"]["all"]
    print(f"[{arm} s{seed} k{k}] val={best:.4f}@{best_ep} hidden={h['macro_f1']:.4f} " + " ".join(
        f"{c}={h['per_class_f1'][c]:.3f}" for c in ("Donut", "Random", "Near-full", "Scratch")) + f" {res['sec']}s peak {res['peak_gb'][0]:.2f} GB", flush=True)


def smoke(ds):
    dev = torch.device("cpu")
    lab = ds.labeled_subset(0.05, 0)
    idx = np.concatenate([lab[ds.labels[lab] == c][:4] for c in range(NUM_CLASSES)])
    y = torch.from_numpy(ds.labels[idx]).long()
    torch.manual_seed(0)
    mk, x0 = Maker(ds, lab, dev), ds.fetch(idx, dev)
    for arm in ARMS:
        x = swap(x0.clone(), y, mk, arm)
        ch = (x != x0).flatten(1).any(1)
        assert set(x.unique().tolist()) <= {0.0, 1.0, 2.0} and not ch[~torch.isin(y, torch.tensor(USE))].any()
        assert (arm == "base") == (not ch.any())
        m = build(0, dev)
        loss = nn.functional.cross_entropy(m(wm.to_input(A.hflip(A.rotate(x)))), y)
        loss.backward()
        g = min(p.grad.abs().max().item() for p in m.parameters())
        assert torch.isfinite(loss) and g > 0
        print(f"SMOKE {arm}: x {tuple(x.shape)} swapped {int(ch.sum())} loss {loss.item():.3f} smallest max|grad| {g:.2e}")


def futile_ok(k):
    f = lambda s, arm: json.load(open(f"{OUT}/seed{s}_k0/{arm}_metrics.json"))["hidden"]["all"]["macro_f1"]
    d = np.mean([f(s, "move") - f(s, "copy") for s in range(3)])
    print(f"[interim] move - copy after init 0: {d:+.4f} -> {'continue' if d > 0 else 'STOP, discard'}", flush=True)
    return d > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--inits", type=int, nargs="+", default=[0, 1])
    p.add_argument("--arms", nargs="+", default=ARMS)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    OUT = a.out
    ds = DS()
    if a.smoke:
        smoke(ds)
    else:
        for k in a.inits:
            if k and not futile_ok(k):
                break
            for s in a.seeds:
                for arm in a.arms:
                    run(ds, arm, s, k, a.epochs, torch.device("cuda"))
