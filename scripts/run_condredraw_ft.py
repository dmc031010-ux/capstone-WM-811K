"""Conditional die redraw: label-preserving augmentation from a blind-spot die model.

Prereg: research_notes/2026-12-30_creative_methods/conditional_redraw_prereg.md
Arms differ only in the probability used to redraw a random subset of native dies:
  base  : no redraw
  indep : wafer's own ring-wise fail rate (no neighbourhood information)
  cond  : p(die fails | neighbourhood) from the frozen C4BlindspotNet (unlabeled wafers only)
Validation only. Test is evaluated solely with --eval_test, after the gate passes.
"""
import argparse
import gzip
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
from run_spwnet_bench import compute_metrics, predict_probs
from scripts.run_blindspot_decompose import C4BlindspotNet
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit
from wafer.engine import BalancedSampler, set_seed

ARMS = ("base", "indep", "cond")
S, N = CLASSES.index("Scratch"), CLASSES.index("none")


class LabeledDS(WM811K):
    """WM811K splits by global index, holding only the labeled wafers in RAM."""

    def __init__(self, d):
        self.size = 96
        self.labels = np.load(os.path.join(d, "wm811k_labels.npy"))
        self.shapes = np.load(os.path.join(d, "wm811k_shapes_dies.npy"))
        lab = np.nonzero(self.labels >= 0)[0]
        with gzip.open(os.path.join(d, "packed_labeled_172950.bin.gz"), "rb") as fh:
            self.packed = np.frombuffer(fh.read(), dtype=np.uint8).reshape(len(lab), 96, 24)
        self.pos = np.full(len(self.labels), -1, np.int64)
        self.pos[lab] = np.arange(len(lab))
        self.train, self.val, self.test = self._split(0)

    def fetch(self, idx, device):
        p = self.pos[np.asarray(idx)]
        assert (p >= 0).all()
        return unpack2bit(torch.from_numpy(self.packed[p]).to(device))


class Redraw:
    def __init__(self, ds, bs_ckpt, device, rho_max):
        ck = torch.load(bs_ckpt, map_location="cpu", weights_only=True)
        self.net = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 1))
        self.net.load_state_dict(ck["state_dict"], strict=True)
        self.net.to(device).eval()
        self.ds, self.device, self.rho_max = ds, device, rho_max

    def die_ids(self, idx):
        """Native die id per pixel, same nearest sampling positions as wafer.data._resize_nearest."""
        hw = torch.from_numpy(self.ds.shapes[np.asarray(idx), :2].astype(np.int64)).to(self.device)
        c = torch.arange(96, device=self.device, dtype=torch.float64) + 0.5
        r = (c[None] * hw[:, :1] / 96).long()
        q = (c[None] * hw[:, 1:] / 96).long()
        return (r[:, :, None] * hw[:, 1, None, None] + q[:, None, :]).flatten(1), int(hw.prod(1).max())

    @torch.no_grad()
    def __call__(self, x, idx, arm, gen, rho=None):
        if arm == "base":
            return x
        b = len(x)
        valid = (x > 0.5).float()
        if arm == "cond":
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
                delta, logit_bg, _, _, _ = self.net(x)
            p = torch.sigmoid(logit_bg.float() + delta.float()).flatten(1)
        else:
            p = self.net._compute_baseline_pbg(valid, (x > 1.5).float()).flatten(1)
        ids, n = self.die_ids(idx)
        cnt = torch.zeros(b, n, device=self.device).scatter_add_(1, ids, torch.ones_like(p))
        p_die = torch.zeros(b, n, device=self.device).scatter_add_(1, ids, p) / cnt.clamp_min(1)
        r = torch.rand(b, 1, device=self.device, generator=gen) * self.rho_max if rho is None else rho
        pick = torch.rand(b, n, device=self.device, generator=gen) < r
        fail = torch.rand(b, n, device=self.device, generator=gen) < p_die
        pick, fail = pick.gather(1, ids).view_as(x), fail.gather(1, ids).view_as(x)
        return torch.where(pick & (valid > 0.5), 1.0 + fail.float(), x)


def build(enc, device):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    miss, unexp = m.load_state_dict(torch.load(enc, map_location="cpu", weights_only=True), strict=False)
    print(f"  encoder missing={miss} unexpected={unexp}", flush=True)
    assert not unexp and all("fc" in k or "head" in k or "classifier" in k for k in miss), "encoder did not load"
    return m.to(device)


def smoke(ds, rd, enc, device):
    lab = ds.labeled_subset(0.05, 0)
    idx = np.concatenate([lab[ds.labels[lab] == c][:6] for c in range(NUM_CLASSES)])
    x = ds.fetch(idx, device)
    ids, n = rd.die_ids(idx)
    f = x.flatten(1)
    mx = torch.zeros(len(x), n, device=device).scatter_reduce_(1, ids, f, "amax", include_self=False)
    mn = torch.zeros(len(x), n, device=device).scatter_reduce_(1, ids, f, "amin", include_self=False)
    assert torch.equal(mx, mn), "die ids do not match the pixel grid"
    for arm in ARMS:
        g = torch.Generator(device=device).manual_seed(0)
        z = rd(x, idx, arm, g)
        assert torch.equal(z > 0, x > 0) and set(z.unique().tolist()) <= {0.0, 1.0, 2.0}
        fr = lambda t: ((t == 2).sum((1, 2, 3)) / (t > 0).sum((1, 2, 3))).mean().item()
        print(f"  {arm}: changed px={(z != x).float().mean():.4f} fail rate {fr(x):.3f}->{fr(z):.3f}")
    m = build(enc, device)
    loss = nn.functional.cross_entropy(m(wm.to_input(z)), torch.from_numpy(ds.labels[idx]).to(device).long())
    loss.backward()
    gn = max(p.grad.abs().max().item() for p in m.parameters() if p.grad is not None)
    assert torch.isfinite(loss) and gn > 0
    print(f"SMOKE OK loss={loss.item():.4f} grad={gn:.4f}", flush=True)


def label_shift(ds, rd, model, device):
    """Diagnostic: share of correctly classified Val defects whose prediction changes at rho=0.3."""
    out = {}
    idx = ds.val[ds.labels[ds.val] != N]
    y = ds.labels[idx]
    model.eval()
    for arm in ARMS:
        g = torch.Generator(device=device).manual_seed(1)
        pr = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                j = idx[i:i + 256]
                pr.append(model(wm.to_input(rd(ds.fetch(j, device), j, arm, g, rho=0.3))).argmax(1).cpu().numpy())
        pr = np.concatenate(pr)
        if arm == "base":
            ok = pr == y
        else:
            out[arm] = {CLASSES[c]: round(float((pr != y)[ok & (y == c)].mean()), 4) for c in range(N)}
    return out


def run(a, ds, rd, arm, seed, k, device):
    out = os.path.join(a.out, f"seed{seed}_k{k}")
    os.makedirs(out, exist_ok=True)
    mj = os.path.join(out, f"{arm}_metrics.json")
    if os.path.exists(mj):
        print(f"[skip] {mj}", flush=True)
        return
    rs, t0 = seed + 1000 * k, time.time()
    lab = ds.labeled_subset(0.05, seed)
    set_seed(rs)
    model = build(os.path.join(a.data_dir, f"enc_s{seed}.pt"), device)
    steps = math.ceil(len(lab) / 256)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, a.epochs * steps, 5 * steps)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    sampler = BalancedSampler(ds.labels[lab], rs, power=0.35)
    gen = torch.Generator(device=device).manual_seed(rs + 7)  # leaves the rotate/flip stream untouched
    best, best_ep, pt = -1.0, 0, os.path.join(out, f"{arm}_best.pt")
    for ep in range(1, a.epochs + 1):
        model.train()
        for _ in range(steps):
            idx = lab[sampler(256)]
            y = torch.from_numpy(ds.labels[idx]).to(device).long()
            with torch.no_grad():
                x = wm.to_input(A.hflip(A.rotate(rd(ds.fetch(idx, device), idx, arm, gen))))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = nn.functional.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                sched.step()
        v = compute_metrics(ds.labels[ds.val], predict_probs(model, ds, ds.val, device))
        if v["macro_f1"] > best:
            best, best_ep = v["macro_f1"], ep
            torch.save(model.state_dict(), pt)
    model.load_state_dict(torch.load(pt, map_location=device, weights_only=True))
    res = dict(arm=arm, seed=seed, k=k, best_ep=best_ep, rho_max=a.rho_max,
               val=T._stratify(ds.labels[ds.val], predict_probs(model, ds, ds.val, device), ds.shapes[ds.val, 2]))
    if arm == "base":
        res["label_shift_rho0.3"] = label_shift(ds, rd, model, device)
    res["sec"] = round(time.time() - t0, 1)
    with open(mj, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    c = res["val"]["all"]
    print(f"[{arm} s{seed} k{k}] val={c['macro_f1']:.4f}@{best_ep} S={c['per_class_f1']['Scratch']:.4f} "
          f"S->n={c['confusion'][S][N]} n->S={c['confusion'][N][S]} {res['sec']}s", flush=True)


def summary(a):
    M = {arm: np.array([[(lambda c: (c["macro_f1"], c["per_class_f1"]["Scratch"], c["confusion"][S][N], c["confusion"][N][S]))(
        json.load(open(os.path.join(a.out, f"seed{s}_k{k}", f"{arm}_metrics.json")))["val"]["all"])
        for k in range(a.inits)] for s in range(3)]) for arm in ARMS}
    for arm in ARMS:
        print(arm, "macro/S/S->n/n->S", M[arm].mean((0, 1)).round(4).tolist(), "per seed", M[arm][..., 0].mean(1).round(4).tolist())
    d = (M["cond"] - M["base"])[..., 0].mean(1)
    di = (M["cond"] - M["indep"])[..., 0].mean()
    ds_ = (M["cond"] - M["base"])[..., 1].mean()
    ok = d.mean() >= 0.005 and (d > 0).all() and di >= 0.003 and ds_ >= 0
    print(f"cond-base={d.mean():+.4f} per seed={d.round(4).tolist()} cond-indep={di:+.4f} scratch={ds_:+.4f} GATE={'PASS' if ok else 'FAIL'}")


def eval_test(a, ds, device):
    for s in range(3):
        for k in range(a.inits):
            for arm in ARMS:
                m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
                b = os.path.join(a.out, f"seed{s}_k{k}", arm)
                m.load_state_dict(torch.load(b + "_best.pt", map_location=device, weights_only=True))
                t = T._stratify(ds.labels[ds.test], predict_probs(m, ds, ds.test, device), ds.shapes[ds.test, 2])
                json.dump(t, open(b + "_test.json", "w"), indent=1)
                print(arm, s, k, "test", round(t["all"]["macro_f1"], 4), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--inits", type=int, default=2)
    p.add_argument("--rho_max", type=float, default=0.3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--eval_test", action="store_true")
    a = p.parse_args()
    device = torch.device(a.device)
    ds = LabeledDS(a.data_dir)
    rd = Redraw(ds, os.path.join(a.data_dir, "blindspot.pt"), device, a.rho_max)
    if a.smoke:
        return smoke(ds, rd, os.path.join(a.data_dir, "enc_s0.pt"), device)
    if a.eval_test:
        return eval_test(a, ds, device)
    for k in range(a.inits):
        for s in range(3):
            for arm in ARMS:
                run(a, ds, rd, arm, s, k, device)
    summary(a)


if __name__ == "__main__":
    main()
