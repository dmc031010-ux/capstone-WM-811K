"""Case-control training: a labeled defect wafer is compared with an unlabeled wafer of the same product.

Prereg: research_notes/2026-12-30_creative_methods/case_control_prereg.md
Arms share the recipe and the labeled sampling; only the extra term differs:
  base    : cross-entropy on the labeled batch
  match   : + -log p(y|x0)/(p(y|x0)+p(y|x1)), x1 = unlabeled wafer of the same product as x0
  unmatch : same term, x1 drawn from the whole unlabeled pool
  asnone  : same x1 as match, trained as hard `none`
The gate uses the dev half of the official test set; --final opens the other half.
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from run_spwnet_bench import compute_metrics, predict_probs
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, unpack2bit
from wafer.engine import BalancedSampler, set_seed

ARMS = ("base", "match", "unmatch", "asnone")
S, N = CLASSES.index("Scratch"), CLASSES.index("none")


def load_packed(path, device):
    with gzip.open(path, "rb") as fh:
        return torch.from_numpy(np.frombuffer(fh.read(), dtype=np.uint8).copy().reshape(-1, 96, 24)).to(device)


class Data:
    """Packed labeled wafers and a sample of unlabeled wafers, both kept on the device."""

    def __init__(self, d, split, device):
        self.labels = np.load(os.path.join(d, "wm811k_labels.npy"))
        self.shapes = np.load(os.path.join(d, "wm811k_shapes_dies.npy"))
        self.pid = np.unique(self.shapes, axis=0, return_inverse=True)[1].reshape(-1)
        self.pos = np.full(len(self.labels), -1, np.int64)
        lab = np.nonzero(self.labels >= 0)[0]
        self.pos[lab] = np.arange(len(lab))
        self.packed = load_packed(os.path.join(d, "packed_labeled_172950.bin.gz"), device)
        self.u_packed = load_packed(os.path.join(d, "packed_unlab.bin.gz"), device)
        u = np.load(os.path.join(d, "unlab_index.npz"))
        assert len(self.packed) == len(lab) and len(self.u_packed) == len(u["all"])
        assert (self.labels[u["all"]] < 0).all()
        same = u["same"][np.argsort(self.pid[u["same"]], kind="stable")]  # grouped by product
        self.same_rows, self.any_rows = np.searchsorted(u["all"], same), np.searchsorted(u["all"], u["any"])
        self.same_pid = self.pid[same]
        self.cnt = np.bincount(self.same_pid, minlength=self.pid.max() + 1)
        self.start = np.cumsum(self.cnt) - self.cnt
        self.split = {k: np.load(os.path.join(d, "splits", f"{split}_{k}.npy"))
                      for k in ("va", "te", "lab_s0", "lab_s1", "lab_s2")}

    def fetch(self, idx, device):
        p = self.pos[np.asarray(idx)]
        assert (p >= 0).all()
        return unpack2bit(self.packed[torch.from_numpy(p).to(device)])

    def control_rows(self, cases, arm, rng):
        r = rng.random(len(cases))
        if arm == "unmatch":
            return self.any_rows[(r * len(self.any_rows)).astype(np.int64)]
        p = self.pid[cases]
        return self.same_rows[self.start[p] + (r * self.cnt[p]).astype(np.int64)]

    def fetch_u(self, rows):
        return unpack2bit(self.u_packed[torch.from_numpy(rows).to(self.u_packed.device)])


def build(enc, device):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    miss, unexp = m.load_state_dict(torch.load(enc, map_location="cpu", weights_only=True), strict=False)
    assert not unexp and sorted(miss) == ["fc.bias", "fc.weight"], (miss, unexp)
    return m.to(device)


def extra_loss(z, y, case, arm):
    """z: logits of [labeled batch, controls]; case: positions of the labeled defects that have a control."""
    z0, z1 = z[case], z[len(y):]
    if arm == "asnone":
        return F.cross_entropy(z1, torch.full((len(z1),), N, device=z.device))
    c = y[case][:, None]
    lp0, lp1 = F.log_softmax(z0, 1).gather(1, c), F.log_softmax(z1, 1).gather(1, c)
    return F.softplus(lp1 - lp0).mean()  # -log p0/(p0+p1)


def make_batch(ds, idx, arm, rng, device):
    x, case = ds.fetch(idx, device), None
    if arm != "base":
        case = np.nonzero((ds.labels[idx] != N) & (ds.cnt[ds.pid[idx]] > 0))[0]
        x = torch.cat([x, ds.fetch_u(ds.control_rows(idx[case], arm, rng))])
        case = torch.from_numpy(case).to(device)
    return wm.to_input(A.hflip(A.rotate(x))), case


@torch.no_grad()
def alarms(model, xs, device):
    """Share of wafers called a defect."""
    model.eval()
    n = 0
    for x in xs:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            n += (model(wm.to_input(x)).argmax(1) != N).cpu().numpy().sum()
    return float(n)


def evaluate(model, ds, idx, lab, device):
    y, prob = ds.labels[idx], predict_probs(model, ds, idx, device)
    out = T._stratify(y, prob, ds.shapes[idx, 2])
    wrong_alarm, miss = (y == N) & (prob.argmax(1) != N), (y != N) & (prob.argmax(1) == N)
    has_none = np.isin(ds.pid[idx], ds.pid[lab[ds.labels[lab] == N]])
    seen = np.isin(ds.pid[idx], ds.pid[lab])
    out["by_product"] = {k: dict(none=int((y[m] == N).sum()), defect=int((y[m] != N).sum()),
                                 false_alarm=int(wrong_alarm[m].sum()), miss=int(miss[m].sum()))
                         for k, m in (("defect_only", seen & ~has_none), ("has_none", has_none), ("unseen", ~seen))}
    return out


def run(a, ds, arm, seed, k, device):
    out = os.path.join(a.out, a.split, f"seed{seed}_k{k}")
    os.makedirs(out, exist_ok=True)
    mj, pt = os.path.join(out, f"{arm}_metrics.json"), os.path.join(out, f"{arm}_best.pt")
    if os.path.exists(mj):
        print(f"[skip] {mj}", flush=True)
        return
    rs, t0, lab = seed + 1000 * k, time.time(), ds.split[f"lab_s{seed}"]
    set_seed(rs)
    model = build(os.path.join(a.data_dir, f"enc_s{seed}.pt"), device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = T._make_scheduler(opt, a.epochs * a.steps, 5 * a.steps)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    sampler, rng = BalancedSampler(ds.labels[lab], rs, power=0.35), np.random.default_rng(rs + 7)
    best, best_ep, log = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = torch.zeros(2, device=device)
        for _ in range(a.steps):
            idx = lab[sampler(256)]
            y = torch.from_numpy(ds.labels[idx]).to(device)
            with torch.no_grad():
                x, case = make_batch(ds, idx, arm, rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp):
                z = model(x)
            z = z.float()
            ce = F.cross_entropy(z[:len(y)], y)
            ex = extra_loss(z, y, case, arm) if arm != "base" else ce.new_zeros(())
            scaler.scale(ce + ex).backward()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                sched.step()
            tot += torch.stack([ce.detach(), ex.detach()])
        v = compute_metrics(ds.labels[ds.split["va"]], predict_probs(model, ds, ds.split["va"], device))["macro_f1"]
        log.append([ep, round(v, 4)] + [round(t, 4) for t in (tot / a.steps).tolist()])
        if v > best:
            best, best_ep = v, ep
            torch.save(model.state_dict(), pt)
    model.load_state_dict(torch.load(pt, map_location=device, weights_only=True))
    res = dict(arm=arm, split=a.split, seed=seed, k=k, best_ep=best_ep, log=log,
               val=evaluate(model, ds, ds.split["va"], lab, device),
               dev=evaluate(model, ds, halves(ds)[0], lab, device))
    blank = halves(ds)[0][:20000]
    res["blank_alarm"] = alarms(model, ((ds.fetch(blank[i:i + 1024], device) > 0.5).float()
                                        for i in range(0, len(blank), 1024)), device) / len(blank)
    none_pid = np.isin(ds.same_pid, ds.pid[lab[ds.labels[lab] == N]])
    seen_pid = np.isin(ds.same_pid, ds.pid[lab])
    for name, m in (("defect_only", seen_pid & ~none_pid), ("has_none", none_pid)):
        r = ds.same_rows[m]
        res[f"unlab_alarm_{name}"] = alarms(model, (ds.fetch_u(r[i:i + 1024]) for i in range(0, len(r), 1024)), device) / len(r)
    res["sec"] = round(time.time() - t0, 1)
    with open(mj, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    c, n2d = res["dev"]["all"], lambda m: sum(m["confusion"][N][:N])
    print(f"[{arm} s{seed} k{k}] val={res['val']['all']['macro_f1']:.4f}@{best_ep} dev={c['macro_f1']:.4f} "
          f"S={c['per_class_f1']['Scratch']:.4f} n->d={n2d(c)} d->n={sum(r[N] for r in c['confusion'][:N])} "
          f"blank={res['blank_alarm']:.3f} unlab(defect_only/has_none)={res['unlab_alarm_defect_only']:.3f}/"
          f"{res['unlab_alarm_has_none']:.3f} {res['sec']}s", flush=True)


def halves(ds):
    """Fixed split of the test set: dev half for the gate, final half opened once after it passes."""
    p = np.random.default_rng(0).permutation(ds.split["te"])
    return p[:len(p) // 2], p[len(p) // 2:]


def smoke(a, ds, device):
    lab = ds.split["lab_s0"]
    idx = np.concatenate([lab[ds.labels[lab] == c][:4] for c in range(NUM_CLASSES)])
    y = torch.from_numpy(ds.labels[idx]).to(device)
    rng = np.random.default_rng(0)
    cases = lab[(ds.labels[lab] != N) & (ds.cnt[ds.pid[lab]] > 0)]
    u = np.load(os.path.join(a.data_dir, "unlab_index.npz"))["all"]
    ctl = u[ds.control_rows(cases, "match", rng)]
    assert (ds.pid[ctl] == ds.pid[cases]).all(), "control is not from the same product"
    g = lambda i: (ds.fetch(i, device) > 0.5) if ds.labels[i[0]] >= 0 else (ds.fetch_u(np.searchsorted(u, i)) > 0.5)
    print(f"  cases with a control {len(cases)}/{(ds.labels[lab] != N).sum()}, "
          f"identical wafer outline in {(g(cases[:500]) == g(ctl[:500])).flatten(1).all(1).float().mean():.3f} of pairs, "
          f"unmatched pairs in the same product {(ds.pid[u[ds.control_rows(cases, 'unmatch', rng)]] == ds.pid[cases]).mean():.3f}")
    z = torch.randn(len(y) + 3, NUM_CLASSES, device=device)
    c = torch.tensor([0, 5, 9], device=device)
    p = z.softmax(1)
    want = -torch.log(p[c, y[c]] / (p[c, y[c]] + p[len(y):][torch.arange(3), y[c]])).mean()
    assert torch.allclose(extra_loss(z, y, c, "match"), want, atol=1e-5), "loss does not equal the formula"
    for arm in ARMS:
        m = build(os.path.join(a.data_dir, "enc_s0.pt"), device).train()
        x, case = make_batch(ds, idx, arm, rng, device)
        assert set(x.unique().tolist()) <= {0.0, 0.5, 1.0}
        out = m(x).float()
        ex = extra_loss(out, y, case, arm) if arm != "base" else torch.zeros((), device=device)
        loss = F.cross_entropy(out[:len(y)], y) + ex
        loss.backward()
        gn = max(q.grad.abs().max().item() for q in m.parameters() if q.grad is not None)
        assert torch.isfinite(loss) and gn > 0
        print(f"  {arm}: x={tuple(x.shape)} extra={ex.item():.4f} loss={loss.item():.4f} grad={gn:.4f}")
    print("SMOKE OK", flush=True)


def summary(a):
    def load(arm, s, k):
        r = json.load(open(os.path.join(a.out, a.split, f"seed{s}_k{k}", f"{arm}_metrics.json")))
        d = r["dev"]["all"]
        return [d["macro_f1"], d["per_class_f1"]["Scratch"], r["val"]["all"]["macro_f1"], d["confusion"][S][N],
                d["confusion"][N][S], sum(d["confusion"][N][:N]), sum(q[N] for q in d["confusion"][:N]),
                r["dev"]["small_lt1200"]["macro_f1"], r["dev"]["large_ge1200"]["macro_f1"], r["blank_alarm"],
                r["unlab_alarm_defect_only"], r["unlab_alarm_has_none"]]
    M = {arm: np.array([[load(arm, s, k) for k in range(a.inits)] for s in range(3)]) for arm in ARMS}
    print("arm      dev_macro dev_S val_macro S->n n->S n->d d->n small large blank unlab_defonly unlab_hasnone")
    for arm in ARMS:
        print(f"{arm:8s}", M[arm].mean((0, 1)).round(4).tolist(), "dev per seed", M[arm][..., 0].mean(1).round(4).tolist())
    d = lambda b, j: (M["match"] - M[b])[..., j].mean(1)
    checks = {"1 match-base >= +1.5 and 3/3": d("base", 0).mean() >= 0.015 and (d("base", 0) > 0).all(),
              "2 match-unmatch >= +0.7": d("unmatch", 0).mean() >= 0.007,
              "3 match-asnone >= 0": d("asnone", 0).mean() >= 0,
              "4 val drop <= 1.0": d("base", 2).mean() >= -0.01,
              "5 scratch >= 0": d("base", 1).mean() >= 0}
    for b in ("base", "unmatch", "asnone"):
        print(f"match-{b}: {d(b, 0).mean():+.4f} per seed {d(b, 0).round(4).tolist()}")
    print({k: bool(v) for k, v in checks.items()}, "GATE", "PASS" if all(checks.values()) else "FAIL")
    if a.inits == 1:
        stop = d("base", 0).mean() <= 0 or d("asnone", 0).mean() <= -0.01
        print("STOP RULE:", "stop, discard" if stop else "continue with init 1")


def final(a, ds, device):
    for s in range(3):
        for k in range(a.inits):
            for arm in ARMS:
                b = os.path.join(a.out, a.split, f"seed{s}_k{k}", arm)
                m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
                m.load_state_dict(torch.load(b + "_best.pt", map_location=device, weights_only=True))
                r = {"final": evaluate(m, ds, halves(ds)[1], ds.split[f"lab_s{s}"], device),
                     "all": evaluate(m, ds, ds.split["te"], ds.split[f"lab_s{s}"], device)}
                json.dump(r, open(b + "_test.json", "w"), indent=1)
                print(arm, s, k, {q: round(v["all"]["macro_f1"], 4) for q, v in r.items()}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["official", "random"], default="official")
    p.add_argument("--mode", choices=["smoke", "train", "summary", "final"], default="train")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--k", type=int, default=0, help="init index to train")
    p.add_argument("--inits", type=int, default=1, help="number of inits to summarise")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.mode == "summary":
        return summary(a)
    device = torch.device(a.device)
    ds = Data(a.data_dir, a.split, device)
    if a.mode == "smoke":
        return smoke(a, ds, device)
    if a.mode == "final":
        return final(a, ds, device)
    for s in a.seeds:
        for arm in a.arms:
            run(a, ds, arm, s, a.k, device)


if __name__ == "__main__":
    main()
