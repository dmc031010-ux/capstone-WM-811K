"""Same probes as blindspot.py, but the probe itself sees only about 5 % worth of fresh labels (the regime a new layer must help in).
Rule written before running: a family counts as useful here if P+g beats P by >= +0.5 %p on average AND in at least 7 of 8 label draws."""
import sys

import numpy as np
import torch

import blindspot as B
from blindspot import CLASSES, NONE, NUM_CLASSES, score

OUT = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/1778a738747776d7363b8a78c9a8e230/blindspot"


def load():
    D = torch.load(OUT + "/meta.pt", weights_only=True)
    n = len(D["y"])
    for i in range(0, n, 1000):
        for k, v in torch.load(f"{OUT}/part_{i:06d}.pt", weights_only=True).items():
            D.setdefault(k, torch.empty(n, v.shape[1], dtype=torch.half))[i:i + 1000] = v
    return D


def run(X, y, w, tr, te, seed, steps=1200):
    F = torch.nn.functional
    ref = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:12000]     # unlabeled wafers may set the scale
    Z = GAUSS(X, ref)
    n = torch.bincount(y[tr], w[tr], NUM_CLASSES).clamp(min=1)
    p = w[tr] * n[y[tr]] ** -0.35
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(X.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(128, NUM_CLASSES))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        b = tr[torch.multinomial(p, 256, replacement=True)]
        opt.zero_grad()
        F.cross_entropy(net(Z[b].float()), y[b]).backward()
        opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(Z[a].float()).softmax(1) for a in te.split(4096)])


CACHE_Z = {}


def GAUSS(X, ref):
    k = id(X)
    if k not in CACHE_Z:
        CACHE_Z.clear()
        CACHE_Z[k] = B.gauss(X, ref)
    return CACHE_Z[k]


if __name__ == "__main__":
    D = load()
    y, w = D["y"], D["w"].float()
    # one draw = 6,919 wafers at the natural class mix: every defect kept with probability q, none wafers with the same q times their weight
    q = 6919 / w.sum().item()
    P, fam = ["L0", "F0"], ["objects", "paths", "angles", "radius", "texture3x3"]
    arms = {"P": P, "P+N (second network)": P + ["L1", "F1"], **{"P+" + k: P + [k] for k in fam}, "P+all five": P + fam}
    M = {}
    for name, a in arms.items():
        X = torch.cat([D[k] for k in a], 1)
        r = []
        for s in range(8):
            g = torch.Generator().manual_seed(100 + s)
            pick = torch.rand(len(y), generator=g) < q * w
            tr, te = pick.nonzero()[:, 0], (~pick).nonzero()[:, 0]
            r.append(score(run(X, y, torch.ones_like(w), tr, te, s), y[te], w[te])[0])
        M[name] = np.array(r)
        d = M[name] - M["P"]
        print(f"{name:24} {M[name].mean():5.2f}  vs P {d.mean():+5.2f}  wins {(d > 0).sum()}/8  " + " ".join(f"{v:+.2f}" for v in d), f"[{B.time.time() - B.t0:.0f}s]", flush=True)
    B.say("done")
