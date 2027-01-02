"""Diagnostic after init 0 (not a gate): is `move` worse at RANKING rare classes, or does it only call them too often?
Also: how much does averaging 8 turned/flipped views add to `base` (one model, no new training)?"""
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score

from data import CLASSES, DS, NUM_CLASSES, ROOT, peak_gb
from wafer import models as wm

O, dev, t0 = ROOT + "/results/name_moves", torch.device("cuda"), time.time()
ds, R3 = DS(), [CLASSES.index(c) for c in ("Donut", "Random", "Near-full")]


@torch.no_grad()
def probs(m, idx, views=1):
    out = []
    for i in range(0, len(idx), 1024):
        x = wm.to_input(ds.fetch(idx[i:i + 1024], dev))
        p = 0
        for v in range(views):
            z = torch.rot90(x.flip(-1) if v >= 4 else x, v % 4, (2, 3))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                p = p + m(z).float().softmax(1)
        out.append((p / views).cpu().numpy())
    return np.concatenate(out)


macro = lambda y, p: 100 * f1_score(y, p.argmax(1), labels=range(NUM_CLASSES), average="macro")
AP, V = {}, []
for s in range(3):
    idx = ds.hidden(s)
    y = ds.labels[idx]
    for arm in ("base", "copy", "move"):
        f = f"{O}/seed{s}_k0/{arm}_best.pt"
        if not os.path.exists(f):
            continue
        m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
        m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        m.to(dev).eval()
        p = probs(m, idx)
        AP[arm, s] = [100 * average_precision_score(y == c, p[:, c]) for c in R3]
        if arm == "base":
            yv = ds.labels[ds.val]
            V.append((macro(y, p), macro(y, probs(m, idx, 8)), macro(yv, probs(m, ds.val)), macro(yv, probs(m, ds.val, 8))))
print("average precision on hidden wafers (threshold-free, %)   " + " ".join(CLASSES[c] for c in R3))
for arm in ("base", "copy", "move"):
    r = np.array([AP[arm, s] for s in range(3) if (arm, s) in AP])
    print(f"{arm:5}", r.mean(0).round(2), "mean", r.mean().round(2), "per seed", r.mean(1).round(2))
v = np.array(V)
print("base Macro, 1 view -> 8 views: hidden", v[:, 0].round(2), "->", v[:, 1].round(2), f"({(v[:, 1] - v[:, 0]).mean():+.2f})",
      "| val", v[:, 2].round(2), "->", v[:, 3].round(2), f"({(v[:, 3] - v[:, 2]).mean():+.2f})")
print(f"{time.time() - t0:.0f}s peak {peak_gb()[0]:.2f} GB")
