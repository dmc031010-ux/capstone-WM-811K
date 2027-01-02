"""Do hand-computed measurements lose less than the network on products never seen in training? (5 % labels, Val only, Test closed)
Rule written before running: go on only if their drop (random split -> unseen products) is at least 2 %p smaller than the network's (about 3.4 %p)."""
import json
import os
import sys

import blindspot as B
import blindspot_few as Q
import numpy as np
import torch

sys.path.insert(0, B.ROOT + "/scripts")
src = open(B.ROOT + "/scripts/run_blindspot_ood_bench.py", encoding="utf-8").read()
a = src.index("def make_unseen_product_split"); b = src.index("@torch.no_grad()", a)
exec(src[a:b])                                                          # the benchmark's own split rule, unchanged

OUT = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/1778a738747776d7363b8a78c9a8e230/ood_hand"
os.makedirs(OUT, exist_ok=True)
ds = B.Lite()
rand_tr, rand_va = ds.train, ds.val
sets = {"random": (rand_tr, rand_va)}
tr, va, te = make_unseen_product_split(ds.labels, ds.shapes, seed=0)   # noqa: F821
sets["unseen"] = (tr, va)
lab = {}
for k, (t, v) in sets.items():
    ds.train = t
    for s in range(3):
        lab[k, s] = ds.labeled_subset(0.05, s)
need = np.unique(np.concatenate([*lab.values(), rand_va, va]))
assert not np.isin(te, need[np.isin(need, tr) | np.isin(need, va)]).any()
print("wafers", len(need), {k: (len(t), len(v)) for k, (t, v) in sets.items()}, flush=True)
f = OUT + "/hand.pt"
if not os.path.exists(f):
    ds.keep(need)
    X = []
    for i in range(0, len(need), 1000):
        j = need[i:i + 1000]
        X.append(torch.cat(list(B.hand_features(ds.fetch(j, "cpu")[:, 0].numpy().astype(np.uint8), ds.shapes[j, :2].astype(np.int64)).values()), 1).half())
        if i % 10000 == 0:
            B.say(i)
    torch.save(torch.cat(X), f)
X = torch.load(f, weights_only=True)
y = torch.from_numpy(ds.labels[need]).long()
at = lambda idx: torch.from_numpy(np.searchsorted(need, idx))
one = torch.ones(len(need))
for k, (t, v) in sets.items():
    r = []
    for s in range(3):
        p = np.mean([Q.run(X, y, one, at(lab[k, s]), at(v), rep).numpy() for rep in range(1)], 0)
        m, f1, c = Q.score(torch.from_numpy(p), y[at(v)], one[: len(v)])
        r.append(m)
        print(f"{k:7} seed {s}: Val Macro {m:5.2f}  " + " ".join(f"{z:5.1f}" for z in f1), flush=True)
    print(f"{k:7} mean {np.mean(r):.2f}", flush=True)
net = [json.load(open(f"{B.ROOT}/results/blindspot_ood_bench/unseen_product/p0.05/seed{s}/unseen_product_baseline_metrics.json")) for s in range(3)]
print("network, unseen products, Val Macro:", [round(100 * n.get("best_val_macro", n.get("val", {}).get("macro_f1", float("nan"))), 2) if isinstance(n, dict) else None for n in net], list(net[0])[:12])
B.say("done")
