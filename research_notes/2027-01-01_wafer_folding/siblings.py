"""Label-free truth: if a wafer really carries a mask / probe-site fault, OTHER wafers of the same lot fail at the same folded position.
For every repeating wafer (period a,b at position i,j) compare, in its lot mates, the fail rate at (i,j) with the other positions of the same period.
Controls: a random other position; and wafers of the same product from other lots (is the fault chronic for the product or specific to the lot?)."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
from cap import cap

J = cap(1.6)
import numpy as np

import maps as M

z = np.load("wafer_scan.npz")
T, ARG, AB = z["T"][0], z["ARG"][0], z["AB"]
hit = np.load("hit.npy")
rng = np.random.default_rng(0)
hit = hit[T[hit] >= np.sort(T[hit])[0]]
if len(hit) > 6000:
    hit = np.sort(rng.choice(hit, 6000, replace=False))
code = M.SHAPES[:, 0].astype(np.int64) * 10 ** 9 + M.SHAPES[:, 1] * 10 ** 6 + M.SHAPES[:, 2]
lots = np.unique(M.LOT, return_inverse=True)[1]
key = lots.astype(np.int64) * 10 ** 7 + np.unique(code, return_inverse=True)[1]
rate = np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
use = (rate > 0.002) & (rate < 0.5)
order = np.argsort(key, kind="stable"); ks = key[order]
mates = {}
need = np.zeros(M.N, bool)
other = {}
byprod = {}
for p in np.unique(code[hit]):
    byprod[p] = np.nonzero((code == p) & use)[0]
for q in hit:
    a, b = np.searchsorted(ks, [key[q], key[q] + 1])
    m = order[a:b]; m = m[(m != q) & use[m]]
    o = byprod[code[q]]; o = o[lots[o] != lots[q]]
    mates[q] = m
    other[q] = rng.choice(o, min(20, len(o)), replace=False) if len(o) else o
    need[m] = True; need[other[q]] = True; need[q] = True
print("repeating wafers", len(hit), "maps needed", need.sum(), flush=True)
store = {}
for idx, h, w, x in M.stream(need):
    for i, y in zip(idx, x):
        store[i] = np.packbits(y == 2), np.packbits(y > 0), h, w


def get(i):
    f, v, h, w = store[i]
    return np.unpackbits(f, count=h * w).reshape(h, w).astype(np.float32), np.unpackbits(v, count=h * w).reshape(h, w).astype(np.float32)


def excess(js, a, b, i, j):
    """fail rate at the folded position minus the rate elsewhere, pooled over wafers js, and its z value; same for a random other position"""
    f = v = 0
    for q in js:
        s, t = get(q)
        f, v = f + s, v + t
    h, w = f.shape
    r, c = np.arange(h) % a, np.arange(w) % b
    cos = r[:, None] * b + c[None]
    k, n = np.bincount(cos.ravel(), f.ravel(), a * b), np.bincount(cos.ravel(), v.ravel(), a * b)
    out = []
    me = i * b + j
    alt = rng.choice([u for u in range(a * b) if u != me])
    for u in (me, alt):
        p1, p0 = k[u] / n[u], (k.sum() - k[u]) / (n.sum() - n[u])
        out += [p1 - p0, (p1 - p0) / np.sqrt(p0 * (1 - p0) / n[u] + 1e-9)]
    return out


R = {"same lot": [], "other lots": []}
for q in hit:
    a, b = AB[ARG[q, 0]]
    for name, js in (("same lot", mates[q]), ("other lots", other[q])):
        if len(js) >= 3:
            R[name].append(excess(js, a, b, ARG[q, 1], ARG[q, 2]))
for name, r in R.items():
    r = np.array(r)
    print(f"{name:10} n={len(r)}  fail rate at the found position minus elsewhere: mean {100 * r[:, 0].mean():+.2f} %p (random other position {100 * r[:, 2].mean():+.2f})"
          f" | share with z>3: {100 * (r[:, 1] > 3).mean():.1f}% (random position {100 * (r[:, 3] > 3).mean():.1f}%)", flush=True)
