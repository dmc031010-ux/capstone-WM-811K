"""F2 'product memory' (development on the already opened STRONG band, 6.95 and up; the weak band stays closed unless LOW HIGH are given).
The repeat sits at the same place in most affected lots of a product. So the other lots of the product (copies and the 6 neighbours on each side left out) say beforehand
which of the 1,295 lattice cells to suspect; one new wafer then only has to confirm. Everything is label free.
Scores for one wafer: known fold (max over cells) | chi2 | fail rate | memory only (no look at the wafer) | wafer evidence x memory.
usage: memory_dev.py LOW HIGH"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(0.6)
import numpy as np

import maps as M
from fold import AB, cosets, fold, resid
from peak import peak

LO, HI = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (6.95, 99.0)
t0 = time.time()
z, tr = np.load("lots.npz"), np.load("truth.npz")
T, meta, side, gid, beg, end, prod = z["T"][0], z["meta"], z["side"], z["gid"], z["beg"], z["end"], z["prod"]
g0 = meta[::2, 0]
lotp = prod[beg[g0]]
t2 = T.reshape(-1, 2)
Z = np.load("lotcells.npy", mmap_mode="r")
OFFS = {a: a * (a - 1) for a in range(1, 9)}
CELL = np.array([(k, i, j) for k, (a, b) in enumerate(AB) for i in range(a) for j in range(b)])
PER = CELL[:, 0]
IDX = np.array([[(OFFS[a] + s * a + i) * 72 + OFFS[b] + t * b + j for s in (0, 1) for t in (0, 1)] for a, b in AB for i in range(a) for j in range(b)])
band = ((t2 >= LO) & (t2 < HI)).any(1)
quiet = np.nonzero((t2 <= tr["med"]).all(1) & np.isin(lotp, np.unique(lotp[band])))[0]
rng = np.random.default_rng(0)
quiet = np.concatenate([rng.permutation(quiet[lotp[quiet] == p])[:25] for p in np.unique(lotp[quiet])])
gain = lambda s, mu: mu * s - mu * mu / 2                          # log-likelihood ratio of a shift mu in a unit normal
lse = lambda a, ax: (lambda m: m.squeeze(ax) + np.log(np.exp(a - m).sum(ax)))(a.max(ax, keepdims=True))
MEM = {}


def memory(l, far=6, eps=0.02):
    """log prior over the 1,295 cells for lot l: half flat, half from the other lots of its product (each lot has the repeat with a small chance, strength unknown)"""
    p = lotp[l]
    if p not in MEM:
        q = np.nonzero(lotp == p)[0]
        G = np.logaddexp(np.log1p(-eps), np.log(eps) - 2 + np.maximum(np.array(Z[q], np.float64), 0) ** 2 / 2)
        MEM[p] = (q, np.cumsum(np.concatenate([np.zeros((1, G.shape[1])), G]), 0))
    q, C = MEM[p]
    k = int(np.searchsorted(q, l))
    a, b = max(0, k - far), min(len(q), k + far + 1)
    e = C[-1] - (C[b] - C[a])
    top = e.max()
    return np.logaddexp(e - lse(e[None], 1)[0], -np.log(len(e))) - np.log(2), top


flat = np.full(len(PER), -np.log(len(PER)))
rows, conf = [], []
for l in np.concatenate([np.nonzero(band)[0], quiet]):
    g = g0[l]
    q = np.arange(beg[g], end[g]); q = q[gid[q] == l]
    h, w = M.SHAPES[q[0], :2]
    x = M.native(M.read(beg[g], end[g] - beg[g])[q - beg[g]], h, w)
    f, v = (x == 2).astype(np.float32), (x > 0).astype(np.float32)
    res, var = resid(f, v)
    _, o, c, _ = fold(res, var)
    A, B = (np.concatenate([cosets(n, a) for a in range(1, 9)]) for n in (h, w))
    cells = lambda r, u: ((A @ r @ B.T).reshape(len(r), -1)[:, IDX], (A @ u @ B.T).reshape(len(r), -1)[:, IDX])
    S, U = cells(res, var)
    zw = np.where(U.sum(-1) > 1, S.sum(-1) / np.sqrt(np.maximum(U.sum(-1), .5)), 0)
    pm, top = memory(l)
    s2 = side[q]
    F2, V2 = (np.stack([a[s2 == u].sum(0) for u in (0, 1)]) for a in (f, v))
    S2, U2 = cells(*resid(F2, V2))
    ev = (S2 / np.sqrt(np.maximum(U2, .5))).min(-1)                # (2 halves, cells), the same four-quarter evidence as the truth
    best = ev.max(1)
    post = {"wafer x memory": lse(np.stack([gain(zw, m) for m in (2., 3., 4.5)]) + pm, 2), "wafer x flat": lse(np.stack([gain(zw, m) for m in (2., 3., 4.5)]) + flat, 2)}
    sc = [f.sum((1, 2)) / v.sum((1, 2)), c.max(1), o.max(1), lse(post["wafer x flat"], 0), lse(post["wafer x memory"], 0)]
    pick = {"fold (one wafer)": zw.argmax(1), "memory only": np.full(len(q), pm.argmax()), "wafer x memory": (gain(zw, 3.) + pm).argmax(1), "random cell": rng.integers(len(PER), size=len(q))}
    e = t2[l][1 - s2]
    lab = np.where((e >= LO) & (e < HI) & band[l], 1, np.where((t2[l] <= tr["med"]).all(), 0, -1))
    known = top > 8                                                # does any cell stand out in the other lots?
    for k in range(len(q)):
        if lab[k] >= 0:
            rows.append([lab[k], lotp[l], l, known] + [s[k] for s in sc])
        if lab[k] == 1:
            b = 1 - s2[k]
            conf.append([l, known] + [ev[b, p[k]] >= best[b] / 2 for p in pick.values()])
rows, conf = np.array(rows, float), np.array(conf, float)
pos = rows[:, 0] == 1
print(f"band {LO} to {HI}: wafers + {pos.sum()} (lots {len(np.unique(rows[pos, 2]))}, products {len(np.unique(rows[pos, 1]))}) / - {(~pos).sum()} [{time.time() - t0:.0f}s]")
print(f"share of + wafers whose product memory singles out a cell: {100 * rows[pos, 3].mean():.0f} %")
print("lattice named from one wafer, confirmed by the other half of its lot (%): all | memory knows the product | it does not")
for j, n in enumerate(pick):
    a = conf[:, 2 + j]
    print(f"  {n:20} {100 * a.mean():6.1f} | {100 * a[conf[:, 1] == 1].mean():6.1f} | {100 * a[conf[:, 1] == 0].mean():6.1f}")
print("found at 1 % false alarms (%): all | memory knows | it does not")
for j, n in enumerate(["fail rate", "chi2", "known fold", "wafer x flat", "wafer x memory"]):
    s = rows[:, 4 + j]
    hit = s > np.quantile(s[~pos], 0.99)
    print(f"  {n:20} {100 * hit[pos].mean():6.1f} | {100 * hit[pos & (rows[:, 3] == 1)].mean():6.1f} | {100 * hit[pos & (rows[:, 3] == 0)].mean():6.1f}")
print(f"[{time.time() - t0:.0f}s] peak {peak():.2f} GB")
