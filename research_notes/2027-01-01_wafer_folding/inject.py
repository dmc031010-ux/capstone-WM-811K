"""Backgrounds (real wafers of lots without any repeat) and planted repeats with a matched negative (same number of extra fails, anywhere)."""
import numpy as np

import maps as M
from fold import AB

SH = M.SHAPES.astype(np.int64)
P = np.array(AB)


def lots_ok():
    """per lot: product id, first and last wafer, and whether both halves look like chance (at or below the median of the shuffled maps)"""
    z = np.load("lots.npz")
    T, meta = z["T"], z["meta"]
    line = np.median(T[1])
    g = meta[::2, 0]
    ok = (T[0].reshape(-1, 2) <= line).all(1) & (SH[z["beg"][g], 0] <= 64) & (SH[z["beg"][g], 1] <= 64)
    return z["prod"][z["beg"][g]], z["beg"][g], z["end"][g], ok, z["gid"]


def load(lots, beg, end, gid, k, rng):
    """up to k wafers from each listed lot -> {(h,w): (wafer indices, maps uint8 (n,h,w))}"""
    out = {}
    for l in lots:
        x = M.read(beg[l], end[l] - beg[l])
        q = np.nonzero(gid[beg[l]:end[l]] == l)[0]
        q = np.sort(rng.permutation(q)[:k])
        h, w = SH[beg[l] + q[0], :2]
        out.setdefault((int(h), int(w)), []).append((beg[l] + q, M.native(x[q], h, w)))
    return {s: (np.concatenate([u[0] for u in v]), np.concatenate([u[1] for u in v])) for s, v in out.items()}


def plant(x, d, rng):
    """x (n,h,w) in {0,1,2}, d (n,) kill probability -> fail maps with a planted repeat, and with as many extra fails anywhere; plus the period index"""
    n, h, w = x.shape
    ok, good = x == 1, np.zeros((n, h, w), bool)
    dies = (x > 0).sum((1, 2))
    k = np.zeros(n, int)
    todo = np.arange(n)
    while len(todo):
        k[todo] = rng.integers(len(AB), size=len(todo))
        a, b = P[k[todo]].T
        i, j = rng.integers(a), rng.integers(b)
        good[todo] = ((np.arange(h)[None] % a[:, None] == i[:, None])[:, :, None] & (np.arange(w)[None] % b[:, None] == j[:, None])[:, None])
        todo = todo[(good[todo] & (x[todo] > 0)).sum((1, 2)) < 12]
    f = x == 2
    add = good & ok & (rng.random((n, h, w), np.float32) < d[:, None, None])
    m = add.sum((1, 2))
    u = np.where(ok, rng.random((n, h, w), np.float32), 9).reshape(n, -1)
    r = np.empty(u.shape, np.int32)
    np.put_along_axis(r, u.argsort(1), np.arange(h * w)[None].repeat(n, 0).astype(np.int32), 1)
    return f | add, f | (r < m[:, None]).reshape(n, h, w), k
