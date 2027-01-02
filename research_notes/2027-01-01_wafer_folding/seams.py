"""O9. Seams. When a whole shot or a whole touchdown fails, neighbouring dies fail together INSIDE the block and not across its border. So the chance that two neighbouring
rows (columns) fail together should dip at every a-th border, even if no single position repeats. Period and phase unknown; the two halves of a lot are searched separately.
Null: the same borders in random order (same order for both halves), which keeps every border's own habit but destroys the regular spacing.
Gate, written before running: at some line at least 60 lots that are not among the 204 repeat lots AND at least 3 times the null average (5 random orders)."""
import os
import sys
import time

from cap import cap

J = cap(0.9)
import numpy as np

import maps as M

t0 = time.time()
z = np.load("lots.npz")
T, A, meta, side, gid, beg, end, prod = z["T"][0], z["ARG"][0], z["meta"], z["side"], z["gid"], z["beg"], z["end"], z["prod"]
g0 = meta[::2, 0]
lo = np.minimum(T[0::2], T[1::2])
known = (A[0::2] == A[1::2]).all(1) & (lo >= 4)
S96 = 96
K = np.zeros((2, len(meta), S96 - 1), np.float32)                # (rows / columns, half, border)
N = np.zeros_like(K)
i = 0
while i < len(g0):
    j = i
    while j < len(g0) and end[g0[j]] - beg[g0[i]] <= 6000:
        j += 1
    j = max(j, i + 1)
    X = M.read(beg[g0[i]], end[g0[j - 1]] - beg[g0[i]])
    for l in range(i, j):
        q = np.arange(beg[g0[l]], end[g0[l]]); q = q[gid[q] == l]
        h, w = M.SHAPES[q[0], :2]
        x = M.native(X[q - beg[g0[i]]], h, w)
        f, v = x == 2, x[0] > 0
        rate = f.sum((1, 2)) / v.sum()
        for u in (0, 1):
            y = f[(side[q] == u) & (rate < 0.4)]
            if len(y):
                K[0, 2 * l + u, :h - 1] = (y[:, 1:] & y[:, :-1]).sum((0, 2)); N[0, 2 * l + u, :h - 1] = ((y[:, 1:] | y[:, :-1]) & v[1:] & v[:-1]).sum((0, 2))
                K[1, 2 * l + u, :w - 1] = (y[:, :, 1:] & y[:, :, :-1]).sum((0, 1)); N[1, 2 * l + u, :w - 1] = ((y[:, :, 1:] | y[:, :, :-1]) & v[:, 1:] & v[:, :-1]).sum((0, 1))
    i = j
print(f"pairs counted [{time.time() - t0:.0f}s]", flush=True)
rng = np.random.default_rng(0)
PH = [(a, p) for a in range(2, 9) for p in range(a)]


def smooth(x, n):
    """mean over the 4 borders on each side, the border itself left out"""
    c = np.cumsum(np.pad(x, ((0, 0), (5, 4))), 1)
    return c[:, 9:9 + n] - c[:, :n] - x[:, :n]


def search(k, n, perm):
    """k, n: (lots, borders). Strongest dip over all (period, phase): -z and its index"""
    b = k.shape[1]
    p = np.clip(smooth(k, b) / np.maximum(smooth(n, b), 1), 0.02, 0.98)
    r, s = (k - n * p)[:, perm], (n * p * (1 - p))[:, perm]
    Z = np.stack([-r[:, q::a].sum(1) / np.sqrt(np.maximum(s[:, q::a].sum(1), 1)) for a, q in PH], 1)
    return Z.max(1), Z.argmax(1)


L = [[], []]
size = M.SHAPES[beg[g0], :2]
for ax, nm in ((0, "rows"), (1, "columns")):
    res = np.zeros((6, 2, len(g0), 2), np.float32)
    for m in np.unique(size[:, ax]):
        l = np.nonzero(size[:, ax] == m)[0]
        perms = [np.arange(m - 1)] + [rng.permutation(m - 1) for _ in range(5)]
        for u in (0, 1):
            for c, pm in enumerate(perms):
                a, b = search(K[ax, 2 * l + u, :m - 1], N[ax, 2 * l + u, :m - 1], pm)
                res[c, u, l, 0], res[c, u, l, 1] = a, b
    agree = (res[:, 0, :, 1] == res[:, 1, :, 1]) & ~known[None]
    low = res[..., 0].min(1)
    print(nm, "| lots named twice (repeat lots left out), regular spacing vs random order: " + " | ".join(
        f"line {t}: {(agree & (low >= t)).sum(1)[0]} vs {(agree & (low >= t)).sum(1)[1:].mean():.1f}" for t in (2, 2.5, 3, 4, 5, 6)))
    c = np.nonzero(agree[0] & (low[0] >= 4))[0]
    u, n = np.unique(res[0, 0, c, 1].astype(int), return_counts=True)
    print("   periods at line 4:", {str(PH[k][0]): int(n[[PH[q][0] == PH[k][0] for q in u]].sum()) for k in u})
    np.save(f"seams_{nm}.npy", res[0])
print(f"[{time.time() - t0:.0f}s]")
