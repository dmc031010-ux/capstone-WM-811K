"""O9b. Blocks. Dies that were exposed or probed in one shot share their accidents, so two neighbours INSIDE a block fail together more often than two neighbours across its
border. The block layout is a constant of the product, so all lots of a product can be added up (O9 looked at one lot at a time and was too weak).
Statistic: within-lot covariance of neighbouring dies (positions that always die in a lot cancel out, so this is NOT the repeat of F1), added over all wafers of half of the
product's lots, one number per border between two rows (columns); then the strongest dip at every a-th border, a = 2..8.
Null: the same borders in random order (same order for both halves), which keeps every border's own habit but destroys the regular spacing.
Gates, written before running:
 G1  at some line at least 30 products (row or column direction) where both halves of the lots name the same period and phase, and at least 3 times the null average (20 orders).
 G2  for products that also have an F1 repeat (192 lots): the F1 period along that axis is a multiple of the block period in at least 70 % of the products, and at least twice as
     often as when the products' F1 periods are shuffled among products."""
import sys
import time

from cap import cap

J = cap(0.9)
import numpy as np

import maps as M
from fold import AB

t0 = time.time()
z = np.load("lots.npz")
T, A, meta, gid, beg, end, prod = z["T"][0], z["ARG"][0], z["meta"], z["gid"], z["beg"], z["end"], z["prod"]
g0 = meta[::2, 0]
lotp = prod[beg[g0]]
P = int(prod.max()) + 1
half = np.zeros(len(g0), int)
rng = np.random.default_rng(0)
for p in np.unique(lotp):                                          # random half of the lots of every product
    l = rng.permutation(np.nonzero(lotp == p)[0])
    half[l[: len(l) // 2]] = 1
C, W = (np.zeros((2, P, 2, 95), np.float64) for _ in range(2))     # (rows / columns, product, half, border)
cnt = np.zeros((P, 2), int)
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
        f = f[f.sum((1, 2)) < 0.4 * v.sum()].astype(np.float32)
        n = len(f)
        if n < 3:
            continue
        m = f.mean(0); s = np.sqrt(m * (1 - m))
        p, u = lotp[l], half[l]
        cnt[p, u] += n
        C[0, p, u, :h - 1] += ((f[:, 1:] * f[:, :-1]).sum(0) - n * m[1:] * m[:-1]).sum(1); W[0, p, u, :h - 1] += n * (s[1:] * s[:-1]).sum(1)
        C[1, p, u, :w - 1] += ((f[:, :, 1:] * f[:, :, :-1]).sum(0) - n * m[:, 1:] * m[:, :-1]).sum(0); W[1, p, u, :w - 1] += n * (s[:, 1:] * s[:, :-1]).sum(0)
    i = j
np.savez("blocks.npz", C=C, W=W, cnt=cnt, half=half, lotp=lotp)
print(f"pairs counted [{time.time() - t0:.0f}s]", flush=True)
