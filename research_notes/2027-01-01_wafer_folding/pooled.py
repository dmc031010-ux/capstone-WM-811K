"""Added-up fails of every lot half, saved flat (F: fails per die, V: wafers that tested the die, off: start of each map, hw: its grid)."""
from cap import cap

J = cap(0.8)
import time

import numpy as np

import maps as M

t0 = time.time()
z = np.load("lots.npz")
meta, side, gid, beg, end = z["meta"], z["side"], z["gid"], z["beg"], z["end"]
g0 = meta[::2, 0]
hw = np.repeat(M.SHAPES[np.array([np.nonzero(gid[beg[g]:end[g]] == l)[0][0] + beg[g] for l, g in enumerate(g0)]), :2], 2, 0).astype(np.int64)
off = np.r_[0, np.cumsum(hw[:, 0] * hw[:, 1])]
F, V = np.empty(off[-1], np.uint8), np.empty(off[-1], np.uint8)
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
        for u in (0, 1):
            y = x[side[q] == u]
            k = slice(off[2 * l + u], off[2 * l + u + 1])
            F[k], V[k] = (y == 2).sum(0).ravel(), (y > 0).sum(0).ravel()
    i = j
np.save("pooled_F.npy", F); np.save("pooled_V.npy", V); np.savez("pooled_idx.npz", off=off, hw=hw)
print("halves", len(hw), "dies", off[-1], f"[{time.time() - t0:.0f}s]")
