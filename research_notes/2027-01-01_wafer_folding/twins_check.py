"""WM-811K holds many lots twice (the same wafers recorded again under a neighbouring lot number). Such copies would fake both 'different lots agree' and
'affected lots are bunched in time'. Merge copies first, then repeat both checks."""
from cap import cap

J = cap(0.9)
import sys
import time

import numpy as np

import maps as M
from fold import resid

t0 = time.time()
part, parts = int(sys.argv[1]), int(sys.argv[2])
z = np.load("lots.npz")
T, A, AB, meta, gid, beg, end, prod = z["T"][0], z["ARG"][0], z["AB"], z["meta"], z["gid"], z["beg"], z["end"], z["prod"]
g0 = meta[::2, 0]
lo = np.minimum(T[0::2], T[1::2])
con = np.nonzero((A[0::2] == A[1::2]).all(1) & (lo >= 4))[0]
p_all = prod[beg[g0]]
grp = np.arange(len(g0))
P = np.unique(p_all[con])
size = np.array([(p_all == p).sum() for p in P])
P = P[np.argsort(-size)][part::parts]
for p in P:
    L = np.nonzero(p_all == p)[0]
    h, w = M.SHAPES[beg[g0[L[0]]], :2]
    last = []                                                     # the 4 previous lots of this product
    for l in L:
        g = g0[l]
        x = M.native(M.read(beg[g], end[g] - beg[g])[gid[beg[g]:end[g]] == l], h, w)
        y = (x == 2).reshape(len(x), -1).astype(np.float32)
        y -= y.mean(0)
        y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
        for l2, y2 in last:
            if ((y @ y2.T).max(1) > 0.5).mean() > 0.3:            # at least 30 % of the wafers have a copy there
                grp[grp == grp[l]] = grp[l2]
        last = (last + [(l, y)])[-4:]
np.savez(f"twin_groups_{part}.npz", grp=grp, lots=np.nonzero(np.isin(p_all, P))[0])
print(f"part {part}: products {len(P)} lots {np.isin(p_all, P).sum()} [{time.time() - t0:.0f}s]")
