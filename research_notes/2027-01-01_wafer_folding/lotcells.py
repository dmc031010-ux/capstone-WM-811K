"""Whole-wafer fold of every lot's added-up map: z value of all 1,295 lattice cells for each of the 29,472 lots (float16), the raw material of the product memory."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import time

from cap import cap

J = cap(0.9)
import numpy as np

from fold import AB, cosets, resid
from peak import peak

t0 = time.time()
z = np.load("pooled_idx.npz")
off, hw = z["off"], z["hw"][::2]
F, V = np.load("pooled_F.npy", mmap_mode="r"), np.load("pooled_V.npy", mmap_mode="r")
OFFS = {a: a * (a - 1) for a in range(1, 9)}
IDX = np.array([[(OFFS[a] + s * a + i) * 72 + OFFS[b] + t * b + j for s in (0, 1) for t in (0, 1)] for a, b in AB for i in range(a) for j in range(b)])
Z = np.lib.format.open_memmap("lotcells.npy", "w+", np.float16, (len(hw), len(IDX)))
for s in np.unique(hw, axis=0):
    L = np.nonzero((hw == s).all(1))[0]
    h, w = s
    A, B = (np.concatenate([cosets(n, a) for a in range(1, 9)]) for n in (h, w))
    for c in range(0, len(L), 200):
        q = L[c:c + 200]
        f, v = (np.stack([(X[off[2 * l]:off[2 * l + 1]].astype(np.float32) + X[off[2 * l + 1]:off[2 * l + 2]]).reshape(h, w) for l in q]) for X in (F, V))
        r, var = resid(f, v)
        S, U = ((A @ m @ B.T).reshape(len(q), -1)[:, IDX].sum(-1) for m in (r, var))
        Z[q] = np.where(U > 1, S / np.sqrt(np.maximum(U, .5)), 0)
Z.flush()
print(f"lots {len(hw)} [{time.time() - t0:.0f}s] peak {peak():.2f} GB")
