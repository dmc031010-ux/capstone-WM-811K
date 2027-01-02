"""A harder null for 'both halves of the lot name the same lattice cell'. In lots.py each half was shuffled on its own, which also destroys single dies that always fail
(alignment marks, test dies, a dead corner). Such habits could make two halves agree without any lattice. Here BOTH halves get the SAME shuffle inside 3x3 blocks:
every die keeps its habit in both halves, only the regular spacing is lost. Written before running: the finding stands at a line if real lots are at least 5 times this null."""
import os
import sys
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import time

from cap import cap

J = cap(0.6)
import numpy as np

from fold import AB, cosets, resid
from peak import peak

t0 = time.time()
z, y = np.load("pooled_idx.npz"), np.load("lots.npz")
off, hw = z["off"], z["hw"][::2]
F, V = np.load("pooled_F.npy", mmap_mode="r"), np.load("pooled_V.npy", mmap_mode="r")
lotp = y["prod"][y["beg"][y["meta"][::2, 0]]]
OFFS = {a: a * (a - 1) for a in range(1, 9)}
IDX = np.array([[(OFFS[a] + s * a + i) * 72 + OFFS[b] + t * b + j for s in (0, 1) for t in (0, 1)] for a, b in AB for i in range(a) for j in range(b)])
NUL = int(sys.argv[1]) if len(sys.argv) > 1 else 2
rng = np.random.default_rng(1)
best, arg = np.zeros((1 + NUL, len(hw), 2), np.float32), np.zeros((1 + NUL, len(hw), 2), np.int16)


def order(n, h, w, v):
    """for each of n lots one permutation of the flat map that moves dies only inside 3x3 blocks"""
    o = rng.integers(0, 3, (n, 2))
    blk = ((np.arange(h)[None] + o[:, :1]) // 3)[:, :, None] * 1000 + ((np.arange(w)[None] + o[:, 1:]) // 3)[:, None]
    blk = np.where(v, blk, -1 - np.arange(h * w).reshape(h, w)[None]).reshape(n, -1)      # empty places stay where they are
    a1 = np.argsort(blk, 1, kind="stable")
    a2 = np.argsort(blk + rng.random(blk.shape) * .5, 1, kind="stable")
    p = np.empty_like(a1)
    np.put_along_axis(p, a1, a2, 1)
    return p


for s in np.unique(hw, axis=0):
    L = np.nonzero((hw == s).all(1))[0]
    h, w = s
    A, B = (np.concatenate([cosets(n, a) for a in range(1, 9)]) for n in (h, w))
    for c in range(0, len(L), 150):
        q = L[c:c + 150]
        f, v = (np.stack([X[off[2 * l]:off[2 * l + 2]].reshape(2, h * w) for l in q]).astype(np.float32) for X in (F, V))
        for k in range(1 + NUL):
            g = f if k == 0 else np.take_along_axis(f, order(len(q), h, w, v[:, 0].reshape(-1, h, w) > 0)[:, None], 2)
            r, var = resid(g.reshape(-1, h, w), v.reshape(-1, h, w))
            S, U = ((A @ m @ B.T).reshape(2 * len(q), -1)[:, IDX] for m in (r, var))
            e = (S / np.sqrt(np.maximum(U, .5))).min(-1)
            best[k, q], arg[k, q] = e.max(1).reshape(-1, 2), e.argmax(1).reshape(-1, 2)
np.savez("habit_null.npz", best=best, arg=arg)
same, lo = arg[..., 0] == arg[..., 1], best.min(-1)
print(f"lots {len(hw)}; real lots (products) | same shuffle for both halves, mean of {NUL} | ratio")
for t in (0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7):
    k = (same & (lo >= t)).sum(1)
    print(f"  line {t:3}: {k[0]:4} ({len(np.unique(lotp[same[0] & (lo[0] >= t)])):3}) | {k[1:].mean():6.1f} | {k[0] / max(k[1:].mean(), .5):.1f}")
print(f"[{time.time() - t0:.0f}s] peak {peak():.2f} GB")
