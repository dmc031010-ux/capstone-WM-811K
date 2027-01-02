"""O3. Marks at equal angles (lift pins, clamp fingers): k spots at one radius, 360/k degrees apart, radius and angle unknown.
The two halves of each lot are searched separately; a lot counts when both halves name the same radius and angle and both exceed the line.
Null: the same search with the k spots taken at random relative angles instead of equal ones (same number of hypotheses, same clusters and rings).
Gate, written before running: for k = 3 at least 60 lots AND at least 3 times the null average. k = 5 is a sanity check (few machines touch a wafer at 5 points);
k = 2 and 4 are not judged because the rectangular die grid itself has that symmetry."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(1.0)
import numpy as np

from fold import box
from peak import peak

part, parts = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
F, V = np.load("pooled_F.npy", mmap_mode="r"), np.load("pooled_V.npy", mmap_mode="r")
z = np.load("pooled_idx.npz")
off, hw = z["off"], z["hw"]
NR, NA, KS = 18, 360, (2, 3, 4, 5, 6)
rad = np.linspace(0.12, 0.97, NR)
ang = np.arange(NA) * 2 * np.pi / NA
rng = np.random.default_rng(0)
SHIFT = {k: [np.zeros(k, int)] + [np.r_[0, rng.integers(0, NA // k, k - 1)] for _ in range(4)] for k in KS}      # first: equal angles; then 4 nulls
code = hw[:, 0] * 1000 + hw[:, 1]
out = {k: np.zeros((5, len(hw), 3), np.float32) for k in KS}
for c in np.unique(code):
    ids = np.nonzero(code == c)[0]
    ids = ids[(ids // 2) % parts == part]
    if not len(ids):
        continue
    h, w = divmod(int(c), 1000)
    rr = np.clip(np.rint((rad[:, None] * np.sin(ang) + 1) / 2 * h - 0.5).astype(int), 0, h - 1)
    cc = np.clip(np.rint((rad[:, None] * np.cos(ang) + 1) / 2 * w - 0.5).astype(int), 0, w - 1)
    for s in range(0, len(ids), 128):
        q = ids[s:s + 128]
        f = np.stack([F[off[i]:off[i + 1]].reshape(h, w) for i in q]).astype(np.float32)
        v = np.stack([V[off[i]:off[i + 1]].reshape(h, w) for i in q]).astype(np.float32)
        m = np.clip(box(f, 4) / np.maximum(box(v, 4), 1), 0, 1)                      # 9x9 local rate: a mark is a small spot above it
        res, var = f - m * v, np.maximum(m * (1 - m), 0.01) * v
        sp = (box(res, 1) / np.sqrt(np.maximum(box(var, 1), 0.5)))[:, rr, cc]        # 3x3 spot score on the polar grid (n, radius, angle)
        for k in KS:
            seg = sp.reshape(len(q), NR, k, NA // k)
            for j, sh in enumerate(SHIFT[k]):
                t = seg[:, :, 0].copy()
                for u in range(1, k):
                    np.minimum(t, np.roll(seg[:, :, u], -sh[u], -1), out=t)          # the weakest of the k spots decides
                t = t.reshape(len(q), -1)
                a = t.argmax(1)
                out[k][j, q] = np.stack([t[np.arange(len(q)), a], a // (NA // k), a % (NA // k)], 1)
np.savez(f"orbit_ck_{part}.npz", **{f"k{k}": v for k, v in out.items()})
print(f"part {part} done [{time.time() - t0:.0f}s] peak {peak():.2f} GB")
