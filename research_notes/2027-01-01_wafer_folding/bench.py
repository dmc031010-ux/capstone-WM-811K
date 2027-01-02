"""Known tools against the four-quadrant fold (no training anywhere) on planted repeats. Test rule: share found at 1 % false alarms."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(1.6)
import numpy as np

from detect import acf, fft
from fold import fold, resid
from inject import load, lots_ok, plant

t0, rng, D = time.time(), np.random.default_rng(1), (0.1, 0.2, 0.3, 0.5, 0.8)
prod, beg, end, ok, gid = lots_ok()
use = rng.permutation(np.nonzero(ok)[0])[:int(sys.argv[1])]
print("lots without repeats", ok.sum(), "used", len(use), "products", len(np.unique(prod[use])), flush=True)
bg = load(use, beg, end, gid, 8, rng)
names = ["fail rate", "autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fold, four quadrants"]


def score(F, V):
    out = []
    for s in range(0, len(F), 512):
        f, v = F[s:s + 512].astype(np.float32), V[s:s + 512]
        res, var = resid(f, v)
        q, o, c, _ = fold(res, var)
        out.append(np.stack([f.sum((1, 2)) / v.sum((1, 2)), acf(res, var), fft(res, var), c.max(1), o.max(1), q.max(1)], 1))
    return np.concatenate(out)


pos, neg, size = [[] for _ in D], [[] for _ in D], []
for (h, w), (_, x) in bg.items():
    v = (x > 0).astype(np.float32)
    size.append((x > 0).sum((1, 2)))
    for i, d in enumerate(D):
        a, b, _ = plant(x, np.full(len(x), d), rng)
        pos[i].append(score(a, v)); neg[i].append(score(b, v))
pos, neg, size = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg], np.concatenate(size)
line = np.quantile(np.concatenate(neg), 0.99, axis=0)
print(f"wafers {len(size)} [{time.time() - t0:.0f}s]\nshare of planted repeats found at 1 % false alarms, by kill probability")
print(f"{'':22}" + "".join(f"{d:8}" for d in D) + "    mean   AUC mean")
for j, nm in enumerate(names):
    r = [100 * (p[:, j] > line[j]).mean() for p in pos]
    auc = []
    for p, q in zip(pos, neg):
        o = np.concatenate([p[:, j], q[:, j]]).argsort(kind="stable").argsort()
        auc.append((o[:len(p)].sum() - len(p) * (len(p) - 1) / 2) / len(p) / len(q))
    print(f"{nm:22}" + "".join(f"{x:8.1f}" for x in r) + f"{np.mean(r):8.1f}{np.mean(auc):10.3f}")
np.savez("bench.npz", pos=np.stack(pos), neg=np.stack(neg), size=size)
