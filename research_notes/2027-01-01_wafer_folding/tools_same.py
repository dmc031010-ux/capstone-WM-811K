"""Known tools on exactly the wafers and planted repeats that nets.py uses for testing. usage: tools_same.py FOLD MAXGRID"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys

from cap import cap

J = cap(1.0)
import numpy as np

from detect import acf, fft
from fold import fold, resid
from inject import SH, load, lots_ok, plant
from peak import peak

FOLD, MAXG, D = int(sys.argv[1]), int(sys.argv[2]), (0.1, 0.2, 0.3, 0.5, 0.8)
prod, beg, end, ok, gid = lots_ok()
ok &= (SH[beg, :2] <= MAXG).all(1)
half = np.random.default_rng(7).permutation(prod.max() + 1) % 2
te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == FOLD))[0])[:250]
TE, r2 = load(te, beg, end, gid, 8, np.random.default_rng(6)), np.random.default_rng(9)
pos, neg = [[] for _ in D], [[] for _ in D]
for _, x in TE.values():
    v = (x > 0).astype(np.float32)
    for i, d in enumerate(D):
        a, b, _ = plant(x, np.full(len(x), d), r2)
        for box, f in ((pos, a), (neg, b)):
            res, var = resid(f.astype(np.float32), v)
            q, o, c, _ = fold(res, var)
            box[i].append(np.stack([acf(res, var), fft(res, var), c.max(1), o.max(1), q.max(1)], 1))
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
line = np.quantile(np.concatenate(neg), 0.99, axis=0)
for j, n in enumerate(("autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fold, four quadrants")):
    r = [100 * (p[:, j] > line[j]).mean() for p in pos]
    print(f"RESULT {n:22} fold {FOLD} wafers {len(pos[0])} found% " + " ".join(f"{x:.1f}" for x in r) + f" mean {np.mean(r):.1f}")
print(f"peak {peak():.2f} GB")
