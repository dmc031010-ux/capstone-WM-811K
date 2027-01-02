"""Real repeats, truth from the other half of the lot. AUC inside each product (weighted by the smaller class) and share found at 1 % false alarms."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "3"
from cap import cap

J = cap(0.6)
import numpy as np

import maps as M
from detect import acf, fft
from fold import fold, resid
from peak import peak

z = np.load("lots.npz")
T, meta, side, gid = z["T"], z["meta"], z["side"], z["gid"]
s = np.sort(T[0])[::-1]
n0 = np.array([(T[1] >= t).sum() for t in s])
line = s[np.nonzero(n0 <= 0.01 * np.arange(1, len(s) + 1))[0][-1]]
med = np.median(T[1])
print(f"positive line {line:.2f}: halves {(T[0] >= line).sum()} (shuffled {(T[1] >= line).sum()}); negative line {med:.2f}")
np.savez("truth.npz", line=line, med=med)
q = np.nonzero(side >= 0)[0]
to = T[0][2 * gid[q] + 1 - side[q]]                      # evidence of the half that does NOT contain the wafer
pos = q[to >= line]
prod = z["prod"]
print("positive wafers", len(pos), "lots", len(np.unique(gid[pos])), "products", len(np.unique(prod[pos])))
rng = np.random.default_rng(0)
neg = q[(to <= med) & np.isin(prod[q], np.unique(prod[pos]))]
neg = np.concatenate([rng.permutation(neg[prod[neg] == p])[:600] for p in np.unique(prod[pos])])
S, lab, pr = [], [], []
want = np.zeros(M.N, bool); want[pos] = True; want[neg] = True
isp = np.zeros(M.N, bool); isp[pos] = True
# read lot by lot (fast) instead of streaming the whole file
order = np.nonzero(want)[0]
cut = np.nonzero(np.diff(order) > 400)[0] + 1
for blk in np.split(order, cut):
    for k in range(0, len(blk), 1024):
        b = blk[k:k + 1024]
        if b[-1] - b[0] > 6000:
            parts = np.split(b, np.nonzero(np.diff(b) > 50)[0] + 1)
        else:
            parts = [b]
        for c in parts:
            x = M.read(c[0], c[-1] - c[0] + 1)[c - c[0]]
            hw = M.SHAPES[c, :2]
            for h, w in np.unique(hw, axis=0):
                j = (hw == (h, w)).all(1)
                y = M.native(x[j], h, w)
                f, v = (y == 2).astype(np.float32), (y > 0).astype(np.float32)
                res, var = resid(f, v)
                a, o, ch, _ = fold(res, var)
                S.append(np.stack([f.sum((1, 2)) / v.sum((1, 2)), acf(res, var), fft(res, var), ch.max(1), o.max(1), a.max(1)], 1))
                lab.append(isp[c[j]]); pr.append(prod[c[j]])
S, lab, pr = np.concatenate(S), np.concatenate(lab), np.concatenate(pr)
names = ["fail rate", "autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fold, four quadrants"]
keep = [p for p in np.unique(pr) if (lab & (pr == p)).sum() >= 10 and (~lab & (pr == p)).sum() >= 20]
w = np.array([min((lab & (pr == p)).sum(), (~lab & (pr == p)).sum()) for p in keep], float)
thr = np.quantile(S[~lab], 0.99, axis=0)
print("products with both", len(keep), "wafers + / -", lab.sum(), (~lab).sum())
for j, n in enumerate(names):
    A = []
    for p in keep:
        a, b = S[lab & (pr == p), j], S[~lab & (pr == p), j]
        o = np.concatenate([a, b]).argsort(kind="stable").argsort()
        A.append((o[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / len(a) / len(b))
    print(f"{n:22} AUC inside product {np.average(A, weights=w):.3f}   found at 1% false alarms {100 * (S[lab, j] > thr[j]).mean():.1f}%")
print(f"peak {peak():.2f} GB")
