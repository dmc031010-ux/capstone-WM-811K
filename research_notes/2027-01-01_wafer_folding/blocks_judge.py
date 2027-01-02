"""Gates G1 and G2 of blocks.py (written there before running)."""
import numpy as np

import maps as M
from fold import AB

z, b = np.load("lots.npz"), np.load("blocks.npz")
T, A, meta, beg, prod = z["T"][0], z["ARG"][0], z["meta"], z["beg"], z["prod"]
C, W, cnt, lotp = b["C"], b["W"], b["cnt"], b["lotp"]
g0 = meta[::2, 0]
size = np.zeros((C.shape[1], 2), int); size[prod[beg[g0]]] = M.SHAPES[beg[g0], :2]
PH = [(a, p) for a in range(2, 9) for p in range(a)]


def profile(c, w):
    """correlation per border minus the mean of the 4 borders on each side, in robust sd units"""
    r = c / np.maximum(w, 1e-9)
    n = len(r)
    s = np.array([np.average(np.delete(r[max(0, i - 4):i + 5], min(i, 4)), weights=np.delete(w[max(0, i - 4):i + 5], min(i, 4)) + 1e-9) for i in range(n)])
    d = (r - s)[2:-2]                                              # the outermost borders hold almost no dies
    return r, d / max(1.4826 * np.median(np.abs(d - np.median(d))), 1e-9)


def search(d, perm):
    d = d[perm]
    s = np.array([-d[(np.arange(len(d)) % a) == p].sum() / np.sqrt(((np.arange(len(d)) % a) == p).sum()) for a, p in PH])
    return s.max(), int(s.argmax())


rng = np.random.default_rng(0)
ok = np.nonzero((cnt.min(1) >= 200) & (size.min(1) >= 20))[0]
print(f"products with at least 200 wafers in each half and at least 20 rows and columns: {len(ok)}")
R = np.zeros((21, 2, len(ok), 2, 2))
for ax in (0, 1):
    for i, p in enumerate(ok):
        n = size[p, ax] - 1
        d = [profile(C[ax, p, u, :n], W[ax, p, u, :n])[1] for u in (0, 1)]
        for c in range(21):
            pm = np.arange(len(d[0])) if c == 0 else rng.permutation(len(d[0]))
            for u in (0, 1):
                R[c, ax, i, u] = search(d[u], pm)
same, low = R[..., 0, 1] == R[..., 1, 1], R[..., 0].min(-1)
print("G1 | both halves name the same period and phase: regular spacing vs random order (mean, max of 20)")
for t in (0, 2, 3, 4, 5, 6, 8, 10):
    k = (same & (low >= t)).sum((1, 2))
    print(f"   line {t:2}: {k[0]:3} vs {k[1:].mean():5.1f} (max {k[1:].max()})    rows {(same & (low >= t))[0, 0].sum():3}  columns {(same & (low >= t))[0, 1].sum():3}")
lot2 = (A[0::2] == A[1::2]).all(1) & (np.minimum(T[0::2], T[1::2]) >= 4)
f1 = {}
for l in np.nonzero(lot2)[0]:
    f1.setdefault(int(lotp[l]), []).append(AB[int(A[2 * l, 0])])
for t in (3, 4, 5):
    pairs = [(int(ok[i]), ax, PH[int(R[0, ax, i, 0, 1])][0]) for ax in (0, 1) for i in range(len(ok)) if same[0, ax, i] and low[0, ax, i] >= t and int(ok[i]) in f1]
    if not pairs:
        continue
    fit = lambda a, per, ax: np.mean([q[ax] % a == 0 for q in per])
    real = np.mean([fit(a, f1[p], ax) >= .5 for p, ax, a in pairs])
    keys = list(f1)
    null = [np.mean([fit(a, f1[keys[rng.integers(len(keys))]], ax) >= .5 for p, ax, a in pairs]) for _ in range(500)]
    print(f"G2 | line {t}: {len(pairs)} product directions with an F1 repeat; F1 period is a multiple of the block period in {100 * real:.0f} %, shuffled products {100 * np.mean(null):.0f} %")
print("strongest products: size, direction, period, phase, strength per half, folded correlation (half 0 | half 1), F1 periods")
o = np.argsort(-(low[0] * same[0]).ravel())[:24]
for k in o:
    ax, i = divmod(int(k), len(ok))
    p, n = ok[i], size[ok[i], ax] - 1
    a, ph = PH[int(R[0, ax, i, 0, 1])]
    fo = []
    for u in (0, 1):
        r = profile(C[ax, p, u, :n], W[ax, p, u, :n])[0][2:-2]
        fo.append(" ".join(f"{r[(np.arange(len(r)) - ph) % a == q].mean():.3f}" for q in range(a)))
    print(f"  {size[p, 0]}x{size[p, 1]} {'rows' if ax == 0 else 'cols'} period {a} strength {R[0, ax, i, 0, 0]:.1f}/{R[0, ax, i, 1, 0]:.1f} | {fo[0]} | {fo[1]} | F1 {sorted(set(f1.get(int(p), [])))[:4]}")
