"""Period constancy and bunching in time again, after merging lots that are copies of each other (one vote per set of copies)."""
from cap import cap

J = cap(0.7)
import numpy as np

import maps as M
from fold import resid

z = np.load("lots.npz")
T, A, AB, meta, gid, beg, prod = z["T"][0], z["ARG"][0], z["AB"], z["meta"], z["gid"], z["beg"], z["prod"]
grp = np.load("twin_groups_0.npz")["grp"]
F, V = np.load("pooled_F.npy", mmap_mode="r"), np.load("pooled_V.npy", mmap_mode="r")
off = np.load("pooled_idx.npz")["off"]
lo = np.minimum(T[0::2], T[1::2])
con = np.nonzero((A[0::2] == A[1::2]).all(1) & (lo >= 4))[0]
p_all = prod[beg[meta[::2, 0]]]
one = con[np.unique(grp[con], return_index=True)[1]]               # one lot per set of copies
print(f"confirmed lots {len(con)}, after merging copies {len(one)}, products {len(np.unique(p_all[one]))}, wafers {int(meta[2 * one, 2].sum() + meta[2 * one + 1, 2].sum())}")
per = AB[A[2 * one, 0]]
fam = lambda x, y: all(max(i, j) % min(i, j) == 0 for i, j in zip(x, y))
S = {True: [], False: []}
byp = {}
for i in range(len(one)):
    for j in range(i):
        s = p_all[one[i]] == p_all[one[j]]
        v = ((per[i] == per[j]).all(), fam(per[i], per[j]))
        S[s].append(v)
        if s:
            byp.setdefault(p_all[one[i]], []).append(v)
for s, n in ((True, "same product"), (False, "other products")):
    a = np.array(S[s], float)
    print(f"{n:15} pairs {len(a):6}: same period {100 * a[:, 0].mean():.1f}%, same or multiple {100 * a[:, 1].mean():.1f}%")
m = np.array([np.mean(v, 0) for v in byp.values()])
print(f"one vote per product ({len(m)} products with 2+ separate lots): same period {100 * m[:, 0].mean():.0f}%, same or multiple {100 * m[:, 1].mean():.0f}%")
rng, rows = np.random.default_rng(0), []
runs = lambda x: int((np.diff(np.r_[0, x.astype(int), 0]) == 1).sum())
print("product | lattice | separate lots | affected | kill rate there | runs seen vs expected (p)")
for p in np.unique(p_all[con]):
    c = con[p_all[con] == p]
    cells, n = np.unique(A[2 * c], axis=0, return_counts=True)
    k, pos = cells[n.argmax()]
    a, b = AB[k]
    L = np.nonzero(p_all == p)[0]
    L = L[np.sort(np.unique(grp[L], return_index=True)[1])]
    if len(L) < 8:
        continue
    h, w = M.SHAPES[beg[meta[2 * L[0], 0]], :2]
    on = (np.arange(h) % a == pos // b)[:, None] & (np.arange(w) % b == pos % b)[None]
    hit, kill = [], []
    for l in L:
        f = sum(F[off[2 * l + u]:off[2 * l + u + 1]].reshape(h, w).astype(np.float32) for u in (0, 1))
        v = sum(V[off[2 * l + u]:off[2 * l + u + 1]].reshape(h, w).astype(np.float32) for u in (0, 1))
        r, s = resid(f[None], v[None])
        hit.append(r[0][on].sum() / np.sqrt(s[0][on].sum()) >= 6 and r[0][on].sum() / v[on].sum() >= 0.03); kill.append(f[on].sum() / v[on].sum())
    hit, kill = np.array(hit), np.array(kill)
    sh = np.array([runs(rng.permutation(hit)) for _ in range(2000)])
    rows.append((len(L), hit.sum(), hit.mean(), (sh <= runs(hit)).mean()))
    print(f"{h:3}x{w:<3} | {a}x{b} | {len(L):5} | {hit.sum():4} ({100 * hit.mean():5.1f}%) | {100 * np.median(kill[hit]) if hit.any() else 0:4.0f}% | {runs(hit)} vs {sh.mean():.1f} (p={rows[-1][3]:.3f})")
r = np.array(rows)
t = (r[:, 1] >= 3) & (r[:, 2] < .8)
print(f"separate affected lots {int(r[:, 1].sum())}; testable products {t.sum()}, bunched in time at p<=0.01: {(r[t, 3] <= .01).sum()}, at p<=0.05: {(r[t, 3] <= .05).sum()}")
