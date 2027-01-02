"""Is a repeat there in every lot of the product (by design) or only for a while (an event)? For each product with confirmed lots, take its most frequent lattice
and measure, in every lot of that product in file order, the fail rate on the lattice minus the rate expected from the neighbourhood."""
from cap import cap

J = cap(0.7)
import numpy as np

import maps as M
from fold import resid

z = np.load("lots.npz")
T, A, AB, meta, gid, beg, prod = z["T"][0], z["ARG"][0], z["AB"], z["meta"], z["gid"], z["beg"], z["prod"]
F, V = np.load("pooled_F.npy", mmap_mode="r"), np.load("pooled_V.npy", mmap_mode="r")
off = np.load("pooled_idx.npz")["off"]
lo = np.minimum(T[0::2], T[1::2])
con = np.nonzero((A[0::2] == A[1::2]).all(1) & (lo >= 4))[0]
p_all = prod[beg[meta[::2, 0]]]
rng = np.random.default_rng(0)
print("product (rows, columns, dies) | lattice | lots | affected | share | kill rate on the lattice in affected lots | runs of affected lots: seen, expected if shuffled (p)")
tot = dict(always=0, event=0, rest=0)
rows = []
for p in np.unique(p_all[con]):
    c = con[p_all[con] == p]
    cells, n = np.unique(A[2 * c], axis=0, return_counts=True)
    k, pos = cells[n.argmax()]
    a, b = AB[k]
    L = np.nonzero(p_all == p)[0]                                       # all lots of this product, in file order
    h, w = M.SHAPES[beg[meta[2 * L[0], 0]], :2]
    on = (np.arange(h) % a == pos // b)[:, None] & (np.arange(w) % b == pos % b)[None]
    ex, zz, kill = [], [], []
    for l in L:
        f = sum(F[off[2 * l + u]:off[2 * l + u + 1]].reshape(h, w).astype(np.float32) for u in (0, 1))
        v = sum(V[off[2 * l + u]:off[2 * l + u + 1]].reshape(h, w).astype(np.float32) for u in (0, 1))
        r, s = resid(f[None], v[None])
        ex.append(r[0][on].sum() / v[on].sum()); zz.append(r[0][on].sum() / np.sqrt(s[0][on].sum())); kill.append(f[on].sum() / v[on].sum())
    ex, zz, kill = map(np.array, (ex, zz, kill))
    hit = (zz >= 6) & (ex >= 0.03)
    runs = lambda x: int((np.diff(np.r_[0, x.astype(int), 0]) == 1).sum())
    sh = np.array([runs(rng.permutation(hit)) for _ in range(2000)])
    pv = (sh <= runs(hit)).mean()
    rows.append((len(L), hit.sum(), hit.mean(), np.median(kill[hit]) if hit.any() else 0, runs(hit), sh.mean(), pv))
    if len(L) >= 8:
        print(f"{h:3}x{w:<3}{int(M.SHAPES[beg[meta[2 * L[0], 0]], 2]):5} | {a}x{b} | {len(L):5} | {hit.sum():4} | {100 * hit.mean():5.1f}% | {100 * rows[-1][3]:4.0f}% | {runs(hit)} vs {sh.mean():.1f} (p={pv:.3f})")
r = np.array(rows, float)
big = r[:, 0] >= 8
print(f"products {len(r)}, with at least 8 lots {big.sum()}: in at least 80 % of their lots {(r[big, 2] >= .8).sum()}, in less than half {(r[big, 2] < .5).sum()}")
m = big & (r[:, 1] >= 3) & (r[:, 2] < .8)
print(f"products where the time order can be tested (3+ affected lots, under 80 %): {m.sum()}, affected lots bunched together (p<=0.01): {(r[m, 6] <= .01).sum()}")
