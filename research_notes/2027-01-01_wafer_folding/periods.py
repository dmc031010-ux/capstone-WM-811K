"""Is the period a constant of the product? 204 lots whose two halves named the same lattice; compare lots of the same product with lots of different products."""
import numpy as np

z = np.load("lots.npz")
T, A, AB, meta, gid, beg, prod = z["T"][0], z["ARG"][0], z["AB"], z["meta"], z["gid"], z["beg"], z["prod"]
import maps as M
lo = np.minimum(T[0::2], T[1::2])
c = np.nonzero((A[0::2] == A[1::2]).all(1) & (lo >= 4))[0]
g = meta[2 * c, 0]
p = prod[beg[g]]
per = AB[A[2 * c, 0]]
pos = np.stack([A[2 * c, 1] // per[:, 1], A[2 * c, 1] % per[:, 1]], 1)
fam = lambda x, y: all(max(i, j) % min(i, j) == 0 for i, j in zip(x, y))        # one period divides the other in both directions
same = {k: [0, 0, 0, 0] for k in ("same product", "other product")}
for i in range(len(c)):
    for j in range(i):
        k = same["same product" if p[i] == p[j] else "other product"]
        k[0] += 1; k[1] += (per[i] == per[j]).all(); k[2] += fam(per[i], per[j]); k[3] += (per[i] == per[j]).all() and (pos[i] == pos[j]).all()
for k, v in same.items():
    print(f"{k:14} lot pairs {v[0]:6}  same period {100 * v[1] / v[0]:.1f}%  same or multiple {100 * v[2] / v[0]:.1f}%  same period and same position {100 * v[3] / v[0]:.1f}%")
# the same, one vote per product so that big products do not dominate
r = []
for q in np.unique(p):
    i = np.nonzero(p == q)[0]
    if len(i) >= 2:
        w = [((per[a] == per[b]).all(), fam(per[a], per[b])) for n, a in enumerate(i) for b in i[:n]]
        r.append([len(i), np.mean([x[0] for x in w]), np.mean([x[1] for x in w]), len({tuple(x) for x in pos[i].tolist()})])
        print("  product", M.SHAPES[beg[g[i[0]]]].tolist(), "lots", len(i), "periods", {str(tuple(int(v) for v in u)): int(n) for u, n in zip(*np.unique(per[i], axis=0, return_counts=True))}, "different positions", r[-1][3])
r = np.array(r)
print(f"products with 2+ lots: {len(r)}; mean over products: same period {100 * r[:, 1].mean():.0f}%, same or multiple {100 * r[:, 2].mean():.0f}%")
o = beg[g][np.argsort(beg[g])]
print("confirmed lots along the file (tenths):", np.histogram(beg[g], bins=10, range=(0, M.N))[0].tolist())
