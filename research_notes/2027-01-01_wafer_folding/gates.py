"""Gates A and B on wafer_scan.npz, plus what the repeating wafers look like (labels, products, periods)."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
from cap import cap

J = cap(1.6)
import numpy as np

import maps as M

z = np.load("wafer_scan.npz")
T, ARG, AB = z["T"], z["ARG"], z["AB"]
ok = ~np.isnan(T[0])
code = M.SHAPES[:, 0].astype(np.int64) * 10 ** 9 + M.SHAPES[:, 1] * 10 ** 6 + M.SHAPES[:, 2]
print("wafers scanned", ok.sum())
print("line   real   control   ratio   share of wafers")
for t in (2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0, 5.0, 6.0):
    r, c = (T[0] > t).sum(), (T[1] > t).sum()
    print(f"{t:4.2f} {r:7d} {c:8d} {r / max(c, 1):7.1f}   {100 * r / ok.sum():.3f}%")
# the line: lowest value where the control rate is at most 1 in 20,000
grid = np.arange(2, 8, 0.05)
line = grid[[(T[1] > t).sum() <= ok.sum() / 20000 for t in grid].index(True)]
hit = T[0] > line
print(f"line used {line:.2f}: real {hit.sum()}, control {(T[1] > line).sum()}")
print("GATE A", "PASS" if hit.sum() >= 500 and hit.sum() >= 5 * max(1, (T[1] > line).sum()) else "FAIL")
per = ARG[0][:, 0]
lots = np.unique(M.LOT, return_inverse=True)[1]
half = np.random.default_rng(0).integers(0, 2, lots.max() + 1)[lots]
P = {}
for p in np.unique(code[hit]):
    q = hit & (code == p)
    a, b = (np.bincount(per[q & (half == k)], minlength=len(AB)) for k in (0, 1))
    if min(a.sum(), b.sum()) >= 5:
        P[p] = tuple(AB[a.argmax()]), tuple(AB[b.argmax()]), a.sum(), b.sum(), a.max() / a.sum(), b.max() / b.sum(), len(np.unique(lots[q])), (ok & (code == p)).sum()
same = sum(v[0] == v[1] for v in P.values())
print(f"products with >=5 repeating wafers in each half of the lots: {len(P)}, same period {same} ({100 * same / max(1, len(P)):.0f}%)")
print("GATE B", "PASS" if P and same / len(P) >= 0.7 else "FAIL")
rng = np.random.default_rng(1)
allp = per[hit]
print("chance of agreeing if every product drew its period from the pooled distribution: %.2f" % ((np.bincount(allp) / len(allp)) ** 2).sum())
print("grid(h,w,dies)        period half1 half2  wafers  lots  of scanned")
for p, v in sorted(P.items(), key=lambda r: -(r[1][2] + r[1][3]))[:45]:
    print(f"{p // 10 ** 9:3d} {p // 10 ** 6 % 1000:3d} {p % 10 ** 6:5d}   {str(tuple(int(i) for i in v[0])):8} {str(tuple(int(i) for i in v[1])):8} {v[2]:5d}+{v[3]:<5d} {v[4]:.2f} {v[5]:.2f} {v[6]:5d} {v[7]:7d}")
names = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
lab = M.LABELS
print("label of repeating wafers:", {n: int((hit & (lab == i)).sum()) for i, n in enumerate(names)}, "no label", int((hit & (lab < 0)).sum()))
print("share among scanned wafers of each label (%):", {n: round(100 * float((hit & (lab == i)).sum() / max(1, (ok & (lab == i)).sum())), 3) for i, n in enumerate(names)})
np.save("hit.npy", np.nonzero(hit)[0])
