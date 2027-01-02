"""G3: the trained networks on REAL repeats (truth from the other half of the lot), products they never saw. usage: real_nets.py FOLD DEVICE MAXGRID STEPS SEEDS"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys

FOLD, DEV, MAXG, STEPS, SEEDS = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), [int(s) for s in sys.argv[5].split(",")]
sys.argv = [sys.argv[0], "gap", "0", "0", "0", DEV]
import numpy as np
import torch

src = open("nets.py", encoding="utf-8").read().split("t0, rng = time.time()")[0]
ns = {}
exec(compile(src, "nets.py", "exec"), ns)                   # only the network definition, in its own namespace
Net = ns["Net"]
import maps as M
from detect import acf, fft
from fold import fold, resid

z, t = np.load("lots.npz"), np.load("truth.npz")
T, side, gid, prod = z["T"], z["side"], z["gid"], z["prod"]
half = np.random.default_rng(7).permutation(prod.max() + 1) % 2
q = np.nonzero((side >= 0) & (half[prod] == FOLD) & (M.SHAPES[:, 0] <= MAXG) & (M.SHAPES[:, 1] <= MAXG))[0]
to = T[0][2 * gid[q] + 1 - side[q]]
pos = q[to >= t["line"]]
rng = np.random.default_rng(0)
neg = q[(to <= t["med"]) & np.isin(prod[q], np.unique(prod[pos]))]
neg = np.concatenate([rng.permutation(neg[prod[neg] == p])[:400] for p in np.unique(prod[pos])])
nets = {}
for a in ("gap", "lag", "fold"):
    for s in SEEDS:
        f = f"net_{a}_s{s}_f{FOLD}_{STEPS}.pt"
        if os.path.exists(f):
            nets[a, s] = Net(a).to(DEV).eval()
            nets[a, s].load_state_dict(torch.load(f, map_location=DEV))
S, lab, pr = [], [], []
isp = np.zeros(M.N, bool); isp[pos] = True
order = np.sort(np.concatenate([pos, neg]))
for c in np.split(order, np.nonzero(np.diff(order) > 60)[0] + 1):
    x = M.read(c[0], c[-1] - c[0] + 1)[c - c[0]]
    hw = M.SHAPES[c, :2]
    for h, w in np.unique(hw, axis=0):
        j = np.nonzero((hw == (h, w)).all(1))[0]
        for j in np.array_split(j, len(j) // 256 + 1):
            y = M.native(x[j], h, w)
            f, v = (y == 2).astype(np.float32), (y > 0).astype(np.float32)
            res, var = resid(f, v)
            a, o, ch, _ = fold(res, var)
            row = [f.sum((1, 2)) / v.sum((1, 2)), acf(res, var), fft(res, var), ch.max(1), o.max(1)]
            with torch.no_grad():
                tf, tv = torch.from_numpy(f[:, None]).to(DEV), torch.from_numpy(v[:, None]).to(DEV)
                row += [n(tf, tv).cpu().numpy() for n in nets.values()]
            S.append(np.stack(row, 1)); lab.append(isp[c[j]]); pr.append(prod[c[j]])
S, lab, pr = np.concatenate(S), np.concatenate(lab), np.concatenate(pr)
keep = [p for p in np.unique(pr) if (lab & (pr == p)).sum() >= 5 and (~lab & (pr == p)).sum() >= 20]
w = np.array([min((lab & (pr == p)).sum(), (~lab & (pr == p)).sum()) for p in keep], float)
thr = np.quantile(S[~lab], 0.99, axis=0)
print(f"fold {FOLD}: products {len(keep)}, wafers + {lab.sum()} / - {(~lab).sum()}")
for j, n in enumerate(["fail rate", "autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer"] + [f"net {a} s{s}" for a, s in nets]):
    A = []
    for p in keep:
        a, b = S[lab & (pr == p), j], S[~lab & (pr == p), j]
        o = np.concatenate([a, b]).argsort(kind="stable").argsort()
        A.append((o[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / len(a) / len(b))
    print(f"RESULT {n:20} AUC inside product {np.average(A, weights=w):.3f}   found at 1% false alarms {100 * (S[lab, j] > thr[j]).mean():.1f}%")
