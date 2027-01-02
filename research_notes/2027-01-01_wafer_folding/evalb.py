"""Gates B2 and B3 on REAL weak repeats (evidence of the other half between 4 and the strong line 6.95; never scored before).
B2: the lattice a method names from ONE wafer is looked up in the OTHER half of the lot; confirmed if it holds at least half of the best evidence there.
B3: share of these wafers found when 1 % of the wafers from repeat-free lots of the same products raise an alarm.
usage: evalb.py STEPS SEEDS DEVICE [low high]"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import json
import pickle
import sys
import time

STEPS, SEEDS, DEV = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
LO, HI = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (4.0, None)
sys.argv = ["nets_b.py", "98", "0", "1", DEV]
import numpy as np
import torch

ns = {}
exec(compile(open("nets_b.py", encoding="utf-8").read().split("t0, rng = time.time()")[0], "nets_b.py", "exec"), ns)
Net, quarters, CELL = ns["Net"], ns["quarters"], ns["CELL"]
import maps as M
from detect import acf, fft
from fold import fold, resid

t0 = time.time()
z, tr = np.load("lots.npz"), np.load("truth.npz")
HI = float(tr["line"]) if HI is None else HI
T, meta, side, gid, beg, end, prod = z["T"][0], z["meta"], z["side"], z["gid"], z["beg"], z["end"], z["prod"]
half = np.random.default_rng(7).permutation(int(prod.max()) + 1) % 2
g0 = meta[::2, 0]
small = (M.SHAPES[beg[g0], :2] <= 64).all(1)
t2 = T.reshape(-1, 2)
band = ((t2 >= LO) & (t2 < HI)).any(1) & small
lotp = prod[beg[g0]]
quiet = np.nonzero((t2 <= tr["med"]).all(1) & small & np.isin(lotp, np.unique(lotp[band])))[0]
rng = np.random.default_rng(0)
quiet = np.concatenate([rng.permutation(quiet[lotp[quiet] == p])[:25] for p in np.unique(lotp[quiet])])
lots = np.concatenate([np.nonzero(band)[0], quiet])[::int(os.environ.get("EVERY", 1))]           # EVERY: smoke test on every n-th lot
print(f"weak lots {band.sum()}, repeat-free lots of the same products {len(quiet)}", flush=True)
nets, trees = {}, {}
for s in SEEDS:
    for f in (0, 1):
        nets[s, f] = {a: Net(a).to(DEV).eval() for a in ("gap", "cell")}
        for a, n in nets[s, f].items():
            n.load_state_dict(torch.load(f"runs_b/s{s}_f{f}_{STEPS}_{a}.pt", map_location=DEV, weights_only=True))
        trees[s, f] = pickle.load(open(f"runs_b/s{s}_f{f}_{STEPS}_tree.pkl", "rb"))
cols = ["autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fail rate"]
rows, conf = [], []
for l in lots:
    g = g0[l]
    h, w = M.SHAPES[beg[g], :2] if gid[beg[g]] == l else M.SHAPES[np.nonzero(gid == l)[0][0], :2]
    q = np.arange(beg[g], end[g]); q = q[gid[q] == l]
    x = M.native(M.read(beg[g], end[g] - beg[g])[q - beg[g]], h, w)
    fl, v = (x == 2).astype(np.float32), (x > 0).astype(np.float32)
    res, var = resid(fl, v)
    _, o, c, _ = fold(res, var)
    simple = np.stack([acf(res, var), fft(res, var), c.max(1), o.max(1), fl.sum((1, 2)) / v.sum((1, 2))], 1)
    X = np.concatenate([simple, v.sum((1, 2))[:, None], np.full((len(q), 1), h), np.full((len(q), 1), w)], 1)
    s2 = side[q]
    with torch.no_grad():
        up = lambda a: torch.from_numpy(a[:, None].astype(np.float32)).to(DEV)
        S, V = quarters(up(res))[:, 0], quarters(up(var))[:, 0]
        whole = (S.sum(-1) / V.sum(-1).clamp_min(.5).sqrt()).argmax(1).cpu().numpy()
        weak4 = (S / V.clamp_min(.5).sqrt()).amin(-1).argmax(1).cpu().numpy()
        F2 = np.stack([fl[s2 == u].sum(0) for u in (0, 1)]); V2 = np.stack([v[s2 == u].sum(0) for u in (0, 1)])
        r2, a2 = resid(F2, V2)
        ev = (quarters(up(r2))[:, 0] / quarters(up(a2))[:, 0].clamp_min(.5).sqrt()).amin(-1).cpu().numpy()       # (2 halves, 1295 cells)
        best = ev.max(1)
        out, pick = {}, {"fold, whole wafer": whole, "fold, four quadrants": weak4, "random cell": rng.integers(len(CELL), size=len(q))}
        fd = half[lotp[l]]
        for sd in SEEDS:
            for a, n in nets[sd, fd].items():
                lg, cc = n(up(fl), up(v))
                out[a, sd] = lg.cpu().numpy()
                if cc is not None:
                    pick[f"cell s{sd}"] = cc.argmax(1).cpu().numpy()
            out["tree", sd] = trees[sd, fd].decision_function(X)
    e = t2[l][1 - s2]                                             # evidence in the half without the wafer
    lab = np.where((e >= LO) & (e < HI) & band[l], 1, np.where((t2[l] <= tr["med"]).all(), 0, -1))
    for k in range(len(q)):
        if lab[k] >= 0:
            rows.append([lab[k], fd, lotp[l], l] + list(simple[k]) + [out[a, sd][k] for sd in SEEDS for a in ("tree", "gap", "cell")])
        if lab[k] == 1:
            b = 1 - s2[k]
            conf.append([fd, l] + [ev[b, p[k]] >= best[b] / 2 for p in pick.values()])
rows, conf = np.array(rows, float), np.array(conf, float)
R = {"B2": {}, "B3": {}}
print(f"wafers + {int((rows[:, 0] == 1).sum())} / - {int((rows[:, 0] == 0).sum())} [{time.time() - t0:.0f}s]")
print("B2  lattice named from one wafer, confirmed by the other half of the lot (%)      direction 0   direction 1")
for j, n in enumerate(pick):
    r = [100 * conf[conf[:, 0] == f, 2 + j].mean() for f in (0, 1)]
    R["B2"][n] = r
    print(f"  {n:24} {r[0]:8.1f} {r[1]:8.1f}")
print("B3  weak repeats found at 1 % false alarms (%), and AUC against wafers of the same product with a similar fail rate")
cn = cols + [f"{a} s{sd}" for sd in SEEDS for a in ("known tools + trees", "gap", "cell")]
for j, n in enumerate(cn):
    r, u = [], []
    for f in (0, 1):
        d = rows[rows[:, 1] == f]
        p, m = d[d[:, 0] == 1], d[d[:, 0] == 0]
        r.append(100 * (p[:, 4 + j] > np.quantile(m[:, 4 + j], 0.99)).mean())
        hit = tot = 0
        for pr in np.unique(p[:, 2]):
            a, b = p[p[:, 2] == pr], m[m[:, 2] == pr]
            near = np.abs(np.log(a[:, None, 8] / b[None, :, 8])) < 0.1
            cmp = (a[:, None, 4 + j] > b[None, :, 4 + j]) + 0.5 * (a[:, None, 4 + j] == b[None, :, 4 + j])
            k = near.sum(1) > 0
            if k.any():
                hit += ((cmp * near).sum(1)[k] / near.sum(1)[k]).sum(); tot += k.sum()
        u.append(hit / max(tot, 1))
    R["B3"][n] = r + u
    print(f"  {n:24} {r[0]:8.1f} {r[1]:8.1f}     AUC {u[0]:.3f} {u[1]:.3f}")
json.dump(R, open(f"runs_b/real_{STEPS}_{LO}_{HI:.2f}.json", "w"), indent=1)
print(f"done [{time.time() - t0:.0f}s]")
