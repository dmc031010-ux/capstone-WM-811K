"""P1: kill probability needed to find half of the planted repeats (d50), by number of dies. usage: strata.py SEEDS DEVICE"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import json
import sys
import time

SEEDS, DEV = [int(s) for s in sys.argv[1].split(",")], sys.argv[2]
import numpy as np
import torch

sys.argv = ["nets.py", "gap", "0", "0", "0", DEV]
ns = {}
exec(compile(open("nets.py", encoding="utf-8").read().split("t0, rng = time.time()")[0], "nets.py", "exec"), ns)
Net = ns["Net"]
from fold import fold, resid
from inject import load, lots_ok, plant

t0 = time.time()
D = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9])
prod, beg, end, ok, gid = lots_ok()
half = np.random.default_rng(7).permutation(int(np.load("lots.npz")["prod"].max()) + 1) % 2
names, rows = ["known fold", "gap", "lag", "fold"], []
for f in (0, 1):
    te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == f))[0])[400:900]          # lots not used in the main test
    TE = load(te, beg, end, gid, 5, np.random.default_rng(6))
    rng = np.random.default_rng(3)
    nets = {(a, s): Net(a).to(DEV).eval() for a in names[1:] for s in SEEDS}
    for (a, s), n in nets.items():
        n.load_state_dict(torch.load(f"runs/s{s}_f{f}_4000_{a}.pt", map_location=DEV, weights_only=True))
    for x in (v[1] for v in TE.values()):
        v = (x > 0).astype(np.float32)
        size = v.sum((1, 2))
        for i, d in enumerate(D):
            for y, m in zip((1, 0), plant(x, np.full(len(x), d), rng)[:2]):
                m = m.astype(np.float32)
                sc = [np.repeat(fold(*resid(m, v))[1].max(1)[None], len(SEEDS), 0)]
                with torch.no_grad():
                    tm, tv = (torch.from_numpy(q[:, None]).to(DEV) for q in (m, v))
                    for a in names[1:]:
                        sc.append(np.stack([nets[a, s](tm, tv).cpu().numpy() for s in SEEDS]))
                rows.append(np.concatenate([np.stack([np.full(len(x), q) for q in (f, i, y)]), size[None], np.stack(sc, 1).reshape(len(SEEDS) * 4, -1)]))
R = np.concatenate(rows, 1)
out = {}
print(f"{R.shape[1]} maps [{time.time() - t0:.0f}s]\nd50 by number of dies (lower is better), mean over seeds and directions")
for lo, hi in ((0, 600), (600, 1200), (1200, 2400), (2400, 9999)):
    b = (R[3] >= lo) & (R[3] < hi)
    res = []
    for k in range(4):
        v50 = []
        for s in range(len(SEEDS)):
            for f in (0, 1):
                u = b & (R[0] == f)
                c = R[4 + 4 * s + k]
                line = np.quantile(c[u & (R[2] == 0)], 0.99)
                r = np.array([(c[u & (R[2] == 1) & (R[1] == i)] > line).mean() for i in range(len(D))])
                r = np.maximum.accumulate(r)
                v50.append(np.interp(0.5, r, D) if r[-1] >= 0.5 else np.nan)
        res.append(float(np.nanmean(v50)))
    out[f"{lo}-{hi}"] = dict(zip(names, res), wafers=int(b.sum() // (2 * len(D))))
    print(f"  dies {lo:5}-{hi:5} wafers {int(b.sum() // (2 * len(D))):5}  " + "  ".join(f"{n} {r:.3f}" for n, r in zip(names, res)) + f"   gap/fold {res[1] / res[3]:.2f}")
json.dump(out, open("runs/strata.json", "w"), indent=1)
