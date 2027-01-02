"""Prediction P1 of 사전등록_2.md (not a gate) for the second version: kill probability needed to find half of the planted repeats (d50), by number of dies.
Predicted: d50 of the average+max network divided by d50 of the folding network GROWS with the number of dies. usage: strata_b.py SEEDS DEVICE"""
import json
import sys
import time

SEEDS, DEV = [int(s) for s in sys.argv[1].split(",")], sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
sys.argv = ["nets_b.py", "98", "0", "1", DEV]
import numpy as np
import torch

ns = {}
exec(compile(open("nets_b.py", encoding="utf-8").read().split("t0, rng = time.time()")[0], "nets_b.py", "exec"), ns)
Net, plant, quarters, SEG, load, lots_ok, resid = (ns[k] for k in ("Net", "plant", "quarters", "SEG", "load", "lots_ok", "resid"))
t0 = time.time()
D = np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.65, 0.9])
prod, beg, end, ok, gid = lots_ok()
half = np.random.default_rng(7).permutation(int(np.load("lots.npz")["prod"].max()) + 1) % 2
names, rows = ["known fold", "chi2", "gap", "cell"], []
d1 = SEG.sum(0) - 1
torch.manual_seed(777)
for f in (0, 1):
    te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == f))[0])[400:900]          # lots not used in the main test
    TE = load(te, beg, end, gid, 3, np.random.default_rng(6))
    nets = {(a, s): Net(a).to(DEV).eval() for a in names[2:] for s in SEEDS}
    for (a, s), n in nets.items():
        n.load_state_dict(torch.load(f"runs_b/s{s}_f{f}_{STEPS}_{a}.pt", map_location=DEV, weights_only=True))
    for x in (v[1] for v in TE.values()):
        xt = torch.from_numpy(x).to(DEV)
        v = (x > 0).astype(np.float32)
        size = v.sum((1, 2))
        for i, d in enumerate(D):
            for y, m in zip((1, 0), plant(xt, torch.full((len(x),), float(d), device=DEV))[:2]):
                m = m.float()
                res, var = (torch.from_numpy(q[:, None].astype(np.float32)).to(DEV) for q in resid(m.cpu().numpy(), v))
                with torch.no_grad():
                    S, V = quarters(res)[:, 0].sum(-1), quarters(var)[:, 0].sum(-1)
                    z = S / V.clamp_min(.5).sqrt()
                    chi = ((((z ** 2) @ SEG / d1) ** (1 / 3) - (1 - 2 / (9 * d1))) / (2 / (9 * d1)).sqrt()).max(1)[0]
                    sc = [np.repeat(q.cpu().numpy()[None], len(SEEDS), 0) for q in (z.max(1)[0], chi)]
                    tv = (xt > 0)[:, None].float()
                    for a in names[2:]:
                        sc.append(np.stack([nets[a, s](m[:, None], tv)[0].cpu().numpy() for s in SEEDS]))
                rows.append(np.concatenate([np.stack([np.full(len(x), q) for q in (f, i, y)]), size[None], np.stack(sc, 1).reshape(len(SEEDS) * 4, -1)]))
R = np.concatenate(rows, 1)
out = {}
print(f"{R.shape[1]} maps [{time.time() - t0:.0f}s]\nd50 by number of dies (lower is better), mean over seeds and directions; last column: each run's ratio")
for lo, hi in ((0, 600), (600, 1200), (1200, 2400), (2400, 9999)):
    b = (R[3] >= lo) & (R[3] < hi)
    v50 = np.full((4, len(SEEDS), 2), np.nan)
    for k in range(4):
        for s in range(len(SEEDS)):
            for f in (0, 1):
                u = b & (R[0] == f)
                c = R[4 + 4 * s + k]
                if (u & (R[2] == 0)).sum() < 200:
                    continue
                line = np.quantile(c[u & (R[2] == 0)], 0.99)
                r = np.maximum.accumulate(np.array([(c[u & (R[2] == 1) & (R[1] == i)] > line).mean() for i in range(len(D))]))
                v50[k, s, f] = np.interp(0.5, r, D) if r[-1] >= 0.5 else np.nan
    m = np.nanmean(v50, (1, 2)); ratio = v50[2] / v50[3]
    out[f"{lo}-{hi}"] = dict(zip(names, map(float, m)), ratio=float(np.nanmean(ratio)), wafers=int(b.sum() // (2 * len(D))))
    print(f"  dies {lo:5}-{hi:5} wafers {int(b.sum() // (2 * len(D))):5}  " + "  ".join(f"{n} {r:.3f}" for n, r in zip(names, m)) + f"   gap/cell {np.nanmean(ratio):.2f}   " + " ".join(f"{q:.2f}" for q in ratio.ravel()))
json.dump(out, open("runs_b/strata.json", "w"), indent=1)
print(f"[{time.time() - t0:.0f}s]")
