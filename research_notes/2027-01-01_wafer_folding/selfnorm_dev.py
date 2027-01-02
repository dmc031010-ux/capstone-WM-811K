"""Development only (training products). Self-normalised folding: a cell's sum is divided by the spread ACROSS its repeats (lattice columns, lattice rows), not only by the
binomial spread, so one scratch, one dead column or one cluster that happens to sit on the lattice counts once. Computed by fold, square, fold."""
import os
import sys
import time
os.environ["DEVSET"] = "1"
sys.argv = ["nets_b.py", "98", "0", "1", "cpu", "cell", "40", "45"]
import numpy as np
import torch

ns = {}
src = open("nets_b.py", encoding="utf-8").read().replace("J = cap(2.0)", "J = cap(1.2)").replace("from sklearn.ensemble import HistGradientBoostingClassifier\n", "")
src = src.replace('if os.path.exists(f"{OUT}/{tag}.json"):\n    sys.exit(f"{tag} already done")\n', "")
exec(compile(src.split("nets = {}\nfor a in ARMS")[0], "nets_b.py", "exec"), ns)
plant, TE, AB, PER, SEG, D, resid, cosets, IDX = (ns[k] for k in ("plant", "TE", "AB", "PER", "SEG", "D", "resid", "cosets", "IDX"))
t0 = time.time()
torch.manual_seed(12345)
NC = SEG.sum(0)
d1 = NC - 1
chi = lambda y: ((((y ** 2) @ SEG / d1) ** (1 / 3) - (1 - 2 / (9 * d1))) / (2 / (9 * d1)).sqrt()).max(1)[0]
pls = lambda y: ((((y.clamp_min(0) ** 2) @ SEG / d1) ** (1 / 3) - (1 - 2 / (9 * d1))) / (2 / (9 * d1)).sqrt()).max(1)[0]
names = []


def tools(m, x):
    f, v = m.numpy().astype(np.float32), (x > 0).numpy().astype(np.float32)
    res, var = (torch.from_numpy(u) for u in resid(f, v))
    A, B = (torch.from_numpy(np.concatenate([cosets(z, a) for a in range(1, 9)])) for z in f.shape[1:])
    cell = lambda u: u.flatten(1)[:, IDX].sum(-1)                                   # (n,1295)
    S, V, n = cell(A @ res @ B.T), cell(A @ var @ B.T), cell(A @ torch.from_numpy(v) @ B.T)
    # rows of one phase over the WHOLE wafer, then squared per column (and the other way round)
    A2 = torch.stack([A[sum(2 * k for k in range(1, a)) + i] + A[sum(2 * k for k in range(1, a)) + a + i] for a in range(1, 9) for i in range(a)])   # (36,h)
    B2 = torch.stack([B[sum(2 * k for k in range(1, a)) + i] + B[sum(2 * k for k in range(1, a)) + a + i] for a in range(1, 9) for i in range(a)])
    pick = torch.tensor([[a * (a - 1) // 2 + i, b * (b - 1) // 2 + j] for a, b in AB for i in range(a) for j in range(b)])
    get = lambda u: u[:, pick[:, 0], pick[:, 1]]
    C2, R2 = get((A2 @ res) ** 2 @ B2.T), get(A2 @ (res @ B2.T) ** 2)
    out = {}
    use = (n >= 8).float()
    for nm, den in (("fold", V), ("max(V,col,row)", torch.stack([V, C2, R2]).amax(0)), ("max(col,row)", torch.stack([V * .5, C2, R2]).amax(0)), ("mean(V,col,row)", (V + C2 + R2) / 3),
                    ("mean(V,max)", (V + torch.maximum(C2, R2)) / 2), ("V/2+max/1", V * .25 + torch.maximum(C2, R2) * .75)):
        z = S / den.clamp_min(.5).sqrt() * use
        out[nm] = z.max(1)[0]; out[nm + " chi2"] = chi(z); out[nm + " chi2+"] = pls(z)
    if not names:
        names.extend(out)
    return torch.stack(list(out.values()), 1).numpy()


pos, neg = [[] for _ in D], [[] for _ in D]
for _, x in TE.values():
    xt = torch.from_numpy(x)
    for i, d in enumerate(D):
        a, b, _ = plant(xt, torch.full((len(x),), d))
        pos[i].append(tools(a, xt)); neg[i].append(tools(b, xt))
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
al = np.concatenate(neg)
line = np.quantile(al, 0.99, axis=0)
for j, n in enumerate(names):
    r = [100 * float((p[:, j] > line[j]).mean()) for p in pos]
    print(f"{n:26}" + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}   line {line[j]:.2f}")
print(f"[{time.time() - t0:.0f}s] peak {ns['peak']():.2f} GB")
