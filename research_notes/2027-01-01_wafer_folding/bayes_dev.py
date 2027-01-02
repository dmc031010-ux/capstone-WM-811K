"""Development only (training products of fold 0, other lots; same planted maps as dev_cell.log). Exact marginal likelihood of 'some positions of some lattice are killed
with probability d in some part of the wafer' against the local background, computed by folding log-likelihood ratios instead of residuals. No training."""
import os
import sys
import time
os.environ["DEVSET"] = "1"
sys.argv = ["nets_b.py", "98", "0", "1", "cpu", "cell", "40", "45"]
import numpy as np
import torch
import torch.nn.functional as F

ns = {}
src = open("nets_b.py", encoding="utf-8").read().replace("J = cap(2.0)", "J = cap(1.6)").replace("from sklearn.ensemble import HistGradientBoostingClassifier\n", "")
src = src.replace('if os.path.exists(f"{OUT}/{tag}.json"):\n    sys.exit(f"{tag} already done")\n', "")
exec(compile(src.split("nets = {}\nfor a in ARMS")[0], "nets_b.py", "exec"), ns)
quarters, plant, TE, AB, PER, SEG, D = (ns[k] for k in ("quarters", "plant", "TE", "AB", "PER", "SEG", "D"))
t0 = time.time()
NAB = torch.tensor([a * b for a, b in AB]).float()


def rate(f, v, k, alpha):
    """local fail rate around a die without the die itself, pulled towards the wafer's rate"""
    n = 2 * k + 1
    s, c = (F.avg_pool2d(x, n, 1, k, divisor_override=1) for x in (f, v))
    w = (f * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True)
    return ((s - f + alpha * w) / (c - v + alpha).clamp_min(1e-3)).clamp(0.005, 0.95)


def score(f, v, k=2, alpha=4.0, ds=(.1, .25, .5, .85), windows=True, multi=True, temper=1.0):
    p = rate(f, v, k, alpha)
    L = torch.cat([v * (f * torch.log1p(d * (1 - p) / p) + (1 - f) * np.log1p(-d)) for d in ds], 1) * temper
    q = quarters(L)                                                 # (n, d, 1295, 4)
    W = [q.sum(-1)]
    if windows:
        W += [q[..., 0] + q[..., 1], q[..., 2] + q[..., 3], q[..., 0] + q[..., 2], q[..., 1] + q[..., 3]] + [q[..., i] for i in range(4)]
    W = torch.stack(W, 2)                                           # (n, d, window, 1295)
    if not multi:                                                   # one position of one period
        lp = W - (NAB[PER]).log() - np.log(len(AB))
        return torch.logsumexp(lp.flatten(1), 1)
    out = []
    for c in (1.0, 3.0, None):                                      # expected number of dead positions: 1, 3 or half of them
        pi = (torch.full_like(NAB, .5) if c is None else (c / NAB).clamp_max(.5))[PER]
        out.append((torch.log1p(-pi) + F.softplus(W + torch.log(pi / (1 - pi)))) @ SEG)
    return torch.logsumexp(torch.stack(out, 1).flatten(1), 1)


V = {"one position, whole wafer": dict(windows=False, multi=False), "one position, windows": dict(multi=False), "several positions, whole": dict(windows=False), "full": {},
     "full, a=1": dict(alpha=1.0), "full, 7x7": dict(k=3), "full, temper .7": dict(temper=.7), "full, temper .5": dict(temper=.5)}
torch.manual_seed(12345)
pos, neg = [[] for _ in D], [[] for _ in D]
for _, x in TE.values():
    xt = torch.from_numpy(x)
    v = (xt > 0)[:, None].float()
    for i, d in enumerate(D):
        a, b, _ = plant(xt, torch.full((len(x),), d))
        for m, o in ((a, pos), (b, neg)):
            o[i].append(torch.stack([score(m[:, None].float(), v, **q) for q in V.values()], 1).numpy())
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
line = np.quantile(np.concatenate(neg), 0.99, axis=0)
for j, n in enumerate(V):
    r = [100 * float((p[:, j] > line[j]).mean()) for p in pos]
    print(f"{n:28}" + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}   line {line[j]:.1f}")
print(f"[{time.time() - t0:.0f}s] peak {ns['peak']():.2f} GB")
