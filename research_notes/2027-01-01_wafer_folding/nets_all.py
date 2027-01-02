"""Pre-registered comparison. One process per (seed, direction): every network sees exactly the same batches; only the last pooling differs.
usage: nets_all.py SEED FOLD STEPS [arms]     (GPU)"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import json
import sys
import time

SEED, FOLD, STEPS = (int(a) for a in sys.argv[1:4])
ARMS = sys.argv[4].split(",") if len(sys.argv) > 4 else ["gap", "gapw", "lag", "fold"]
OUT, DEV, MAXG = "runs", "cuda", 64
os.makedirs(OUT, exist_ok=True)
tag = f"s{SEED}_f{FOLD}_{STEPS}"
if os.path.exists(f"{OUT}/{tag}.json"):
    sys.exit(f"{tag} already done")
sys.argv = [sys.argv[0], "gap", "0", "0", "0", DEV]
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ns = {}                                                      # own namespace: nets.py also defines SEED, FOLD and STEPS
exec(compile(open("nets.py", encoding="utf-8").read().split("t0, rng = time.time()")[0], "nets.py", "exec"), ns)
Net, D = ns["Net"], ns["D"]
from fold import AB, cosets

OFFS = {a: a * (a - 1) for a in range(1, 9)}                 # first row of period a in the stacked table (2a rows each, 72 in all)
IDX = torch.tensor([[(OFFS[a] + s * a + i) * 72 + OFFS[b] + t * b + j for s in (0, 1) for t in (0, 1)] for a, b in AB for i in range(a) for j in range(b)], device=DEV)
STACK = {}


def fast_fold(self, u, v):
    """same numbers as Net.fold (checked below), without the loop over the 63 periods"""
    n, k, h, w = u.shape
    for z in (h, w):
        if z not in STACK:
            STACK[z] = torch.from_numpy(np.concatenate([cosets(z, a) for a in range(1, 9)])).to(u)
    s = (STACK[h] @ u @ STACK[w].T).flatten(2)[..., IDX]         # (n,k,1295 positions,4 quadrants)
    m = (STACK[h] @ v @ STACK[w].T).flatten(2)[..., IDX]
    t = s.sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp_min(1).sqrt()
    return self.quad(torch.cat([t, (s / m.clamp_min(1).sqrt()).sort(-1)[0]], -1))[..., 0].amax(2)


_n = Net("fold").to(DEV)
_u, _v = torch.randn(3, 8, 41, 38, device=DEV), (torch.rand(3, 1, 41, 38, device=DEV) > 0.2).float()
assert torch.allclose(_n.fold(_u * _v, _v), fast_fold(_n, _u * _v, _v), atol=1e-4)
Net.fold = fast_fold
import maps as M
from detect import acf, fft
from fold import fold, resid
from inject import SH, load, lots_ok, plant
from peak import peak

t0, rng = time.time(), np.random.default_rng(100 + SEED)
prod, beg, end, ok, gid = lots_ok()
half = np.random.default_rng(7).permutation(int(np.load("lots.npz")["prod"].max()) + 1) % 2
tr = rng.permutation(np.nonzero(ok & (half[prod] != FOLD))[0])[:1500]
te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == FOLD))[0])[:400]
TR, TE = load(tr, beg, end, gid, 8, rng), load(te, beg, end, gid, 8, np.random.default_rng(6))
print(f"{tag}: train lots {len(tr)} products {len(np.unique(prod[tr]))} | test lots {len(te)} products {len(np.unique(prod[te]))} [{time.time() - t0:.0f}s]", flush=True)
nets = {}
for a in ARMS:
    torch.manual_seed(SEED)
    nets[a] = Net("gap" if a == "gapw" else a, c=64 if a == "gapw" else 32).to(DEV)
opt = {a: torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-4) for a, n in nets.items()}
sch = {a: torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, STEPS, pct_start=0.15) for a, o in opt.items()}
keys = list(TR)
pr = np.array([len(TR[k][0]) for k in keys], float); pr /= pr.sum()


def put(f, x):
    return torch.from_numpy(f[:, None].astype(np.float32)).to(DEV), torch.from_numpy((x > 0)[:, None].astype(np.float32)).to(DEV)


TRG = {k: torch.from_numpy(x).to(DEV) for k, (_, x) in TR.items()}
PA, PB = (torch.tensor([ab[i] for ab in AB], device=DEV) for i in (0, 1))


def plant_gpu(x):
    """GPU version of inject.plant with d ~ U(0.1, 1): planted fails, and as many extra fails anywhere"""
    n, h, w = x.shape
    ok, valid = x == 1, x > 0
    r, c = torch.arange(h, device=DEV)[None], torch.arange(w, device=DEV)[None]
    good, todo = torch.zeros(n, h, w, dtype=torch.bool, device=DEV), torch.arange(n, device=DEV)
    while len(todo):
        k = torch.randint(len(AB), (len(todo),), device=DEV)
        a, b = PA[k][:, None], PB[k][:, None]
        i, j = (torch.rand(len(todo), 1, device=DEV) * a).long(), (torch.rand(len(todo), 1, device=DEV) * b).long()
        g = (r % a == i)[:, :, None] & (c % b == j)[:, None]
        good[todo] = g
        todo = todo[(g & valid[todo]).sum((1, 2)) < 12]
    f = x == 2
    add = good & ok & (torch.rand(n, h, w, device=DEV) < torch.rand(n, 1, 1, device=DEV) * 0.9 + 0.1)
    m = add.sum((1, 2))
    u = torch.where(ok, torch.rand(n, h, w, device=DEV), 9.0).flatten(1)
    rank = u.argsort(1).argsort(1)
    return f | add, f | (rank < m[:, None]).view(n, h, w)


run = {a: 0.7 for a in ARMS}
torch.manual_seed(SEED)
for step in range(STEPS):
    x = TRG[keys[rng.choice(len(keys), p=pr)]]
    x = x[torch.randint(len(x), (48,), device=DEV)]
    x = x.flip(1) if rng.random() < .5 else x
    x = x.flip(2) if rng.random() < .5 else x
    p, n = plant_gpu(x)
    f, v = torch.cat([p, n])[:, None].float(), (torch.cat([x, x]) > 0)[:, None].float()
    y = (torch.arange(2 * len(x), device=DEV) < len(x)).float()
    for a, net in nets.items():
        loss = F.binary_cross_entropy_with_logits(net(f, v), y)
        opt[a].zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt[a].step(); sch[a].step()
        if step % 10 == 0:
            run[a] = 0.9 * run[a] + 0.1 * loss.item()
    if (step + 1) % (STEPS // 8) == 0:
        print(f"step {step + 1} " + " ".join(f"{a} {l:.3f}" for a, l in run.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
names = ["autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fold, four quadrants", "fail rate"] + ARMS


def score(f, x):
    """(n, len(names))"""
    out = []
    for s in range(0, len(f), 256):
        g, v = f[s:s + 256].astype(np.float32), (x[s:s + 256] > 0).astype(np.float32)
        res, var = resid(g, v)
        q, o, c, _ = fold(res, var)
        row = [acf(res, var), fft(res, var), c.max(1), o.max(1), q.max(1), g.sum((1, 2)) / v.sum((1, 2))]
        with torch.no_grad():
            row += [n(*put(f[s:s + 256], x[s:s + 256])).cpu().numpy() for n in nets.values()]
        out.append(np.stack(row, 1))
    return np.concatenate(out)


for n in nets.values():
    n.eval()
r2 = np.random.default_rng(9)
pos, neg = [[] for _ in D], [[] for _ in D]
for _, x in TE.values():
    for i, d in enumerate(D):
        a, b, _ = plant(x, np.full(len(x), d), r2)
        pos[i].append(score(a, x)); neg[i].append(score(b, x))
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
line = np.quantile(np.concatenate(neg), 0.99, axis=0)
R = {"planted": {n: [100 * float((p[:, j] > line[j]).mean()) for p in pos] for j, n in enumerate(names)}}
print(f"planted repeats, {len(pos[0])} wafers, found % at 1 % false alarms")
for n, r in R["planted"].items():
    print(f"RESULT {n:22}" + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}")
# real repeats, truth from the other half of the lot
z, t = np.load("lots.npz"), np.load("truth.npz")
T, side, gw, pw = z["T"], z["side"], z["gid"], z["prod"]
q = np.nonzero((side >= 0) & (half[pw] == FOLD) & (M.SHAPES[:, 0] <= MAXG) & (M.SHAPES[:, 1] <= MAXG))[0]
to = T[0][2 * gw[q] + 1 - side[q]]
P = q[to >= t["line"]]
r3 = np.random.default_rng(0)
N = q[(to <= t["med"]) & np.isin(pw[q], np.unique(pw[P]))]
N = np.concatenate([r3.permutation(N[pw[N] == p])[:400] for p in np.unique(pw[P])])
isp = np.zeros(M.N, bool); isp[P] = True
S, who = [], []
order = np.sort(np.concatenate([P, N]))
for c in np.split(order, np.nonzero(np.diff(order) > 60)[0] + 1):
    x = M.read(c[0], c[-1] - c[0] + 1)[c - c[0]]
    hw = M.SHAPES[c, :2]
    for h, w in np.unique(hw, axis=0):
        j = np.nonzero((hw == (h, w)).all(1))[0]
        m = M.native(x[j], h, w)
        S.append(score(m == 2, m)); who.append(c[j])
S, who = np.concatenate(S), np.concatenate(who)
lab, pr = isp[who], pw[who]
keep = [p for p in np.unique(pr) if (lab & (pr == p)).sum() >= 5 and (~lab & (pr == p)).sum() >= 20]
wt = np.array([min((lab & (pr == p)).sum(), (~lab & (pr == p)).sum()) for p in keep], float)
thr = np.quantile(S[~lab], 0.99, axis=0)
R["real"] = {}
for j, n in enumerate(names):
    A = []
    for p in keep:
        a, b = S[lab & (pr == p), j], S[~lab & (pr == p), j]
        o = np.concatenate([a, b]).argsort(kind="stable").argsort()
        A.append((o[:len(a)].sum() - len(a) * (len(a) - 1) / 2) / len(a) / len(b))
    R["real"][n] = [float(np.average(A, weights=wt)), 100 * float((S[lab, j] > thr[j]).mean())]
    print(f"REAL {n:22} AUC inside product {R['real'][n][0]:.3f}  found at 1 % false alarms {R['real'][n][1]:.1f}%")
R["n"] = dict(products=len(keep), pos=int(lab.sum()), neg=int((~lab).sum()), params={a: sum(p.numel() for p in n.parameters()) for a, n in nets.items()})
np.savez(f"{OUT}/{tag}.npz", S=S, who=who, lab=lab)
for a, n in nets.items():
    torch.save(n.state_dict(), f"{OUT}/{tag}_{a}.pt")
json.dump(R, open(f"{OUT}/{tag}.json", "w"), indent=1)
print(f"done {tag} [{time.time() - t0:.0f}s] peak commit {peak():.2f} GB, GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
