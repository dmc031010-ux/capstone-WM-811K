"""F1b. The folding layer as a detector: every candidate lattice (period and position, 1295 cells) gets one score from the whole wafer and from its four quarters;
the wafer score is the soft maximum over the cells, so the answer also says WHERE the repeat is. Training uses no labels: repeats are planted in real wafers,
in forms the machines can make (one position, a line of positions, several positions; everywhere or only in part of the wafer), against the same number of
extra fails with the same coarse density but no lattice.
usage: nets_b.py SEED FOLD STEPS DEVICE [arms] [batch] [maxgrid]"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import json
import sys
import time

SEED, FOLD, STEPS, DEV = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ARMS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["gap", "cell"]
BATCH = int(sys.argv[6]) if len(sys.argv) > 6 else 48
MAXG = int(sys.argv[7]) if len(sys.argv) > 7 else 64
if DEV == "cpu":
    from cap import cap
    J = cap(2.0)
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F

import maps as M
from detect import acf, fft
from fold import AB, cosets, fold, resid
from inject import SH, load, lots_ok
from peak import peak

torch.set_num_threads(4)
OUT, tag = "runs_b", f"s{SEED}_f{FOLD}_{STEPS}"
os.makedirs(OUT, exist_ok=True)
if os.path.exists(f"{OUT}/{tag}.json"):
    sys.exit(f"{tag} already done")
D = (0.1, 0.2, 0.3, 0.5, 0.8)
OFFS = {a: a * (a - 1) for a in range(1, 9)}
CELL = [(a, b, i, j) for a, b in AB for i in range(a) for j in range(b)]
IDX = torch.tensor([[(OFFS[a] + s * a + i) * 72 + OFFS[b] + t * b + j for s in (0, 1) for t in (0, 1)] for a, b, i, j in CELL], device=DEV)
PER = torch.tensor([AB.index((a, b)) for a, b, _, _ in CELL], device=DEV)            # period index of each cell
SEG = F.one_hot(PER, len(AB)).float()                                                # (1295 cells, 63 periods)
STACK = {}


def quarters(u):
    """(n,k,h,w) -> (n,k,1295,4): sums over each candidate lattice inside each quarter of the wafer, from one matrix product"""
    h, w = u.shape[-2:]
    for z in (h, w):
        if z not in STACK:
            STACK[z] = torch.from_numpy(np.concatenate([cosets(z, a) for a in range(1, 9)])).to(DEV)
    return (STACK[h] @ u @ STACK[w].T).flatten(2)[..., IDX]


class Net(nn.Module):
    def __init__(self, arm, c=32, k=8):
        super().__init__()
        self.arm = arm
        self.conv = nn.ModuleList(nn.Conv2d(3 if i == 0 else c, c, 3, padding=d, dilation=d, bias=False) for i, d in enumerate((1, 2, 4, 1, 2, 4)))
        self.norm = nn.ModuleList(nn.GroupNorm(4, c) for _ in range(6))
        if arm == "gap":
            self.head = nn.Sequential(nn.Linear(2 * c, 64), nn.ReLU(), nn.Linear(64, 1))
        else:
            self.red = nn.Conv2d(c, k, 1)
            self.cell = nn.Sequential(nn.Linear(6 * (k + 1) + 1, 48), nn.ReLU(), nn.Linear(48, 1))
            nn.init.zeros_(self.cell[2].weight); nn.init.zeros_(self.cell[2].bias)
            self.skip, self.bias = nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(-9.2))     # starts as the known whole-wafer fold

    def forward(self, f, v):
        rate = F.avg_pool2d(f * v, 5, 1, 2) / F.avg_pool2d(v, 5, 1, 2).clamp_min(1e-3)
        r = (f - rate) * v / (rate * (1 - rate)).clamp_min(0.02).sqrt()
        x = torch.cat([f, v, r], 1)
        for i, (c, n) in enumerate(zip(self.conv, self.norm)):
            y = F.relu(n(c(x))) * v
            x = x + y if i else y
        if self.arm == "gap":
            return self.head(torch.cat([(x * v).sum((2, 3)) / v.sum((2, 3)), x.masked_fill(v == 0, -9).amax((2, 3))], 1))[:, 0], None
        u = self.red(x)
        u = (u - (u * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True)) * v
        u = u / ((u ** 2).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True)).clamp_min(1e-4).sqrt()
        s, m = quarters(torch.cat([u, r], 1)), quarters(v)
        big = m.sum(-1)                                                 # dies on the lattice
        t = s.sum(-1, keepdim=True) / big[..., None].clamp_min(1).sqrt()
        z = torch.cat([t, (s / m.clamp_min(1).sqrt()).sort(-1)[0]], -1)  # whole wafer, and the four quarters from weakest to strongest
        use = (big >= 8).float()
        e = ((t[..., 0] ** 2 * use) @ SEG) / (use @ SEG).clamp_min(1)        # per period: mean square over its positions (several positions may be dead)
        g = self.cell(torch.cat([z.transpose(1, 2).flatten(2), (e.clamp_min(0) + 1).log()[..., PER].transpose(1, 2), big.transpose(1, 2).clamp_min(1).log() / 5], -1))[..., 0]
        g = (g + self.skip * z[:, -1, :, 0]).masked_fill(big[:, 0] < 8, -20)
        return torch.logsumexp(g, 1) + self.bias, g


PA, PB = (torch.tensor([ab[i] for ab in AB], device=DEV) for i in (0, 1))


def plant(x, d=None, plain=0.0):
    """x (n,h,w) in {0,1,2}. d: kill probability (n,) or None for U(0.1,1). Returns planted map, matched map without lattice, and the true period index."""
    n, h, w = x.shape
    ok, valid = x == 1, x > 0
    r, c = torch.arange(h, device=DEV)[None], torch.arange(w, device=DEV)[None]
    good, todo, per = torch.zeros(n, h, w, dtype=torch.bool, device=DEV), torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)
    while len(todo):
        q = len(todo)
        k = torch.randint(len(AB), (q,), device=DEV)
        a, b = PA[k][:, None], PB[k][:, None]
        i, j = (torch.rand(q, 1, device=DEV) * a).long(), (torch.rand(q, 1, device=DEV) * b).long()
        kind = torch.rand(q, device=DEV)
        cm = torch.zeros(q, 8, 8, dtype=torch.bool, device=DEV)
        one = torch.arange(q, device=DEV)
        cm[one, i[:, 0], j[:, 0]] = True
        row = (kind > .4) & (kind <= .55); col = (kind > .55) & (kind <= .7); sub = kind > .7
        cm[row] = (torch.arange(8, device=DEV)[None, :, None] == i[row][:, :, None]).expand(-1, 8, 8)
        cm[col] = (torch.arange(8, device=DEV)[None, None] == j[col][:, :, None]).expand(-1, 8, 8)
        cm[sub] |= torch.rand(int(sub.sum()), 8, 8, device=DEV) < torch.rand(int(sub.sum()), 1, 1, device=DEV) * .4 + .1
        inside = (torch.arange(8, device=DEV)[None] < a)[:, :, None] & (torch.arange(8, device=DEV)[None] < b)[:, None]
        cm &= inside
        full = cm.sum((1, 2)) >= inside.sum((1, 2))                       # every position would be no lattice at all
        g = cm[one[:, None, None], (r % a)[:, :, None].expand(-1, h, w), (c % b)[:, None].expand(-1, h, w)]
        good[todo], per[todo] = g, k
        todo = todo[((g & valid[todo]).sum((1, 2)) < 12) | full]
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=DEV), torch.linspace(-1, 1, w, device=DEV), indexing="ij")
    th, kind = torch.rand(n, 1, 1, device=DEV) * 6.283, torch.rand(n, 1, 1, device=DEV)
    cy, cx = (torch.rand(n, 1, 1, device=DEV) * 1.4 - .7 for _ in (0, 1))
    half = torch.sigmoid(((yy * th.sin() + xx * th.cos()) - cy * .6) * 6)
    blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * (.25 + .4 * torch.rand(n, 1, 1, device=DEV)) ** 2))
    ring = torch.sigmoid(((yy ** 2 + xx ** 2).sqrt() - .5 - .35 * torch.rand(n, 1, 1, device=DEV)) * 10)
    fld = torch.where(kind < .5, torch.ones_like(half), torch.where(kind < .7, half, torch.where(kind < .85, blob, ring)))
    d = (torch.rand(n, device=DEV) * .9 + .1 if d is None else d)[:, None, None]
    f = x == 2
    add = good & ok & (torch.rand(n, h, w, device=DEV) < d * fld)
    m = add.sum((1, 2))
    if plain:
        m = torch.where(torch.rand(n, device=DEV) < plain, 0, m)
    key = torch.where(ok, torch.rand(n, h, w, device=DEV).clamp_min(1e-9).log() / fld.clamp_min(1e-4), -1e9).flatten(1)
    rank = (-key).argsort(1).argsort(1)
    return f | add, f | (rank < m[:, None]).view(n, h, w), per


t0, rng = time.time(), np.random.default_rng(100 + SEED)
torch.manual_seed(SEED)
prod, beg, end, ok, gid = lots_ok()
L = np.load("lots.npz")
half = np.random.default_rng(7).permutation(int(L["prod"].max()) + 1) % 2
ok &= (SH[beg, :2] <= MAXG).all(1)
tr = rng.permutation(np.nonzero(ok & (half[prod] != FOLD))[0])[:1500 if DEV == "cuda" else 400]
te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == FOLD))[0])[:400 if DEV == "cuda" else 60]
if os.environ.get("DEVSET"):                                          # development: other lots of the TRAINING products, never the test products
    te = np.random.default_rng(5).permutation(np.setdiff1d(np.nonzero(ok & (half[prod] != FOLD))[0], tr))[:len(te)]
TR, TE = load(tr, beg, end, gid, 8, rng), load(te, beg, end, gid, 8, np.random.default_rng(6))
print(f"{tag}: train lots {len(tr)} products {len(np.unique(prod[tr]))} | test lots {len(te)} products {len(np.unique(prod[te]))} [{time.time() - t0:.0f}s]", flush=True)
nets = {}
for a in ARMS:
    torch.manual_seed(SEED)
    nets[a] = Net(a).to(DEV)
opt = {a: torch.optim.AdamW(n.parameters(), 2e-3, weight_decay=1e-4) for a, n in nets.items()}
sch = {a: torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, STEPS, pct_start=0.15) for a, o in opt.items()}
keys = list(TR)
pr = np.array([len(TR[k][0]) for k in keys], float); pr /= pr.sum()
TRG = {k: torch.from_numpy(x).to(DEV) for k, (_, x) in TR.items()}
run = {a: 0.7 for a in ARMS}
for step in range(STEPS):
    x = TRG[keys[rng.choice(len(keys), p=pr)]]
    x = x[torch.randint(len(x), (BATCH,), device=DEV)]
    x = x.flip(1) if rng.random() < .5 else x
    x = x.flip(2) if rng.random() < .5 else x
    p, n, _ = plant(x, plain=0.3)
    f, v = torch.cat([p, n])[:, None].float(), (torch.cat([x, x]) > 0)[:, None].float()
    y = (torch.arange(2 * len(x), device=DEV) < len(x)).float()
    for a, net in nets.items():
        loss = F.binary_cross_entropy_with_logits(net(f, v)[0], y)
        opt[a].zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt[a].step(); sch[a].step()
        assert torch.isfinite(loss)
        if step % 5 == 0:
            run[a] = 0.9 * run[a] + 0.1 * loss.item()
    if (step + 1) % max(1, STEPS // 8) == 0:
        print(f"step {step + 1} " + " ".join(f"{a} {l:.3f}" for a, l in run.items()) + f" [{time.time() - t0:.0f}s]", flush=True)
for a, n in nets.items():
    n.eval()
    torch.save(n.state_dict(), f"{OUT}/{tag}_{a}.pt")
KNOWN = ["autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "fail rate"]


def score(f, x):
    """scores (n, tools) and, for the tools that name a lattice, the chosen cell (n, 1 + number of cell nets)"""
    out, cell = [], []
    for s in range(0, len(f), 256):
        g, v = f[s:s + 256].astype(np.float32), (x[s:s + 256] > 0).astype(np.float32)
        res, var = resid(g, v)
        _, o, c, _ = fold(res, var)
        row, pick = [acf(res, var), fft(res, var), c.max(1), o.max(1), g.sum((1, 2)) / v.sum((1, 2))], []
        with torch.no_grad():
            S, V = quarters(torch.from_numpy(res[:, None]).to(DEV)).sum(-1)[:, 0], quarters(torch.from_numpy(var[:, None]).to(DEV)).sum(-1)[:, 0]
            pick.append((S / V.clamp_min(.5).sqrt()).argmax(1).cpu().numpy())
            for a, net in nets.items():
                l, cc = net(torch.from_numpy(g[:, None]).to(DEV), torch.from_numpy(v[:, None]).to(DEV))
                row.append(l.cpu().numpy())
                if cc is not None:
                    pick.append(cc.argmax(1).cpu().numpy())
        row = np.stack(row, 1)
        if tree is not None:
            row = np.insert(row, len(KNOWN) - 1, tree.decision_function(simple(row, g, v)), 1)
        out.append(row); cell.append(np.stack(pick, 1))
    return np.concatenate(out), np.concatenate(cell)


def simple(row, g, v):
    return np.concatenate([row[:, :5], v.sum((1, 2))[:, None], np.full((len(g), 1), g.shape[1]), np.full((len(g), 1), g.shape[2])], 1)


KNOWN, tree = KNOWN + ["known tools + trees"], None
X, Y = [], []
for k in keys:
    x = TRG[k][torch.randperm(len(TRG[k]), device=DEV)[:max(8, int(6000 * len(TRG[k]) / sum(len(q) for q in TRG.values())))]]
    a, b, _ = plant(x, plain=0.3)
    for m, y in ((a, 1), (b, 0)):
        m = m.cpu().numpy()
        X.append(simple(score(m, x.cpu().numpy())[0], m, (x > 0).cpu().numpy().astype(np.float32))); Y.append(np.full(len(m), y))
tree = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(np.concatenate(X), np.concatenate(Y))
print(f"trees fitted on {sum(len(y) for y in Y)} maps [{time.time() - t0:.0f}s]", flush=True)
names = KNOWN + ARMS
torch.manual_seed(12345)
pos, neg = [[] for _ in D], [[] for _ in D]
for _, x in TE.values():
    xt = torch.from_numpy(x).to(DEV)
    for i, d in enumerate(D):
        a, b, _ = plant(xt, torch.full((len(x),), d, device=DEV))
        pos[i].append(score(a.cpu().numpy(), x)[0]); neg[i].append(score(b.cpu().numpy(), x)[0])
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
line = np.quantile(np.concatenate(neg), 0.99, axis=0)
R = {"planted": {n: [100 * float((p[:, j] > line[j]).mean()) for p in pos] for j, n in enumerate(names)}}
print(f"planted repeats, {len(pos[0])} wafers, found % at 1 % false alarms, by kill probability")
for n, r in R["planted"].items():
    print(f"RESULT {n:22}" + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}")
import pickle
pickle.dump(tree, open(f"{OUT}/{tag}_tree.pkl", "wb"))
R["params"] = {a: sum(p.numel() for p in n.parameters()) for a, n in nets.items()}
json.dump(R, open(f"{OUT}/{tag}.json", "w"), indent=1)
print(f"done {tag} [{time.time() - t0:.0f}s] params {R['params']} peak commit {peak():.2f} GB" + (f", GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB" if DEV == "cuda" else ""))
