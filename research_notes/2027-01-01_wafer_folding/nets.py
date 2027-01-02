"""Same body, same data, same steps; only the last pooling differs. Trained on planted repeats in half of the products, tested on the other half.
usage: nets.py ARM SEED FOLD STEPS DEVICE [max grid]"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(1.7) if sys.argv[5] == "cpu" else None
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fold import AB, cosets
from inject import SH, load, lots_ok, plant

ARM, SEED, FOLD, STEPS, DEV = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
MAXG = int(sys.argv[6]) if len(sys.argv) > 6 else 64
torch.set_num_threads(4)
torch.manual_seed(SEED)
D = (0.1, 0.2, 0.3, 0.5, 0.8)


class Net(nn.Module):
    def __init__(self, arm, c=32, k=8):
        super().__init__()
        self.arm = arm
        ch = [3] + [c] * 6
        self.conv = nn.ModuleList(nn.Conv2d(ch[i], c, 3, padding=d, dilation=d, bias=False) for i, d in enumerate((1, 2, 4, 1, 2, 4)))
        self.norm = nn.ModuleList(nn.GroupNorm(4, c) for _ in range(6))
        self.red = nn.Conv2d(c, k, 1) if arm != "gap" else None
        self.quad = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1)) if arm == "fold" else None
        self.head = nn.Sequential(nn.Linear(2 * c + (0 if arm == "gap" else k), 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, f, v):
        """f, v: (n,1,h,w) fail and valid"""
        rate = F.avg_pool2d(f * v, 5, 1, 2) / F.avg_pool2d(v, 5, 1, 2).clamp_min(1e-3)
        r = (f - rate) * v / (rate * (1 - rate)).clamp_min(0.02).sqrt()
        x = torch.cat([f, v, r], 1)
        for i, (c, n) in enumerate(zip(self.conv, self.norm)):
            y = F.relu(n(c(x))) * v
            x = x + y if i else y
        g = [(x * v).sum((2, 3)) / v.sum((2, 3)), x.masked_fill(v == 0, -9).amax((2, 3))]
        if self.arm != "gap":
            u = self.red(x)
            u = (u - (u * v).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True)) * v
            u = u / ((u ** 2).sum((2, 3), keepdim=True) / v.sum((2, 3), keepdim=True)).clamp_min(1e-4).sqrt()
            g.append(self.fold(u, v) if self.arm == "fold" else self.lag(u, v))
        return self.head(torch.cat(g, 1))[:, 0]

    def fold(self, u, v):
        """per period: whole-wafer sum of each folded position and its four quadrant sums (sorted), one shared small net, best position and period"""
        n, k, h, w = u.shape
        out = []
        for a, b in AB:
            A, B = (torch.from_numpy(cosets(s, p)).to(u) for s, p in ((h, a), (w, b)))
            s = (A @ u @ B.T).reshape(n, k, 2, a, 2, b).permute(0, 1, 3, 5, 2, 4).reshape(n, k, a * b, 4)
            m = (A @ v @ B.T).reshape(n, 1, 2, a, 2, b).permute(0, 1, 3, 5, 2, 4).reshape(n, 1, a * b, 4)
            z = s / m.clamp_min(1).sqrt()
            t = s.sum(-1, keepdim=True) / m.sum(-1, keepdim=True).clamp_min(1).sqrt()
            out.append(self.quad(torch.cat([t, z.sort(-1)[0]], -1))[..., 0].amax(2))
        return torch.stack(out, -1).amax(-1)

    def lag(self, u, v):
        """largest normalised autocorrelation of each channel over lags up to 8"""
        n, k, h, w = u.shape
        s = (h + 8, w + 8)
        f, g = torch.fft.rfft2(u.float(), s), torch.fft.rfft2(v.float(), s)
        c, m = torch.fft.irfft2(f * f.conj(), s), torch.fft.irfft2(g * g.conj(), s)
        z = (c / m.clamp_min(1).sqrt())[:, :, :9][..., list(range(9)) + list(range(-8, 0))]
        mask = torch.ones(9, 17, device=u.device, dtype=torch.bool)
        mask[:2, [0, 1, -1]] = False
        return z[:, :, mask].amax(-1)


t0, rng = time.time(), np.random.default_rng(100 + SEED)
prod, beg, end, ok, gid = lots_ok()
ok &= (SH[beg, :2] <= MAXG).all(1)
half = np.random.default_rng(7).permutation(prod.max() + 1) % 2
tr = rng.permutation(np.nonzero(ok & (half[prod] != FOLD))[0])[:900]
te = np.random.default_rng(5).permutation(np.nonzero(ok & (half[prod] == FOLD))[0])[:250]
TR, TE = load(tr, beg, end, gid, 8, rng), load(te, beg, end, gid, 8, np.random.default_rng(6))
print(f"train lots {len(tr)} products {len(np.unique(prod[tr]))} | test lots {len(te)} products {len(np.unique(prod[te]))} [{time.time() - t0:.0f}s]", flush=True)
net = Net(ARM).to(DEV)
opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, STEPS, pct_start=0.15)
keys = list(TR)
pr = np.array([len(TR[k][0]) for k in keys], float); pr /= pr.sum()


def put(f, x):
    return torch.from_numpy(f[:, None].astype(np.float32)).to(DEV), torch.from_numpy((x > 0)[:, None].astype(np.float32)).to(DEV)


def flips(x, r):
    x = x[:, ::-1] if r.random() < .5 else x
    return x[:, :, ::-1] if r.random() < .5 else x


run = 0
for step in range(STEPS):
    x = TR[keys[rng.choice(len(keys), p=pr)]][1]
    x = flips(x[rng.integers(len(x), size=48)], rng)
    a, b, _ = plant(x, rng.uniform(0.1, 1, len(x)).astype(np.float32), rng)
    f, v = put(np.concatenate([a, b]), np.concatenate([x, x]))
    y = torch.cat([torch.ones(len(x)), torch.zeros(len(x))]).to(DEV)
    loss = F.binary_cross_entropy_with_logits(net(f, v), y)
    opt.zero_grad(); loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sch.step()
    run = loss.item() if step == 0 else 0.98 * run + 0.02 * loss.item()
    if step in (0, 20) or (step + 1) % (STEPS // 4) == 0:
        print(f"{ARM} step {step + 1} loss {run:.3f} [{time.time() - t0:.0f}s]", flush=True)
net.eval()
r2 = np.random.default_rng(9)
pos, neg = [[] for _ in D], [[] for _ in D]
with torch.no_grad():
    for x in (v[1] for v in TE.values()):
        for i, d in enumerate(D):
            a, b, _ = plant(x, np.full(len(x), d), r2)
            for box, f in ((pos, a), (neg, b)):
                box[i].append(torch.cat([net(*put(f[s:s + 128], x[s:s + 128])).cpu() for s in range(0, len(x), 128)]).numpy())
pos, neg = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg]
line = np.quantile(np.concatenate(neg), 0.99)
r = [100 * (p > line).mean() for p in pos]
print(f"RESULT {ARM} seed {SEED} fold {FOLD} steps {STEPS} params {sum(p.numel() for p in net.parameters())} found% " + " ".join(f"{q:.1f}" for q in r) + f" mean {np.mean(r):.1f} [{time.time() - t0:.0f}s]")
from peak import peak
print(f"peak {peak():.2f} GB")
torch.save(net.state_dict(), f"net_{ARM}_s{SEED}_f{FOLD}_{STEPS}.pt")
