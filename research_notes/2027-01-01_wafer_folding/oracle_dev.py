"""Development only (training products). How much could ANY detector find? The true dead positions and the true part of the wafer are handed over, so there is nothing to search;
then the same with the price of searching 1,295 cells. Also: what do wafer-level normalisations of the known fold give, and which plants are missed."""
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
src = src.replace("return f | add, f | (rank < m[:, None]).view(n, h, w), per", "return f | add, f | (rank < m[:, None]).view(n, h, w), per, good, fld.expand(n, h, w), cm.sum((1, 2)) if False else kind")
exec(compile(src.split("nets = {}\nfor a in ARMS")[0], "nets_b.py", "exec"), ns)
quarters, plant, TE, AB, PER, SEG, D, resid = (ns[k] for k in ("quarters", "plant", "TE", "AB", "PER", "SEG", "D", "resid"))
t0 = time.time()
torch.manual_seed(12345)
names = ["known set, known part", "known set, whole wafer", "fold", "fold / wafer sd", "fold / period sd", "chi2", "chi2 / wafer sd", "1/p weights", "1/p weights / sd", "1/p .5", "1/p .5 / sd"]
pos, neg, info = [[] for _ in D], [[] for _ in D], [[] for _ in D]
NC = SEG.sum(0)


def tools(m, x, good, fld):
    f, v = m.numpy().astype(np.float32), (x > 0).numpy().astype(np.float32)
    res, var = (torch.from_numpy(u) for u in resid(f, v))
    g = good & (x > 0)
    one = (res * g * fld).sum((1, 2)) / (var * g * fld ** 2).sum((1, 2)).clamp_min(.5).sqrt()
    two = (res * g).sum((1, 2)) / (var * g).sum((1, 2)).clamp_min(.5).sqrt()
    out = [one, two]
    vv = torch.from_numpy(v)
    p = (1 - (1 - 4 * (var / vv.clamp_min(1)).clamp_max(.25)).clamp_min(0).sqrt()) / 2      # back to the local rate (below one half)
    for pw in (0, 1, .5):
        wt = 1 / p.clamp_min(.02) ** pw
        S, V = quarters((res * wt)[:, None])[:, 0].sum(-1), quarters((var * wt ** 2)[:, None])[:, 0].sum(-1)
        n = quarters(vv[:, None])[:, 0].sum(-1)
        z = S / V.clamp_min(1e-3).sqrt()
        use = (n >= 8).float()
        z = z * use
        sd = ((z ** 2).sum(1) / use.sum(1)).sqrt()
        ps = ((z ** 2) @ SEG / (use @ SEG).clamp_min(1)).sqrt()                         # rms per period
        srt = torch.sort(z.abs() + (1 - use) * 9, 1)[0]
        med = srt[torch.arange(len(z)), (use.sum(1) / 2).long()] / .6745
        out += [z.max(1)[0], z.max(1)[0] / med.clamp_min(.5)]
        if pw == 0:
            out.append((z / ps[:, PER].clamp_min(.3)).max(1)[0])
            d = NC - 1
            chi = lambda y: ((((y ** 2) @ SEG / d) ** (1 / 3) - (1 - 2 / (9 * d))) / (2 / (9 * d)).sqrt()).max(1)[0]
            out += [chi(z), chi(z / med[:, None].clamp_min(.5))]
    return torch.stack(out, 1).numpy()


for _, x in TE.values():
    xt = torch.from_numpy(x)
    for i, d in enumerate(D):
        a, b, per, good, fld, kind = plant(xt, torch.full((len(x),), d))
        pos[i].append(tools(a, xt, good, fld)); neg[i].append(tools(b, xt, good, fld))
        dies = (good & (xt > 0)).sum((1, 2)).numpy()
        info[i].append(np.stack([dies, kind[:, 0, 0].numpy(), (xt > 0).sum((1, 2)).numpy(), (xt == 2).sum((1, 2)).numpy()], 1))
pos, neg, info = [np.concatenate(p) for p in pos], [np.concatenate(p) for p in neg], [np.concatenate(p) for p in info]
al = np.concatenate(neg)
line = np.quantile(al, 0.99, axis=0)
for j, n in enumerate(names):
    r = [100 * float((p[:, j] > line[j]).mean()) for p in pos]
    print(f"{n:26}" + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}   line {line[j]:.2f}")
for t in (3.5, 4.2):
    r = [100 * float((p[:, 0] > t).mean()) for p in pos]
    print(f"known set and part, line {t} " + " ".join(f"{q:6.1f}" for q in r) + f"  mean {np.mean(r):.1f}")
c = np.concatenate(info); ch = np.concatenate([p[:, 5] > line[5] for p in pos]); orc = np.concatenate([p[:, 0] > 4.2 for p in pos])
for nm, s in (("everywhere", c[:, 1] < .5), ("half", (c[:, 1] >= .5) & (c[:, 1] < .7)), ("blob", (c[:, 1] >= .7) & (c[:, 1] < .85)), ("ring", c[:, 1] >= .85),
              ("lattice dies < 30", c[:, 0] < 30), ("30-80", (c[:, 0] >= 30) & (c[:, 0] < 80)), ("80+", c[:, 0] >= 80), ("fail rate < 10 %", c[:, 3] / c[:, 2] < .1), ("10-30 %", (c[:, 3] / c[:, 2] >= .1) & (c[:, 3] / c[:, 2] < .3)), ("30 %+", c[:, 3] / c[:, 2] >= .3)):
    print(f"   {nm:20} n {s.sum():5}  chi2 {100 * ch[s].mean():5.1f}   known set at 4.2 {100 * orc[s].mean():5.1f}")
print(f"[{time.time() - t0:.0f}s] peak {ns['peak']():.2f} GB")
