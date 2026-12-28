import json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WILD = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\2f05f5935b9bc93ca21212f43c25014e\wild1"
OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_mono_results.jsonl")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)

M = np.load(os.path.join(WILD, "meta.npz"))
A = np.load(os.path.join(WILD, "cells.npy"), mmap_mode="r")
HW = torch.tensor(M["hw"].astype(np.int64), device=DEV)
Y = torch.tensor(M["y"], device=DEV)
LAM = 0.5
EP = 20
P2 = torch.arange(96, device=DEV) * 2 + 1

yy, xx = torch.meshgrid(*[(torch.arange(12, device=DEV) + 0.5) / 6 - 1] * 2, indexing="ij")
rr = (xx ** 2 + yy ** 2).sqrt()
Z = torch.stack([rr < 0.45, (rr >= 0.45) & (rr < 0.75), rr >= 0.75]).float()

def cells(i):
    if isinstance(i, torch.Tensor):
        i = i.detach().cpu().numpy()
    return torch.from_numpy(np.asarray(A[np.asarray(i)])).to(DEV, non_blocking=False)

def render(c, hw):
    r = (P2 * hw[:, :1]) // 192
    k = (P2 * hw[:, 1:]) // 192
    x = c[torch.arange(len(c), device=DEV)[:, None, None], r[:, :, None], k[:, None, :]]
    return F.avg_pool2d(torch.stack([(x == 2).float(), (x > 0).float()], 1), 2)

def d4(x, g=None):
    g = torch.randint(8, (len(x),), device=DEV) if g is None else g
    o = torch.empty_like(x)
    for k in range(8):
        s = g == k
        if s.any():
            o[s] = torch.rot90(x[s].flip(-1) if k > 3 else x[s], k % 4, (2, 3))
    return o

def thin(c, rho):
    return torch.where((c == 2) & (torch.rand(c.shape, device=DEV) >= rho[:, None, None]), torch.ones_like(c), c)

def make_blank(c):
    return torch.where(c == 2, torch.ones_like(c), c)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        f = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.GELU())
        self.b = nn.Sequential(f(2, 12), nn.MaxPool2d(2), f(12, 24), nn.MaxPool2d(2), f(24, 48), f(48, 48))
        self.p = nn.Sequential(nn.Linear(48 * 6, 48), nn.LayerNorm(48), nn.GELU())
        self.fc = nn.Linear(48, 9)

    def forward(self, x):
        h = self.b(x)
        zn = torch.cat([
            torch.cat([(h * z).sum((2, 3)) / z.sum() for z in Z], 1),
            torch.cat([(h * z).amax((2, 3)) for z in Z], 1),
        ], 1)
        return self.fc(self.p(zn))

def defect_score(v):
    return torch.logsumexp(v[:, :8], 1) - v[:, 8]

def run_one(arm, sd, k):
    seed = sd + 100 * k
    torch.manual_seed(seed)
    if DEV.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rg = np.random.default_rng(seed)

    m = Net().to(DEV)
    lab = torch.tensor(M[f"l{sd}"], device=DEV)
    U = M["u"]
    L_np = M[f"l{sd}"]
    y = Y[lab]
    n = torch.bincount(y, minlength=9).float()
    pw = (n ** 0.35 / n)[y]

    opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=3e-4)
    T = EP * 27
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, T, pct_start=0.1)

    for _ in range(T):
        i = lab[torch.multinomial(pw, 256, replacement=True)]
        c = cells(i)
        t = Y[i].clone()
        x = d4(render(c, HW[i]))

        if arm == "base":
            loss = F.cross_entropy(m(x), t)
        elif arm == "blankCE":
            j = rg.choice(U, 128, replace=False)
            cu = cells(j)
            g = torch.randint(8, (128,), device=DEV)
            xb = d4(render(make_blank(cu), HW[j]), g)
            z = m(torch.cat([x, xb]))
            tb = torch.full((128,), 8, dtype=torch.long, device=DEV)
            loss = F.cross_entropy(z[:256], t) + LAM * F.cross_entropy(z[256:], tb)
        else:
            src = L_np if arm == "monolab" else U
            j = rg.choice(src, 128, replace=False)
            cu = cells(j)
            if arm == "mono_empty_only":
                rho = torch.zeros(128, device=DEV)
            else:
                rho = torch.rand(128, device=DEV) * 0.6 + 0.2
                if arm in ("mono", "monolab"):
                    rho[torch.rand(128, device=DEV) < 0.2] = 0.0
            g = torch.randint(8, (128,), device=DEV)
            xu = d4(render(cu, HW[j]), g)
            xt = d4(render(thin(cu, rho), HW[j]), g)
            z = m(torch.cat([x, xu, xt]))
            a, b = z[256:384], z[384:]
            loss = F.cross_entropy(z[:256], t) + LAM * F.relu(defect_score(b) - defect_score(a)).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()

    m.eval()

    def pred(ix):
        with torch.no_grad():
            return torch.cat([m(render(cells(idx), HW[idx])).argmax(1) for idx in np.array_split(ix, max(1, len(ix) // 256))]).cpu().numpy()

    e = M["e"]
    p = pred(e)
    ey = Y[e].cpu().numpy()
    w = np.array([M["prev"][c] / max(1, (ey == c).sum()) for c in range(9)])[ey]
    C = np.zeros((9, 9))
    np.add.at(C, (ey, p), w)
    f = 2 * np.diag(C) / (C.sum(0) + C.sum(1) + 1e-12)
    return {
        "arm": arm,
        "sd": sd,
        "k": k,
        "macro": float(f.mean()),
        "scratch": float(f[6]),
        "loc": float(f[4]),
        "edge_loc": float(f[2]),
        "fp_none": float(1.0 - C[8, 8] / C[8].sum()),
        "b0": float((pred(M["b0"]) != 8).mean()),
        "b1": float((pred(M["b1"]) != 8).mean()),
    }

def main():
    arms = ["base", "mono", "monolab", "mono_no0", "mono_empty_only", "blankCE"]
    done = set()
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                done.add((row["arm"], row["sd"], row["k"]))

    print(f"DEVICE={DEV} already_done={len(done)}", flush=True)
    t0 = time.time()
    for sd in (0, 1, 2):
        for k in (1, 2, 3):
            for arm in arms:
                if (arm, sd, k) in done:
                    continue
                t = time.time()
                r = run_one(arm, sd, k)
                r["sec"] = round(time.time() - t, 1)
                with open(OUT_JSON, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r) + "\n")
                print(
                    f"{arm:16s} sd={sd} k={k} macro={r['macro']:.4f} S={r['scratch']:.4f} "
                    f"L={r['loc']:.4f} EL={r['edge_loc']:.4f} fpN={r['fp_none']:.4f} "
                    f"b0={r['b0']:.4f} b1={r['b1']:.4f} {r['sec']:.1f}s",
                    flush=True,
                )
    print(f"ALL_54_DONE elapsed={time.time() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
