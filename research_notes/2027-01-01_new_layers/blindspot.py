"""Which kind of information does the 5 % model really miss? (diagnostic, no training of the network, hidden wafers only)

Probe = small MLP on frozen inputs, trained with MANY labels (half of the hidden wafers), scored on the other half.
  L    the network's own 9 log-probabilities
  P    L + everything the network pools (what it could already do with more labels)
  P+g  P + hand-computed information g; a gain over P = something the network cannot see
  P+N  P + the pooled features of an INDEPENDENT network (other labels, other start): the control for "any second opinion"
Rule written before running: a family g is worth a new layer only if P+g beats P by >= +1.0 %p Macro F1
and by more than P+N does. Otherwise that family is closed.
"""
import os
import sys
import time

THREADS = 4
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(THREADS)
from cap import cap  # noqa: E402

JOB = cap(float(sys.argv[sys.argv.index("--cap") + 1]))
sys.path.insert(0, "F:/umm_export/capstone-WM-811K/research_notes/2027-01-01_name_moves")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import ndimage  # noqa: E402

from data import CACHE, CLASSES, DS, NONE, NUM_CLASSES, ROOT, peak_gb  # noqa: E402
from wafer import models as wm  # noqa: E402

torch.set_num_threads(THREADS)
t0, S = time.time(), 96
say = lambda *a: print(f"[{time.time() - t0:5.0f}s {peak_gb()[0]:.2f}GB]", *a, flush=True)


class Lite(DS):
    """Same split as DS, but reads only the wafers it is told to keep."""

    def __init__(self):
        self.size = S
        self.labels = np.load(CACHE + "wm811k_labels.npy")
        self.shapes = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
        self.train, self.val, self.test = self._split(0)

    def keep(self, idx):
        src = np.load(CACHE + "wm811k_96_packed.npy", mmap_mode="r")
        off, n = src.offset, len(src)
        del src
        self.packed = np.empty((len(idx), S, S // 4), np.uint8)
        self.pos = np.full(n, -1, np.int64)
        self.pos[idx] = np.arange(len(idx))
        with open(CACHE + "wm811k_96_packed.npy", "rb") as fh:
            fh.seek(off)
            for i in range(0, n, 1 << 13):
                b = np.fromfile(fh, np.uint8, min(1 << 13, n - i) * S * S // 4).reshape(-1, S, S // 4)
                j = np.searchsorted(idx, [i, i + len(b)])
                self.packed[j[0]:j[1]] = b[idx[j[0]:j[1]] - i]


def native(x, hw):
    """96x96 nearest-neighbour map -> one cell per die, padded with 0 to 96x96."""
    b, r = len(x), torch.arange(S)
    i, j = (((r + 0.5) * S / n[:, None].clamp(max=S)).floor().long() for n in (hw[:, 0], hw[:, 1]))
    ok = (r < hw[:, :1].clamp(max=S))[:, :, None] & (r < hw[:, 1:2].clamp(max=S))[:, None]
    y = x[torch.arange(b)[:, None, None], i.clamp(max=S - 1)[:, :, None], j.clamp(max=S - 1)[:, None]]
    return y * ok


def longest(f):
    """Longest failing path, moving down (straight or one step sideways) and allowed to skip single passing dies."""
    b, h, w = f.shape
    hit, gap, best = torch.zeros(b, w + 2), torch.zeros(b, w + 2), torch.zeros(b)
    for r in range(h):
        p = torch.maximum(hit, gap)
        up = torch.maximum(torch.maximum(p[:, :-2], p[:, 1:-1]), p[:, 2:])
        ug = torch.maximum(torch.maximum(hit[:, :-2], hit[:, 1:-1]), hit[:, 2:])
        hit, gap = F.pad((up + 1) * f[:, r], (1, 1)), F.pad(ug * (1 - f[:, r]), (1, 1))
        best = torch.maximum(best, hit.amax(1))
    return best


def longest_diag(f):
    """Same for the 45-degree cone: steps (1,0), (0,1), (1,1), processed one anti-diagonal at a time."""
    b, h, w = f.shape
    z = lambda: (torch.zeros(b, h + 1), torch.zeros(b, h + 1))
    (h1, g1), (h2, g2), best = z(), z(), torch.zeros(b)
    r = torch.arange(h)
    for d in range(h + w - 1):
        c = d - r
        ok = ((c >= 0) & (c < w)).float()
        v = f[:, r, c.clamp(0, w - 1)] * ok
        p1, p2 = torch.maximum(h1, g1), torch.maximum(h2, g2)
        up = torch.maximum(torch.maximum(p1[:, :-1], p1[:, 1:]), p2[:, :-1])   # from (r-1), (c-1), both
        ug = torch.maximum(torch.maximum(h1[:, :-1], h1[:, 1:]), h2[:, :-1])
        nh, ng = F.pad((up + 1) * v, (1, 0)), F.pad(ug * (1 - v) * ok, (1, 0))
        h2, g2, h1, g1 = h1, g1, nh, ng
        best = torch.maximum(best, nh.amax(1))
    return best


def objects(x, hw):
    """Position, reach and shape of the three largest failing groups (dies with at least one failing neighbour)."""
    h, w = hw
    f = x[:h, :w] == 2
    k = np.ones((3, 3))
    g, n = ndimage.label(f, k)
    size = np.bincount(g.ravel(), minlength=n + 1)
    size[0] = 0
    out = [n, (size >= 3).sum(), (size >= 8).sum(), f.sum() / max(1, (x[:h, :w] > 0).sum())]
    for c in size.argsort()[::-1][:3]:
        if size[c] < 2:
            out += [0.0] * 10
            continue
        i, j = np.nonzero(g == c)
        y, z = (2 * i + 1) / h - 1, (2 * j + 1) / w - 1
        r, a = np.hypot(y, z), np.arctan2(y, z)
        ev = np.linalg.eigvalsh(np.cov(np.stack([i, j])) + 1e-3 * np.eye(2)) if size[c] > 2 else np.array([0.1, 0.5])
        arc = len(np.unique(((a + np.pi) / (2 * np.pi) * 36).astype(int) % 36)) / 36
        box = g[i.min():i.max() + 1, j.min():j.max() + 1] == c
        hole = (ndimage.binary_fill_holes(box) & ~box).sum()
        out += [np.log(size[c]), size[c] / f.sum(), r.min(), r.mean(), r.max(), arc, np.log(ev[1] / ev[0]), np.sqrt(ev[1]) * 4 / min(h, w),
                size[c] / box.size, hole / size[c]]
    return out + [0.0] * (34 - len(out))


def hand_features(x, hw):
    """x: uint8 (B,96,96), hw: (B,2). Returns {family: (B,d)}."""
    X, H = torch.from_numpy(x), torch.from_numpy(hw)
    nat = native(X, H)
    f = (nat == 2).float()
    short = H.min(1).values.clamp(max=S).float()
    fl = f.flip(2)
    path = torch.stack([longest(f), longest(f.transpose(1, 2)), longest_diag(f),
                        longest_diag(torch.stack([torch.roll(fl[b], min(int(H[b, 1]), S) - S, 1) for b in range(len(f))]))], 1).sort(1).values
    path = torch.cat([path, path / short[:, None]], 1)
    yy, xx = torch.meshgrid(*(2 * [(2 * torch.arange(S) + 1) / S - 1]), indexing="ij")
    rho, ang = torch.hypot(yy, xx).flatten(), ((torch.atan2(yy, xx) + np.pi) / (2 * np.pi) * 36).long().flatten() % 36
    fail, on = (X == 2).float().flatten(1), (X > 0).float().flatten(1)

    def dens(idx, n):
        z = lambda v: torch.zeros(len(v), n + 1).index_add_(1, idx, v)[:, :n]
        return z(fail) / z(on).clamp(min=1)
    ring4 = torch.bucketize(rho, torch.tensor([0.3, 0.6, 0.85]))
    sec = dens(torch.where(rho <= 1.02, ring4 * 36 + ang, 144), 144).view(-1, 4, 36)
    harm = torch.fft.rfft(sec, dim=2).abs()[:, :, :8] / 36
    rad = dens(torch.where(rho <= 1.02, (rho * 12).long().clamp(max=11), 12), 12)
    w = torch.tensor([[1., 2, 4], [8, 16, 32], [64, 128, 256]])
    code = F.conv2d(f[:, None], w[None, None], padding=1)[:, 0].long()
    can = torch.arange(512)
    bits = lambda c: torch.stack([(c >> k) & 1 for k in range(9)], -1).view(-1, 3, 3)
    allc = bits(torch.arange(512))
    for t in range(1, 8):
        z = torch.rot90(allc.flip(2) if t >= 4 else allc, t % 4, (1, 2))
        can = torch.minimum(can, (z.reshape(-1, 9) * (2 ** torch.arange(9))).sum(1))
    _, can = can.unique(return_inverse=True)
    on_n = (nat > 0)
    c = torch.where(on_n, can[code], int(can.max()) + 1).flatten(1)
    tex = torch.zeros(len(x), int(can.max()) + 2).scatter_add_(1, c, torch.ones_like(c, dtype=torch.float))[:, :-1]
    tex = (tex / on_n.flatten(1).sum(1, keepdim=True)).sqrt()
    obj = torch.tensor(np.array([objects(a, b) for a, b in zip(nat.numpy(), np.minimum(hw, S))]), dtype=torch.float)
    return {"objects": obj, "paths": path, "angles": torch.cat([sec.sort(2).values.flatten(1), harm.flatten(1)], 1), "radius": rad, "texture3x3": tex}


@torch.inference_mode()
def net_features(m, x):
    X = wm.to_input(torch.from_numpy(x).float()[:, None])
    f6, f12, v12, v6 = m.body(X)
    z = m.zpool
    r = F.adaptive_avg_pool2d(z.r_2d, f6.shape[-2:])
    on = F.adaptive_max_pool2d((X > 0.25).float(), f6.shape[-2:]) > 0.5
    pooled = [z._masked_amax(f6, on), z._masked_avg(f6, on), z._masked_amax(f12, v12 > 0.5), z._masked_avg(f12, v12 > 0.5)]
    for k in ((r < z.r_lo) & on, (r >= z.r_lo) & (r < z.r_hi) & on, (r >= z.r_hi) & on):
        pooled += [z._masked_amax(f6, k), z._masked_avg(f6, k)]
    e = m.norm(z(f6, X))
    return m.fc(e).log_softmax(1), torch.cat([e] + pooled, 1)


def load(seed):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    m.load_state_dict(torch.load(f"{ROOT}/results/name_moves/seed{seed}_k0/base_best.pt", map_location="cpu", weights_only=True))
    return m.eval()


def gauss(X, tr):
    """Column-wise rank -> normal score, ranks taken from the training half only."""
    ref, out = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:12000]], torch.empty(X.shape, dtype=torch.half)
    q = torch.linspace(0, 1, 201)
    for i in range(0, X.shape[1], 64):
        v = X[:, i:i + 64].T.float().contiguous()
        s = torch.quantile(v[:, ref], q, dim=1).T.contiguous()
        u = (torch.searchsorted(s, v, right=True, out_int32=True) + torch.searchsorted(s, v, out_int32=True)).float() / 402
        out[:, i:i + 64] = torch.special.ndtri(u.clamp(0.002, 0.998)).T
    return out


def probe(X, y, w, fold, reps=2, epochs=30):
    """Two-fold out-of-fold class probabilities; class-balanced^0.35 sampling like the real recipe."""
    out = torch.zeros(len(X), NUM_CLASSES)
    for k in range(2):
        tr, te = (fold != k).nonzero()[:, 0], (fold == k).nonzero()[:, 0]
        Z = gauss(X, tr)
        n = torch.bincount(y[tr], w[tr], NUM_CLASSES)
        p = w[tr] * n[y[tr]] ** -0.35
        for rep in range(reps):
            torch.manual_seed(rep)
            net = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(X.shape[1], 128), torch.nn.GELU(), torch.nn.Dropout(0.3), torch.nn.Linear(128, NUM_CLASSES))
            opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
            T = epochs * len(tr) // 512
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
            for _ in range(T):
                b = tr[torch.multinomial(p, 512, replacement=True)]
                opt.zero_grad()
                F.cross_entropy(net(Z[b].float()), y[b]).backward()
                opt.step(); sch.step()
            net.eval()
            with torch.no_grad():
                out[te] += torch.cat([net(Z[a].float()).softmax(1) for a in te.split(4096)]) / reps
    return out


def score(p, y, w):
    c = torch.zeros(NUM_CLASSES, NUM_CLASSES).index_put_((y, p.argmax(1)), w, accumulate=True)
    f1 = 2 * c.diag() / (c.sum(0) + c.sum(1))
    return 100 * f1.mean().item(), 100 * f1, c


if __name__ == "__main__":
    small, stage = "--small" in sys.argv, sys.argv[1]
    OUT = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/1778a738747776d7363b8a78c9a8e230/blindspot" + ("_small" if small else "")
    if stage == "features":
        ds = Lite()
        lot = np.load(ROOT + "/results/lot_recurrence/wm811k_lot.npy", mmap_mode="r")
        idx = np.setdiff1d(ds.hidden(0), ds.labeled_subset(0.05, 1))        # unseen by both networks
        y = ds.labels[idx]
        rng = np.random.default_rng(0)
        nn_, keep = np.nonzero(y == NONE)[0], 30000
        w_none = len(nn_) / keep
        idx = np.sort(np.concatenate([idx[y != NONE], idx[rng.choice(nn_, keep, replace=False)]]))
        if small:
            idx = np.sort(rng.choice(idx, 3000, replace=False))
        ds.keep(idx)
        say("maps loaded, commit %.2f GB" % peak_gb()[1])
        y = torch.from_numpy(ds.labels[idx]).long()
        _, g = np.unique(np.asarray(lot[idx]), return_inverse=True)
        parts = dict(idx=[torch.from_numpy(idx)], y=[y], w=[torch.where(y == NONE, w_none, 1.0)],
                     fold=[torch.from_numpy(rng.integers(0, 2, g.max() + 1)[g])])   # whole lots stay on one side
        nets = [load(0), load(1)]
        os.makedirs(OUT, exist_ok=True)
        torch.save({k: v[0] for k, v in parts.items()}, OUT + "/meta.pt")
        for i in range(0, len(idx), 1000):
            f = f"{OUT}/part_{i:06d}.pt"
            if os.path.exists(f):
                continue
            j = idx[i:i + 1000]
            x = ds.fetch(j, "cpu")[:, 0].numpy().astype(np.uint8)
            d = hand_features(x, ds.shapes[j, :2].astype(np.int64))
            for k, m in enumerate(nets):
                d[f"L{k}"], d[f"F{k}"] = (torch.cat(v) for v in zip(*(net_features(m, x[a:a + 125]) for a in range(0, len(x), 125))))
            torch.save({k: v.half() for k, v in d.items()}, f)
            if i % 5000 == 0:
                say("features", i, "/", len(idx), "commit %.2f GB" % peak_gb()[1])
        say("saved, commit %.2f GB" % peak_gb()[1])
        sys.exit()

    D = torch.load(OUT + "/meta.pt", weights_only=True)
    n, at = len(D["y"]), 0
    for i in range(0, n, 1000):
        for k, v in torch.load(f"{OUT}/part_{i:06d}.pt", weights_only=True).items():
            D.setdefault(k, torch.empty(n, v.shape[1], dtype=torch.half))[i:i + 1000] = v
    y, w, fold = D["y"], D["w"].float(), D["fold"]
    say("feature sizes", {k: v.shape[1] for k, v in D.items() if v.ndim == 2}, "| wafers", len(y), "| per class", torch.bincount(y).tolist(), "| none weight %.2f" % w.max())
    P, fam = ["L0", "F0"], ["objects", "paths", "angles", "radius", "texture3x3"]
    arms = {"network itself": None, "L": ["L0"], "P": P, "P+N (second network)": P + ["L1", "F1"]}
    arms.update({"P+" + k: P + [k] for k in fam})
    arms["P+all five"] = P + fam
    arms["all five, no network"] = fam
    ref = None
    print(f"{'':24}Macro  vs P   " + " ".join(f"{c[:9]:>9}" for c in CLASSES))
    for name, a in arms.items():
        p = D["L0"].float().exp() if a is None else probe(torch.cat([D[k] for k in a], 1), y, w, fold)
        m, f1, c = score(p, y, w)
        ref = m if name == "P" else ref
        print(f"{name:24}{m:5.2f} {'' if ref is None else f'{m - ref:+5.2f}':>6}  " + " ".join(f"{v:9.1f}" for v in f1) + f"   [{time.time() - t0:.0f}s]", flush=True)
    say("done, commit %.2f GB" % peak_gb()[1])
