"""Will this wafer's failure pattern repeat on the rest of its lot? The sibling wafers give the answer, not people.

Prereg: research_notes/2027-01-01_lot_recurrence/사전등록.md
A wafer repeats when its hidden siblings fail at least 10 points more than usual inside its pattern.
  A  : the same sum on one more wafer of the lot
  B  : the same sum on three more wafers (the line to reach)
  C0 : hand-made numbers of the map and one more wafer, tree model
  C  : C0 plus frozen R1 features of both wafers, tree model
  D  : inputs of C, the same 0.13M encoder trained on recurrence
  C1, D1 : C and D without the second wafer
--stage dev scores the lots that were already looked at; --stage final opens the others.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from run_spwnet_v2_tournament import _make_scheduler
from wafer import augment
from wafer.data import NUM_CLASSES, unpack2bit
from wafer.engine import set_seed
from wafer.models import build_model, to_input

TH = 0.10    # extra failures inside the pattern; an unrelated lot of the same product gets here 0.8% of the time (dev lots)
COPY = 0.9   # same-lot wafers more alike than this are one wafer recorded twice
NONE = NUM_CLASSES - 1
OWN, PAIR = 8, 5   # numbers per wafer, numbers per pair of wafers
LOTS, LOOKED = 27480, 7000   # usable lots, and how many of them were looked at while the definition was chosen


def product_groups(lot, shape):
    """Group number per wafer. Same grid size, or ever seen together in one lot, means one product group."""
    size = np.unique(shape[:, :2], axis=0, return_inverse=True)[1].reshape(-1)
    _, first, inv = np.unique(lot, return_index=True, return_inverse=True)
    n = size.max() + 1
    links = coo_matrix((np.ones(len(size)), (size, size[first][inv])), shape=(n, n))
    return connected_components(links, directed=False)[1][size]


def usable(lot, product, keep, min_wafers=10, min_lots=6):
    """Rows (sorted by lot) and lot numbers of kept wafers in big enough lots of products with enough such lots."""
    rows = np.nonzero(keep)[0]
    key, inv, cnt = np.unique(product[rows].astype(np.int64) * 10 ** 6 + lot[rows], return_inverse=True, return_counts=True)
    p, good = key // 10 ** 6, cnt >= min_wafers
    good &= np.bincount(p[good], minlength=product.max() + 1)[p] >= min_lots
    m = good[inv]
    rows, L = rows[m], np.unique(inv[m], return_inverse=True)[1]
    order = np.argsort(L, kind="stable")
    return rows[order], L[order]


@torch.no_grad()
def copies(packed, L, step=64):
    """True for wafers whose failures match another wafer of the same lot die by die."""
    end = np.cumsum(np.bincount(L))
    out = []
    for a in range(0, len(end), step):
        s = slice(end[a - 1] if a else 0, end[min(a + step, len(end)) - 1])
        x = unpack2bit(packed[s]).flatten(1)
        v = (x > 0).float()
        z = ((x > 1).float() - (x > 1).sum(1, keepdim=True) / v.sum(1, keepdim=True)) * v
        z = F.normalize(z, dim=1)
        l = torch.as_tensor(L[s], device=x.device)
        c = (z @ z.T) * (l[:, None] == l[None])
        out.append(c.fill_diagonal_(0).amax(1) > COPY)
    return torch.cat(out).cpu().numpy()


def small(x):
    """Maps {0, 1, 2} to 24x24: failure density [B, 576] and the cells that lie on the wafer."""
    v = F.avg_pool2d((x > 0).float(), 4)
    d = F.avg_pool2d((x > 1).float(), 4) / v.clamp_min(1e-6) * (v > 0.25)
    return d.flatten(1), (v > 0.25).float().flatten(1)


def coarse(a, b, w, f):
    """Two 24x24 maps averaged over f x f cells, and the cells that still count."""
    p = lambda m: F.avg_pool2d(m.view(-1, 1, 24, 24), f).flatten(1)
    c = p(w)
    return p(a * w) / c.clamp_min(1e-6), p(b * w) / c.clamp_min(1e-6), (c > 0.25).float()


def masked_corr(a, b, w):
    """Correlation over the cells w (last dimension). A constant map gives 0."""
    n = w.sum(-1, keepdim=True).clamp_min(1)
    a = (a - (a * w).sum(-1, keepdim=True) / n) * w
    b = (b - (b * w).sum(-1, keepdim=True) / n) * w
    return (a * b).sum(-1) / ((a * a).sum(-1) * (b * b).sum(-1) + 1e-12).sqrt()


def draw_offsets(n, generator=None):
    """Three different offsets in 1..n-1 for each wafer, n = size of its lot (at most 25)."""
    u = torch.rand(len(n), 24, generator=generator, device=n.device)
    u[torch.arange(24, device=n.device) >= n[:, None] - 1] = 2
    return u.argsort(1)[:, :3] + 1


def turn(x, x2):
    """The training recipe's rotation and flip, the same for both wafers."""
    return augment.hflip(augment.rotate(torch.cat([x, x2], 1))).chunk(2, 1)


class Lots:
    """Packed maps sorted by lot, lot sums, and the usual map of each lot's product without that lot."""

    def __init__(self, packed, L, product, dies):
        dev = packed.device
        self.packed, self.L = packed, torch.as_tensor(L, device=dev)
        self.size = torch.as_tensor(np.log(dies), dtype=torch.float32, device=dev)
        self.n = torch.bincount(self.L)
        self.start = self.n.cumsum(0) - self.n
        self.sum = torch.zeros(len(self.n), 576, device=dev)
        for i in range(0, len(packed), 8192):
            self.sum.index_add_(0, self.L[i:i + 8192], small(unpack2bit(packed[i:i + 8192]))[0])
        p = torch.as_tensor(product, device=dev)
        total = torch.zeros(int(p.max()) + 1, 576, device=dev).index_add_(0, p, self.sum)
        self.base = (total[p] - self.sum) / (torch.bincount(p, self.n)[p] - self.n).float()[:, None]

    def siblings(self, rows, offsets):
        """The wafers that come `offsets` places later, going round inside the lot."""
        start, n = self.start[self.L[rows]][:, None], self.n[self.L[rows]][:, None]
        return start + (rows[:, None] - start + offsets) % n

    def look(self, rows, sib):
        """What the model is shown (the wafer, one more wafer, two sets of numbers), the hidden answer y, comparison B.

        y uses only the siblings outside `sib`; the model gets the first of the three, B gets all three.
        """
        b, l = len(rows), self.L[rows]
        x = unpack2bit(self.packed[torch.cat([rows[:, None], sib], 1).flatten()])
        d, v = (m.view(b, 4, 576) for m in small(x))
        base, w = self.base[l], v[:, 0]
        c = w.sum(1)
        e = (d - base[:, None]) * w[:, None]                                    # failures over the product's usual map
        rest = ((self.sum[l] - d.sum(1)) / (self.n[l] - 4)[:, None] - base) * w
        around = lambda m: 9 * F.avg_pool2d(m.view(-1, 1, 24, 24), 3, 1, 1).flatten(1)
        z = (around(e[:, 0]) / around(w).clamp_min(1)).clamp_min(0) * w         # this wafer's pattern
        z = z / z.sum(1, keepdim=True).clamp_min(1e-6)
        extra = lambda m: (z * m).sum(1) - (m.sum(1) / c).clamp_min(0)          # inside the pattern, beyond a general increase

        up, up2 = e[:, 0].clamp_min(0), e[:, 1].clamp_min(0)
        mean = up.sum(1) / c
        spread = (((up - mean[:, None]) ** 2 * w).sum(1) / c).sqrt()
        clump = masked_corr(up, (around(up) - up) / (around(w) - w).clamp_min(1), w)
        fail = (d * v).sum(2) / v.sum(2)
        own = torch.stack([masked_corr(d[:, 0], base, w), fail[:, 0], self.size[rows], extra(e[:, 0]),
                           1 / (z * z).sum(1).clamp_min(1e-9) / c, mean, spread, clump], 1)
        pair = torch.stack([extra(e[:, 1])] + [masked_corr(*coarse(up, up2, w, f)) for f in (1, 2, 4)] + [fail[:, 1]], 1)
        x = x.view(b, 4, 1, 96, 96)
        return (x[:, 0], x[:, 1], own, pair), extra(rest), extra(e[:, 1:].mean(1))


def over(y, levels):
    """One yes/no target per level: is the extra failure above it?"""
    return (y[:, None] > y.new_tensor(levels)).float()


class RepeatNet(nn.Module):
    """One encoder, two answers: the chance of repeating from one wafer, and after one more wafer of its lot.

    With more levels than TH the heads also learn the other questions; forward always answers the one for TH.
    """

    def __init__(self, levels=(TH,)):
        super().__init__()
        self.levels, self.at = tuple(levels), tuple(levels).index(TH)
        self.enc = build_model("wmr131k_rzp", NUM_CLASSES)
        self.k = self.enc.feat_dim + OWN
        head = lambda d: nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, len(levels)))
        self.one, self.two = head(self.k), head(self.k + self.enc.feat_dim + 56 + PAIR)

    def read(self, x, x2, own, pair):
        f, m, v = self.enc.encode_with_spatial(to_input(torch.cat([x, x2])))
        (f1, f2), (m1, m2) = f.float().chunk(2), m.float().flatten(2).chunk(2)
        same = masked_corr(m1, m2, (v.chunk(2)[0] > 0.5).float().flatten(2))  # same pattern in the same place, per channel
        return torch.cat([f1, own, f2, same, pair], 1)

    def answers(self, z):
        return self.one(z[:, :self.k]), self.two(z)

    def forward(self, x, x2, own, pair):
        return tuple(a[:, self.at] for a in self.answers(self.read(x, x2, own, pair)))


def train(lots, rows, init, seed, epochs, lr, bs=256, levels=(TH,)):
    """Start from the encoder weights `init` and learn both answers; three siblings are drawn anew for every wafer and epoch."""
    dev = rows.device
    amp = dev.type == "cuda"
    set_seed(seed)
    net = RepeatNet(levels).to(dev)
    net.enc.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
    steps = len(rows) // bs
    sched = _make_scheduler(opt, epochs * steps, steps)
    scaler = torch.amp.GradScaler(enabled=amp)
    net.train()
    for ep in range(1, epochs + 1):
        t0, total, order = time.time(), torch.zeros(2, device=dev), rows[torch.randperm(len(rows), device=dev)]
        for i in range(steps):
            b = order[i * bs:(i + 1) * bs]
            (x, x2, own, pair), y, _ = lots.look(b, lots.siblings(b, draw_offsets(lots.n[lots.L[b]])))
            with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=amp):
                answers = net.answers(net.read(*turn(x, x2), own, pair))
            loss = torch.stack([F.binary_cross_entropy_with_logits(a.float(), over(y, levels)) for a in answers])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss.sum()).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.detach()
        print("  epoch %2d  loss one map %.4f, with one more wafer %.4f  %.0fs" % (ep, *(total / steps).tolist(), time.time() - t0), flush=True)
    return net


@torch.no_grad()
def score(net, lots, rows, frozen=False, bs=256):
    """Answers when the next three wafers of the lot are the ones tested. With frozen=True also the inputs of the tree models."""
    net.eval()
    out = {k: [] for k in ("D1", "D", "A", "B", "y") + (("C1", "C0", "C") if frozen else ())}
    k, f, at = net.k, net.enc.feat_dim, net.at
    for b in rows.split(bs):
        shown, y, b3 = lots.look(b, lots.siblings(b, torch.tensor([[1, 2, 3]], device=b.device)))
        z = net.read(*shown)
        for key, a in zip(("D1", "D"), net.answers(z)):
            out[key].append(a[:, at])
        out["A"].append(shown[3][:, 0])
        out["B"].append(b3)
        out["y"].append(y)
        if frozen:
            name, name2 = net.enc.fc(z[:, :f]), net.enc.fc(z[:, k:k + f])
            out["C1"].append(torch.cat([z[:, :k], name], 1))
            out["C0"].append(torch.cat(shown[2:], 1))
            out["C"].append(torch.cat([z, name, name2], 1))
    return {k: torch.cat(v).float().cpu().numpy() for k, v in out.items()}


def gate(auc):
    """The registered rule on the fold averages over seeds."""
    b, c, d = (np.asarray(auc[k]) for k in "BCD")
    return bool(d.mean() >= b.mean() and (d - b).min() >= -0.005 and (d > c).all())


def claim(folder, config):
    """Open a folder for one training setting. Refuse if it already holds weights trained with another setting."""
    path = os.path.join(folder, "config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
        if old != config:
            sys.exit(f"{folder} was trained with {old}, not {config}: use a new --tag")
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=1)


def folds(defect, group, seen, stage):
    """Three splits by product group: train on every lot of two parts, score the stage's lots of the third."""
    from sklearn.model_selection import GroupKFold

    cand = np.nonzero(defect)[0]
    for tr, te in GroupKFold(3).split(cand, groups=group[cand]):
        yield cand[tr], cand[te][seen[cand[te]] == (stage == "dev")]


def prepare(a, init, dev):
    """Usable wafers sorted by lot: Lots on the device, product group, lots already looked at, wafers R1 calls a defect."""
    lot, shape, fail = np.load(a.lots), np.load(os.path.join(a.records, "wm811k_shapes_dies.npy")), np.load(os.path.join(a.records, "fail_ratio.npy"))
    product = np.unique(shape, axis=0, return_inverse=True)[1].reshape(-1)

    def load(rows):
        packed = torch.empty((len(rows), 96, 24), dtype=torch.uint8, device=dev)
        for i in range(0, len(rows), 8192):
            maps = np.load(os.path.join(a.cache, "wm811k_96_packed.npy"), mmap_mode="r")  # reopened so that read pages do not pile up in RAM
            packed[i:i + 8192] = torch.from_numpy(np.array(maps[rows[i:i + 8192]])).to(dev)
        return packed

    path = os.path.join(a.out, "wafers.npz")
    if os.path.exists(path):
        w = np.load(path)
        rows, L, seen, defect = w["rows"], w["L"], w["seen"], w["defect"]
        packed = load(rows)
    else:
        rows, L = usable(lot, product, fail > 0.005)
        assert L.max() + 1 == LOTS, "the lots differ from the ones the definition was chosen on"
        looked = np.zeros(len(lot), bool)
        looked[rows] = np.isin(L, np.random.default_rng(0).choice(LOTS, LOOKED, replace=False))
        packed, first = load(rows), np.full(len(lot), -1)
        first[rows] = np.arange(len(rows))
        keep = np.zeros(len(lot), bool)
        keep[rows[~copies(packed, L)]] = True
        rows, L = usable(lot, product, keep)
        packed, seen = packed[torch.from_numpy(first[rows]).to(dev)], looked[rows]
        net = RepeatNet().to(dev).eval()
        net.enc.load_state_dict(init)
        with torch.no_grad(), torch.amp.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            defect = torch.cat([net.enc(to_input(unpack2bit(p))).argmax(1) != NONE for p in packed.split(1024)]).cpu().numpy()
        np.savez(path, rows=rows, L=L, seen=seen, defect=defect)
    of_lot = np.unique(product[rows[np.unique(L, return_index=True)[1]]], return_inverse=True)[1]
    return Lots(packed, L, of_lot, shape[rows, 2]), product_groups(lot, shape)[rows], seen, defect


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("dev", "final"), default="dev")
    p.add_argument("--tag", default="t1", help="one tag per training setting")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--levels", type=float, nargs="+", help="ask several thresholds at once in training (must include 0.1); scoring uses 0.1")
    p.add_argument("--init", default=os.path.join(REPO, "results/tourney_ft_wmr131k_rzp_diegrid/seed0/wmr131k_rzp_diegrid_best.pt"))
    p.add_argument("--cache", default="F:/umm_export/umm_models/wafer_cache")
    p.add_argument("--records", default="F:/umm_export/umm_records/wafer_cache")
    p.add_argument("--lots", default=os.path.join(REPO, "results/lot_recurrence/wm811k_lot.npy"), help="lot number of every wafer")
    p.add_argument("--out", default=os.path.join(REPO, "results/lot_recurrence"))
    a = p.parse_args()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    t0, dev, folder = time.time(), torch.device("cuda" if torch.cuda.is_available() else "cpu"), os.path.join(a.out, a.tag)
    levels = tuple(a.levels or (TH,))
    claim(folder, dict(epochs=a.epochs, lr=a.lr, bs=a.bs, init=os.path.abspath(a.init), **(dict(levels=a.levels) if a.levels else {})))
    init = torch.load(a.init, map_location="cpu", weights_only=True)
    lots, group, seen, defect = prepare(a, init, dev)
    on = lambda rows: torch.from_numpy(rows).to(dev)
    frozen = RepeatNet().to(dev)
    frozen.enc.load_state_dict(init)
    print("%d lots, %d wafers, %d called a defect  %.0fs" % (len(lots.n), len(defect), defect.sum(), time.time() - t0), flush=True)
    trees = ("C1", "C0", "C")
    auc, kept = {k: [] for k in ("A", "B") + trees + ("D1", "D")}, []
    for f, (tr, te) in enumerate(folds(defect, group, seen, a.stage)):
        assert not set(group[tr]) & set(group[te])
        x, s = score(frozen, lots, on(tr), frozen=True), score(frozen, lots, on(te), frozen=True)
        t = s["y"] > TH
        for k in trees:
            tree = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=5.0, random_state=0)
            s[k] = tree.fit(x[k], x["y"] > TH).predict_proba(s[k])[:, 1]
        runs = []
        for seed in a.seeds:
            path = os.path.join(folder, f"net_f{f}_s{seed}.pt")
            if os.path.exists(path):
                net = RepeatNet(levels).to(dev)
                net.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
            else:
                print(f" fold {f} seed {seed}: train on {len(tr)} wafers", flush=True)
                net = train(lots, on(tr), init, seed, a.epochs, a.lr, a.bs, levels)
                torch.save(net.state_dict(), path)
            runs.append(score(net, lots, on(te)))
        for k in ("A", "B") + trees:
            auc[k].append(float(roc_auc_score(t, s[k])))
        for k in ("D1", "D"):
            auc[k].append([float(roc_auc_score(t, r[k])) for r in runs])
        kept.append(dict(rows=te, fold=np.full(len(te), f), group=group[te], **{k: s[k] for k in ("y", "A", "B") + trees}, **{k: np.stack([r[k] for r in runs], 1) for k in ("D1", "D")}))
        print("fold %d, %5d wafers, %.1f%% repeat | " % (f, len(te), 100 * t.mean()) + "  ".join(
            "%s %s" % (k, " ".join("%.3f" % v for v in np.atleast_1d(auc[k][-1]))) for k in auc) + "  %.0fs" % (time.time() - t0), flush=True)
    mean = {k: [float(np.mean(v)) for v in auc[k]] for k in auc}
    print("mean of folds: " + "  ".join("%s %.4f" % (k, np.mean(mean[k])) for k in mean))
    print("D - B per fold: %s | D - C per fold: %s" % tuple(" ".join("%+.4f" % (d - r) for d, r in zip(mean["D"], mean[k])) for k in "BC"))
    print("registered rule on %s lots: %s" % (a.stage, "pass" if gate(mean) else "fail"))
    np.savez(os.path.join(folder, f"scores_{a.stage}.npz"), **{k: np.concatenate([w[k] for w in kept]) for k in kept[0]})
    with open(os.path.join(folder, f"{a.stage}.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(stage=a.stage, seeds=a.seeds, auc=auc, fold_mean=mean, passed=gate(mean), seconds=round(time.time() - t0),
                       vram_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2)), fh, indent=1)


if __name__ == "__main__":
    main()
