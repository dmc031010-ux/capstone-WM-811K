"""문장이 첫 라벨을 고른다 (사전 등록: ../사전_등록_라벨_고르기.md)

사용: python -u pick.py prep|pilot|stage1|stage2 --data D --free F --out O [--seeds 0 1 2]
끝난 학습은 건너뛰므로 같은 명령을 다시 돌리면 이어서 한다. 웨이퍼 자리는 모두 풀(ds.tr) 안의 순번이다.
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
import run_spwnet_v2_tournament as T
from run_spwnet_bench import compute_metrics, predict_probs
from wafer import augment as A
from wafer import models as wm
from wafer.data import CLASSES, unpack2bit
from wafer.engine import set_seed

BUDGET, ARMS = (277, 1384, 6919), ("rand", "km", "tab", "ours")
RARE = [CLASSES.index(c) for c in ("Donut", "Random", "Scratch", "Near-full")]


class Pool:
    def __init__(self, d, dev):
        self.d, self.labels = d, np.load(os.path.join(d, "wm811k_labels.npy"))
        self.dies = np.load(os.path.join(d, "wm811k_shapes_dies.npy"))[:, 2]
        lab = np.nonzero(self.labels >= 0)[0]
        self.pos = np.full(len(self.labels), -1, np.int64)
        self.pos[lab] = np.arange(len(lab))
        buf, n = np.empty(len(lab) * 96 * 24, np.uint8), 0
        with gzip.open(os.path.join(d, "packed_labeled_172950.bin.gz"), "rb") as fh:
            while n < len(buf):
                n += fh.readinto(memoryview(buf)[n:n + (1 << 25)])
        self.packed = torch.from_numpy(buf.reshape(-1, 96, 24)).to(dev)
        self.va, self.te = (np.load(os.path.join(d, "splits", f"random_{k}.npy")) for k in ("va", "te"))
        self.tr = np.setdiff1d(lab, np.concatenate([self.va, self.te]))

    def fetch(self, idx, device):
        return unpack2bit(self.packed[torch.from_numpy(self.pos[np.asarray(idx)]).to(self.packed.device)])


def load_net(path, dev, encoder=False):
    m = wm.build_model("wmr131k_rzp", 9)
    miss, unexp = m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=False)
    assert not unexp and sorted(miss) == (["fc.bias", "fc.weight"] if encoder else []), (miss, unexp)
    return m.to(dev)


@torch.no_grad()
def features(m, ds, idx, dev, bs=1024):
    m.eval()
    return torch.cat([m.encode_with_spatial(wm.to_input(ds.fetch(idx[i:i + bs], dev)))[0].float() for i in range(0, len(idx), bs)])


def two_numbers(x):
    """웨이퍼마다 불량률과 이웃 닮음(24x24 Moran's I)."""
    x = x.reshape(-1, 1, 96, 96)
    die, fail = F.avg_pool2d((x > 0).float(), 4), F.avg_pool2d((x == 2).float(), 4)
    k = torch.ones(1, 1, 3, 3, device=x.device)
    k[0, 0, 1, 1] = 0
    r, m = fail.sum((1, 2, 3), keepdim=True) / die.sum((1, 2, 3), keepdim=True), (die > .5).float()
    z = (fail / die.clamp(min=1e-3) - r) * m
    s = lambda v: v.sum((1, 2, 3))
    i = s(z * F.conv2d(z, k, padding=1)) / s(m * F.conv2d(m, k, padding=1)) / (s(z ** 2) / s(m)).clamp(min=1e-8)
    return torch.stack([r[:, 0, 0, 0], i], 1)


def table_cells(h, bins=8):
    """두 숫자의 표에서 웨이퍼가 든 칸 (N, 채워진 칸 수) 0/1."""
    c = np.zeros(len(h), np.int64)
    for v in (np.log(h[:, 0] + 1e-3), h[:, 1]):
        lo, hi = np.percentile(v, [.5, 99.5])
        c = c * bins + np.clip(((v - lo) / (hi - lo) * bins).astype(np.int64), 0, bins - 1)
    return np.eye(bins * bins, dtype=np.float32)[c][:, np.unique(c)]


def balanced_pick(p, n, taken, seen, rng):
    """이름을 고르게 뽑고, 그 이름일 확률에 비례해 웨이퍼 n장을 뽑는다. 반환: 고른 자리, 모든 웨이퍼의 뽑힐 확률."""
    p = p[:, seen].astype(np.float64)
    q = (p / p[~taken].sum(0)).mean(1)
    left = np.nonzero(~taken)[0]
    full = np.zeros(len(left), bool)
    while True:
        c = (n - full.sum()) / q[left][~full].sum()
        new = ~full & (c * q[left] >= 1)
        if not new.any():
            break
        full |= new
    pi = np.minimum(1, c * q)
    o = rng.permutation(left)
    cs = np.cumsum(pi[o])
    sel = o[np.searchsorted(cs, (rng.random() + np.arange(n)) * cs[-1] / n, side="right")]
    assert len(np.unique(sel)) == n and not taken[sel].any()
    return sel, pi


def kmeans_pick(f, n, seed):
    """군집 n개를 만들고 중심에 가장 가까운 한 장씩. 빈 군집 수만큼은 큰 군집에서 한 장 더."""
    f = F.normalize(f, dim=1)
    c = f[torch.randperm(len(f), generator=torch.Generator().manual_seed(seed))[:n].to(f.device)].clone()
    for it in range(21):
        d, a = (torch.cat(z) for z in zip(*(torch.cdist(b, c).min(1) for b in f.split(8192))))
        size = torch.bincount(a, minlength=n)
        if it < 20:
            c = torch.where(size[:, None] > 0, torch.zeros_like(c).index_add_(0, a, f) / size.clamp(min=1)[:, None], c)
    a, d, size = a.cpu().numpy(), d.cpu().numpy(), size.cpu().numpy()
    o, rank = np.lexsort((d, a)), np.empty(len(a), np.int64)
    rank[o] = np.arange(len(a)) - (np.cumsum(size) - size)[a[o]]
    take = (size > 0).astype(np.int64)
    take[np.argsort(-size, kind="stable")[:n - take.sum()]] += 1
    sel = np.nonzero(rank < take[a])[0]
    assert len(sel) == n
    return sel, (take / np.maximum(size, 1))[a]


def sample_prob(y, w, tau):
    """종류별 몫 = (w로 추정한 자연 장수)^0.35, 종류 안에서는 w^tau. w가 모두 같으면 BalancedSampler(power=0.35)와 같다."""
    v = w ** tau
    p = np.bincount(y, weights=w, minlength=9)[y] ** .35 * v / np.bincount(y, weights=v, minlength=9)[y]
    return p / p.sum()


def fit(ds, enc, sel, w, tau, seed, dev, steps=1680, every=56, bs=256):
    set_seed(seed)
    m, idx, rng = load_net(enc, dev, encoder=True), ds.tr[sel], np.random.default_rng(seed)
    prob = sample_prob(ds.labels[idx], w, tau)
    o = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sch, scaler = T._make_scheduler(o, steps, steps // 12), torch.amp.GradScaler(enabled=dev.type == "cuda")
    both = lambda: {n: T._stratify(ds.labels[i], predict_probs(m, ds, i, dev), ds.dies[i]) for n, i in (("val", ds.va), ("test", ds.te))}
    best = -1.0
    for t in range(1, steps + 1):
        m.train()
        b = idx[rng.choice(len(idx), bs, p=prob)]
        with torch.no_grad():
            x = wm.to_input(A.hflip(A.rotate(ds.fetch(b, dev))))
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = F.cross_entropy(m(x), torch.from_numpy(ds.labels[b]).to(dev))
        scaler.scale(loss).backward()
        before = scaler.get_scale()
        scaler.step(o)
        scaler.update()
        if scaler.get_scale() >= before:
            sch.step()
        if t % every == 0:
            v = compute_metrics(ds.labels[ds.va], predict_probs(m, ds, ds.va, dev))["macro_f1"]
            if v > best:
                best, best_t, keep = v, t, {k: z.detach().clone() for k, z in m.state_dict().items()}
    assert np.isfinite(loss.item())
    res = dict(best_step=best_t, last=both())
    m.load_state_dict(keep)
    return dict(res, best=both()), m


class Lab:
    """고르기와 학습을 이름 하나에 파일 하나로 저장한다."""

    def __init__(self, a, ds, dev, seed, off=0):
        self.a, self.ds, self.dev, self.seed, self.off = a, ds, dev, seed, off
        self.enc = os.path.join(a.data, f"enc_s{seed}.pt")
        z = np.load(os.path.join(a.out, f"pool_s{seed}.npz"))
        self.p0, self.f = z["p0"], torch.from_numpy(z["f"]).to(dev)
        self.cell = table_cells(np.load(os.path.join(a.out, "two_numbers.npy")))

    def path(self, name, ext):
        return os.path.join(self.a.out, f"s{self.seed}{'_pilot' if self.off else ''}", name + ext)

    def first(self, arm, n):
        M, s = len(self.ds.tr), self.seed + self.off
        if arm == "rand":
            lab = np.load(os.path.join(self.ds.d, "splits", f"random_lab_s{self.seed}.npy"))
            if n < len(lab):
                lab = np.random.default_rng(900 + s).permutation(lab)[:n]
            return np.searchsorted(self.ds.tr, lab), np.full(M, n / M)
        if arm == "km":
            return kmeans_pick(self.f, n, s)
        p = self.cell if arm == "tab" else self.p0
        return balanced_pick(p, n, np.zeros(M, bool), np.arange(p.shape[1]), np.random.default_rng(500 + s))

    def second(self, arm, n):
        n1 = BUDGET[BUDGET.index(n) - 1]
        z = np.load(self.path(f"{arm}1_{n1}", ".npz"))
        p1 = predict_probs(load_net(self.path(f"{arm}1_{n1}", ".pt"), self.dev), self.ds, self.ds.tr, self.dev)
        taken = np.zeros(len(p1), bool)
        taken[z["sel"]] = True
        s2, pi2 = balanced_pick(p1, n - n1, taken, np.unique(self.ds.labels[self.ds.tr[z["sel"]]]),
                                np.random.default_rng(700 + self.seed + self.off))
        return np.concatenate([z["sel"], s2]), 1 - (1 - z["pi"]) * (1 - pi2)

    def run(self, arm, rounds, n, tau, tag=""):
        name, t0 = f"{arm}{rounds}_{n}{tag}", time.time()
        js = self.path(name, ".json")
        if os.path.exists(js):
            return json.load(open(js, encoding="utf-8"))
        os.makedirs(os.path.dirname(js), exist_ok=True)
        sel, pi = self.first(arm, n) if rounds == 1 else self.second(arm, n)
        assert len(np.unique(sel)) == n and pi[sel].min() > 0
        np.savez_compressed(self.path(name, ".npz"), sel=sel, pi=pi.astype(np.float32))
        cnt = np.bincount(self.ds.labels[self.ds.tr[sel]], minlength=9)
        res, m = fit(self.ds, self.enc, sel, 1 / pi[sel], tau, self.seed, self.dev, self.a.steps, self.a.every)
        torch.save(m.state_dict(), self.path(name, ".pt"))
        res.update(name=name, seed=self.seed, tau=tau, counts=cnt.tolist())
        with open(js, "w", encoding="utf-8") as fh:
            json.dump(res, fh)
        v, t, l = (res[k][s]["all"] for k, s in (("best", "val"), ("best", "test"), ("last", "test")))
        print(f"[s{self.seed}{'p' if self.off else ''} {name}] val={v['macro_f1']:.4f}@{res['best_step']} test={t['macro_f1']:.4f} last={l['macro_f1']:.4f} "
              f"S={v['per_class_f1']['Scratch']:.3f}/{t['per_class_f1']['Scratch']:.3f} counts={cnt.tolist()} {time.time()-t0:.0f}s", flush=True)
        return res


def prep(a, ds, dev):
    f = os.path.join(a.out, "two_numbers.npy")
    if not os.path.exists(f):
        np.save(f, torch.cat([two_numbers(ds.fetch(ds.tr[i:i + a.bs], dev)) for i in range(0, len(ds.tr), a.bs)]).cpu().numpy())
    for s in a.seeds:
        f = os.path.join(a.out, f"pool_s{s}.npz")
        if not os.path.exists(f):
            t0 = time.time()
            p0 = predict_probs(load_net(os.path.join(a.free, f"free_s{s}.pt"), dev), ds, ds.tr, dev, a.bs)
            fe = features(load_net(os.path.join(a.data, f"enc_s{s}.pt"), dev, encoder=True), ds, ds.tr, dev, a.bs).cpu().numpy()
            np.savez(f, p0=p0, f=fe)
            print(f"[prep s{s}] {time.time()-t0:.0f}s", flush=True)
        lab = Lab(a, ds, dev, s)
        for n in BUDGET[:2]:
            for arm in ARMS:
                sel, pi = lab.first(arm, n)
                y = ds.labels[ds.tr[sel]]
                est = np.bincount(y, weights=1 / pi[sel], minlength=9).round().astype(int)
                print(f"[prep s{s} {arm:4s} {n}] rare={np.isin(y, RARE).sum():4d} defects={(y != 8).sum():4d} counts={np.bincount(y, minlength=9).tolist()} natural estimate={est.tolist()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "pilot", "stage1", "stage2"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--free", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1680)
    ap.add_argument("--every", type=int, default=56)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--only", nargs="+", help="이 이름의 실행만 한다 (예: ours1_277 ours2_1384)")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda")
    os.makedirs(a.out, exist_ok=True)
    ds, tf = Pool(a.data, dev), os.path.join(a.out, "tau.json")
    if a.mode == "prep":
        return prep(a, ds, dev)
    if a.mode == "pilot":
        lab, val = Lab(a, ds, dev, 0, off=100), {}
        lab.run("rand", 1, BUDGET[0], 1.0)
        for tau in (0.0, 0.5, 1.0):
            r = [lab.run("rand", 2, BUDGET[1], tau, f"_t{tau}"), lab.run("ours", 1, BUDGET[1], tau, f"_t{tau}")]
            val[tau] = float(np.mean([z["best"]["val"]["all"]["macro_f1"] for z in r]))
        tau = max(val, key=val.get)
        json.dump(dict(tau=tau, val=val), open(tf, "w"))
        return print("tau", tau, val, flush=True)
    tau = json.load(open(tf))["tau"]
    for s in a.seeds:
        lab = Lab(a, ds, dev, s)
        for arm in ARMS:
            for rounds, n in ((1, BUDGET[0]), (1, BUDGET[1]), (2, BUDGET[1])) if a.mode == "stage1" else ((1, BUDGET[2]), (2, BUDGET[2])):
                if not a.only or f"{arm}{rounds}_{n}" in a.only:
                    lab.run(arm, rounds, n, tau)
    if dev.type == "cuda":
        print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)


if __name__ == "__main__":
    main()
