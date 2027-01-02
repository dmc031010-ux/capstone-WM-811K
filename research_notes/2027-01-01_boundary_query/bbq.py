"""경계마다 고르게 묻기: 둘째와 셋째 묶음을 고르는 규칙 비교 (사전 등록: 사전등록.md)

사용: python -u bbq.py --data D --out O [--seeds 0 1 2] [--rules margin name badge pair]
첫 묶음과 첫 모델은 라벨 고르기 실험의 results/label_pick/s{시드}/rand1_277 을 그대로 쓴다. 끝난 학습은 건너뛴다.
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "문장으로 결함 가르치기", "code"))
from pick import Pool, balanced_pick, features, fit, load_net
from run_spwnet_bench import predict_probs

BUDGET = (277, 1384, 6919)


def badge(p, h, n, taken, seed):
    """기울기 특징 (p - e_예측) x h 위의 k-means++ (Ash 2020)."""
    g = torch.Generator(device=h.device).manual_seed(seed)
    a, h = p - torch.nn.functional.one_hot(p.argmax(1), 9), torch.cat([h, torch.ones_like(h[:, :1])], 1)
    nn, out = (a ** 2).sum(1) * (h ** 2).sum(1), []
    d = nn.masked_fill(taken, 0)
    for _ in range(n):
        c = torch.cumsum(d.double(), 0)
        i = torch.searchsorted(c, torch.rand(1, generator=g, device=h.device, dtype=torch.float64) * c[-1], right=True).clamp(max=len(d) - 1)
        out.append(i)
        d = torch.minimum(d, (nn + nn[i] - 2 * (a @ a[i[0]]) * (h @ h[i[0]])).clamp(min=0))
        d[i] = 0
    return torch.cat(out).cpu().numpy()


def pick(rule, p, h, n, taken, seen, seed):
    if rule == "margin":
        s = np.sort(p, 1)
        m = s[:, -1] - s[:, -2]
        m[taken] = 9
        return np.argsort(m, kind="stable")[:n]
    if rule == "badge":
        return badge(torch.from_numpy(p).to(h.device), h, n, torch.from_numpy(taken).to(h.device), seed)
    if rule == "name":
        q = p[:, seen]
    else:
        q = np.stack([p[:, a].astype(np.float64) * p[:, b] for a, b in itertools.combinations(seen, 2)], 1)
    return balanced_pick(q, n, taken, np.arange(q.shape[1]), np.random.default_rng(seed))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--first", required=True, help="rand1_277 이 있는 라벨 고르기 결과 폴더")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rules", nargs="+", default=["margin", "name", "badge", "pair"])
    ap.add_argument("--last", type=int, default=BUDGET[-1], help="이 예산까지만 돌린다")
    ap.add_argument("--steps", type=int, default=1680)
    ap.add_argument("--every", type=int, default=56)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = Pool(a.data, dev)
    Y = ds.labels[ds.tr]
    N = np.bincount(Y, minlength=9).astype(float)
    for s in a.seeds:
        os.makedirs(os.path.join(a.out, f"s{s}"), exist_ok=True)
        for rule in a.rules:
            sel, ck = np.load(os.path.join(a.first, f"s{s}", "rand1_277.npz"))["sel"], os.path.join(a.first, f"s{s}", "rand1_277.pt")
            for r, n in enumerate(BUDGET[1:]):
                if n > a.last:
                    break
                f, t0 = os.path.join(a.out, f"s{s}", f"{rule}_{n}"), time.time()
                if os.path.exists(f + ".json"):
                    sel, ck = np.load(f + ".npz")["sel"], f + ".pt"
                    continue
                m = load_net(ck, dev)
                p, h = predict_probs(m, ds, ds.tr, dev), features(m, ds, ds.tr, dev) if rule == "badge" else None
                taken = np.zeros(len(Y), bool)
                taken[sel] = True
                sel = np.concatenate([sel, pick(rule, p, h, n - len(sel), taken, np.unique(Y[sel]), 1000 * r + s)])
                assert len(np.unique(sel)) == n
                cnt = np.bincount(Y[sel], minlength=9)
                res, m = fit(ds, os.path.join(a.data, f"enc_s{s}.pt"), sel, (N / np.maximum(cnt, 1))[Y[sel]], 0.0, s, dev, a.steps, a.every)
                np.savez_compressed(f + ".npz", sel=sel)
                torch.save(m.state_dict(), f + ".pt")
                res.update(rule=rule, n=n, seed=s, counts=cnt.tolist())
                with open(f + ".json", "w", encoding="utf-8") as fh:
                    json.dump(res, fh)
                ck = f + ".pt"
                v, l = res["best"]["val"]["all"], res["last"]["val"]["all"]                       # Test는 관문을 통과한 뒤에만 연다
                print(f"[s{s} {rule}_{n}] val={v['macro_f1']:.4f}@{res['best_step']} last={l['macro_f1']:.4f} "
                      f"S={v['per_class_f1']['Scratch']:.3f} counts={cnt.tolist()} {time.time()-t0:.0f}s", flush=True)
    if dev.type == "cuda":
        print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)


if __name__ == "__main__":
    main()
