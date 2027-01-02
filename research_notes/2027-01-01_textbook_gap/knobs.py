"""교과서 모델로 라벨 1,384장을 한 번에 고르는 방법들을 짧은 학습으로 빨리 비교한다 (탐색용, Val만 본다).

사용: python -u knobs.py --data D --pick results/label_pick --out O [--seeds 0] [--rules ours c0.1 ...] [--steps 840]
규칙: ours(이름 고르게, 확률에 비례) c<배수>(none 확률에 곱함) a<지수>(확률의 거듭제곱) argmax(1순위가 k인 것 중 무작위)
      top(이름마다 확률 높은 순) margin(1, 2순위 차이가 작은 순) rand
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "문장으로 결함 가르치기", "code"))
import pick as P

SHARE = np.array([.65 / 8] * 8 + [.35])  # 학습 배치의 종류별 몫은 모든 규칙에서 같다


def choose(rule, p, n, rng):
    M, no = len(p), np.zeros(len(p), bool)
    if rule == "rand":
        return rng.permutation(M)[:n]
    if rule == "margin":
        s = np.sort(p, 1)
        return np.argsort(s[:, -1] - s[:, -2], kind="stable")[:n]
    if rule in ("top", "argmax"):
        v = p if rule == "top" else np.where(p.argmax(1)[:, None] == np.arange(9), 1 + rng.random(p.shape), 0)
        order, taken, out, at = np.argsort(-v, 0, kind="stable"), no.copy(), [], np.zeros(9, int)
        while len(out) < n:
            for k in range(9):
                while at[k] < M and (taken[order[at[k], k]] or v[order[at[k], k], k] == 0):
                    at[k] += 1
                if at[k] < M and len(out) < n:
                    x = order[at[k], k]
                    taken[x] = True
                    out.append(x)
        return np.array(out)
    p = p.astype(np.float64)
    if rule[0] == "c":
        p[:, 8] *= float(rule[1:])
        p /= p.sum(1, keepdims=True)
    if rule[0] == "a" and rule != "argmax":
        p = p ** float(rule[1:])
    return P.balanced_pick(p, n, no, np.arange(9), rng)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rules", nargs="+", default=["ours", "c0.1", "c10", "a0.5", "a2", "argmax", "top", "margin", "rand"])
    ap.add_argument("--n", type=int, default=1384)
    ap.add_argument("--steps", type=int, default=840)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda")
    ds = P.Pool(a.data, dev)
    y = ds.labels[ds.tr]
    for s in a.seeds:
        p0 = np.load(os.path.join(a.pick, f"pool_s{s}.npz"))["p0"]
        for rule in a.rules:
            js, t0 = os.path.join(a.out, f"s{s}", f"{rule}_{a.n}.json"), time.time()
            if os.path.exists(js):
                continue
            os.makedirs(os.path.dirname(js), exist_ok=True)
            sel = choose(rule, p0, a.n, np.random.default_rng(500 + s))
            assert len(np.unique(sel)) == a.n
            c = np.bincount(y[sel], minlength=9)
            res, _ = P.fit(ds, os.path.join(a.data, f"enc_s{s}.pt"), sel, (SHARE ** (1 / .35) / np.maximum(c, 1))[y[sel]], 0., s, dev, a.steps, a.steps)
            np.savez_compressed(js[:-5] + ".npz", sel=sel)
            res.update(rule=rule, seed=s, counts=c.tolist())
            json.dump(res, open(js, "w", encoding="utf-8"))
            v = res["last"]["val"]["all"]
            print(f"[s{s} {rule:7s}] Val {v['macro_f1']:.4f} Scratch {v['per_class_f1']['Scratch']:.3f} 받은 라벨 {c.tolist()} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
