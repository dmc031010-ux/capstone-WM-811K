"""교과서와 어긋나는 라벨을 더 연습하기 (사전등록_어긋난_라벨.md). 사용: python -u gap.py --data D --pick results/label_pick --out O [--seeds 0]"""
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


def self_prob(f, y, seed):
    """얼린 특징 + 선형 분류기의 5겹 교차 예측에서 사람 라벨에 준 확률."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    x, out = (f - f.mean(0)) / (f.std(0) + 1e-6), np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y):
        c = np.bincount(y[a], minlength=9)
        w = (c ** .35 / np.maximum(c, 1))[y[a]]
        m = LogisticRegression(C=.1, max_iter=300).fit(x[a], y[a], sample_weight=w / w.mean())
        out[b] = m.predict_proba(x[b])[np.arange(len(b)), np.searchsorted(m.classes_, y[b])]
    return out


def weights(y, py):
    """종류 안에서 절반은 고르게, 절반은 1 - py에 비례. 종류별 합은 그 종류의 장수(기존 비율 유지)."""
    w = np.zeros(len(y))
    for k in np.unique(y):
        i = y == k
        g = 1 - py[i] + 1e-9
        w[i] = .5 + .5 * g / g.mean()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--kinds", nargs="+", default=["base", "gap", "self"])
    ap.add_argument("--steps", type=int, default=1680)
    ap.add_argument("--every", type=int, default=56)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda")
    ds = P.Pool(a.data, dev)
    for s in a.seeds:
        sel = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
        z, y = np.load(os.path.join(a.pick, f"pool_s{s}.npz")), ds.labels[ds.tr[sel]]
        for kind in a.kinds:
            js, t0 = os.path.join(a.out, f"s{s}", f"{kind}.json"), time.time()
            if os.path.exists(js):
                continue
            os.makedirs(os.path.dirname(js), exist_ok=True)
            w = np.ones(len(y))
            if kind != "base":
                py = z["p0"][sel, y] if kind == "gap" else self_prob(z["f"][sel], y, s)
                w = weights(y, py)
                top = np.sort(w[y == 8])[::-1]
                print(f"[s{s} {kind}] none 무게 상위 5%의 몫 {top[:len(top)//20].sum()/top.sum():.2f}, 종류별 평균 어긋남 {[round(float(1-py[y==k].mean()),2) for k in range(9)]}", flush=True)
            res, m = P.fit(ds, os.path.join(a.data, f"enc_s{s}.pt"), sel, w, 1., s, dev, a.steps, a.every)
            torch.save(m.state_dict(), js[:-5] + ".pt")
            res.update(name=kind, seed=s)
            json.dump(res, open(js, "w", encoding="utf-8"))
            g = lambda k, d: res[k][d]["all"]["macro_f1"]
            print(f"[s{s} {kind}] val={g('best','val'):.4f}@{res['best_step']} test={g('best','test'):.4f} last={g('last','val'):.4f}/{g('last','test'):.4f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
