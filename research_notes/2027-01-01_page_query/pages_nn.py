"""문장에서 시작하는 쪽 (사전 등록: 사전등록_문장에서_시작하는_쪽.md)

사용: python -u pages_nn.py collect --pick P --data D             (라벨 모으기만 흉내, CPU, 수십 초)
      python -u pages_nn.py run --pick P --data D --out O [--seeds 0 1 2] [--rules law top half prop] [--time 831]
끝난 학습은 건너뛴다. P는 pick.py prep이 만든 폴더(pool_s*.npz).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "문장으로 결함 가르치기", "code"))
NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
TS, TE, TP, PAGE = .3, 3., 2., 25
RULES = ("single", "law", "top", "half", "prop")
SHARE = np.array([.65 / 8] * 8 + [.35])  # 학습 배치의 종류별 몫: 모든 조건에서 같다 (사전등록 05:19 수정)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def calib(s, z):
    """맞음 확률 = sig(a s + b). a ~ N(1, 0.5), b ~ N(0, 2)로 묶은 로지스틱 회귀."""
    t = np.array([1., 0.])
    X, prior = np.stack([s, np.ones(len(s))], 1), np.array([4., .25])
    for _ in range(50):
        p = sig(X @ t)
        d = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + np.diag(prior), X.T @ (z - p) - prior * (t - [1, 0]))
        t += np.clip(d, -1, 1)
        if np.abs(d).max() < 1e-6:
            break
    return t


def collect(rule, p0, y, T, rng):
    """사람 시간 T초 동안 쪽을 만들고 답을 받는다. 반환: 라벨 붙은 웨이퍼, 쪽 기록(이름, 순도), 쓴 시간."""
    q = np.clip(p0.astype(np.float64), 1e-6, 1 - 1e-6)
    s, taken, ab = np.log(q / (1 - q)), np.zeros(len(y), bool), [np.array([1., 0.])] * 9
    shown, pages, spent, dead = [[] for _ in range(9)], [], 0., set()
    noise = np.log(q) + rng.gumbel(size=q.shape)
    while len(dead) < 9:
        for k in range(9):
            if k in dead:
                continue
            pi = sig(ab[k][0] * s[:, k] + ab[k][1])
            v = dict(law=pi * (1 - pi) / (TS + TE * (1 - pi)), top=s[:, k], half=-np.abs(pi - .5), prop=noise[:, k])[rule]
            S = np.argpartition(np.where(taken, -np.inf, v), -PAGE)[-PAGE:]
            if taken[S].any() or pi[S].mean() < .3:
                dead.add(k)
                continue
            ok = y[S] == k
            cost = TP + TS * PAGE + TE * (~ok).sum()
            if spent + cost > T:
                dead = set(range(9))
                break
            spent += cost
            taken[S] = True
            shown[k] += S.tolist()
            pages.append((k, ok.mean()))
            ab[k] = calib(s[shown[k], k], (y[shown[k]] == k).astype(float))
    return np.nonzero(taken)[0], pages, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "run"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--time", type=float, nargs="+", default=[831.])
    ap.add_argument("--steps", type=int, default=1680)
    ap.add_argument("--every", type=int, default=56)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    lab = np.load(os.path.join(a.data, "wm811k_labels.npy"))
    va, te = (np.load(os.path.join(a.data, "splits", f"random_{k}.npy")) for k in ("va", "te"))
    y = lab[np.setdiff1d(np.nonzero(lab >= 0)[0], np.concatenate([va, te]))]
    if a.mode == "run":
        import torch
        import pick as P
        dev = torch.device("cpu" if a.cpu else "cuda")
        ds = P.Pool(a.data, dev)
        assert (ds.labels[ds.tr] == y).all()
    for T in a.time:
        for s in a.seeds:
            p0 = np.load(os.path.join(a.pick, f"pool_s{s}.npz"))["p0"]
            for rule in a.rules:
                t0, name = time.time(), f"{rule}_{T:.0f}"
                js = os.path.join(a.out, f"s{s}", name + ".json") if a.mode == "run" else None
                if js and os.path.exists(js):
                    continue
                if rule == "single":  # 한 장씩: 같은 문장 모델로 이름 고르게 고른 T/3장 (1단계의 ours1_277)
                    sel, pages, spent = np.load(os.path.join(a.pick, f"s{s}", f"ours1_{round(T / 3)}.npz"))["sel"], [], T
                else:
                    sel, pages, spent = collect(rule, p0, y, T, np.random.default_rng(300 + s))
                c = np.bincount(y[sel], minlength=9)
                pur = [np.mean([u for j, u in pages if j == k]) if any(j == k for j, _ in pages) else np.nan for k in range(9)]
                print(f"[s{s} {name}] {len(sel)}장 {len(pages)}쪽 {spent:.0f}초 순도 {np.mean([u for _, u in pages] or [np.nan]):.2f} 이름별 순도 {np.round(pur, 2).tolist()} 받은 라벨 {c.tolist()}", flush=True)
                if a.mode == "collect":
                    continue
                os.makedirs(os.path.dirname(js), exist_ok=True)
                res, m = P.fit(ds, os.path.join(a.data, f"enc_s{s}.pt"), sel, (SHARE ** (1 / .35) / np.maximum(c, 1))[y[sel]], 0., s, dev, a.steps, a.every)
                np.savez_compressed(js[:-5] + ".npz", sel=sel)
                torch.save(m.state_dict(), js[:-5] + ".pt")
                res.update(name=name, seed=s, counts=c.tolist(), spent=spent, purity=pur)
                json.dump(res, open(js, "w", encoding="utf-8"))
                g = lambda k, d: res[k][d]["all"]["macro_f1"]
                print(f"    val={g('best','val'):.4f}@{res['best_step']} test={g('best','test'):.4f} last={g('last','val'):.4f}/{g('last','test'):.4f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
