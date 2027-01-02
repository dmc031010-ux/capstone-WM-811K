"""바꿔치기 시험 (사전등록.md, 시험 1). 사용: python -u why.py --data D --pick results/label_pick --out O [--seeds 0 1 2]"""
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


def swap(y, sel, kind, rng):
    """장수는 그대로 두고 none(kind=none) 또는 결함(kind=defect)만 같은 이름의 무작위 웨이퍼로 바꾼다."""
    out = []
    for k in range(9):
        mine = sel[y[sel] == k]
        change = (k == 8) == (kind == "none")
        out.append(rng.choice(np.nonzero(y == k)[0], len(mine), replace=False) if change else mine)
    out = np.concatenate(out)
    assert (np.bincount(y[out], minlength=9) == np.bincount(y[sel], minlength=9)).all() and len(np.unique(out)) == len(sel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--kinds", nargs="+", default=["same", "none", "defect", "strong"])
    ap.add_argument("--strong", default=os.path.join(HERE, "..", "..", "results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt"))
    ap.add_argument("--steps", type=int, default=1680)
    ap.add_argument("--every", type=int, default=56)
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda")
    ds = P.Pool(a.data, dev)
    y = ds.labels[ds.tr]
    for s in a.seeds:
        z = np.load(os.path.join(a.pick, f"s{s}", "ours1_1384.npz"))
        for kind in a.kinds:
            js, t0 = os.path.join(a.out, f"s{s}", f"{kind}.json"), time.time()
            if os.path.exists(js):
                continue
            os.makedirs(os.path.dirname(js), exist_ok=True)
            if kind == "strong":  # 참고용: 라벨 5%로 배운 더 정확한 모델이 같은 규칙으로 고른 1,384장
                p = P.predict_probs(P.load_net(a.strong.format(s=s), dev), ds, ds.tr, dev)
                sel, pi = P.balanced_pick(p, 1384, np.zeros(len(y), bool), np.arange(9), np.random.default_rng(500 + s))
                n = np.bincount(y[sel], weights=1 / pi[sel], minlength=9)
            elif kind[0] == "c":  # 정의의 넓이: 교과서가 none에 준 확률에 c를 곱한 뒤 고른다 (c < 1이면 넓은 정의)
                p = np.load(os.path.join(a.pick, f"pool_s{s}.npz"))["p0"].astype(np.float64)
                p[:, 8] *= float(kind[1:])
                sel, pi = P.balanced_pick(p / p.sum(1, keepdims=True), 1384, np.zeros(len(y), bool), np.arange(9), np.random.default_rng(500 + s))
                n = np.bincount(y[sel], weights=1 / pi[sel], minlength=9)
            else:
                sel = z["sel"] if kind == "same" else swap(y, z["sel"], kind, np.random.default_rng(400 + s))
                n = np.bincount(y[z["sel"]], weights=1 / z["pi"][z["sel"]], minlength=9)
            c = np.bincount(y[sel], minlength=9)
            res, m = P.fit(ds, os.path.join(a.data, f"enc_s{s}.pt"), sel, (n / np.maximum(c, 1))[y[sel]], 0., s, dev, a.steps, a.every)
            np.savez_compressed(js[:-5] + ".npz", sel=sel)
            torch.save(m.state_dict(), js[:-5] + ".pt")
            res.update(name=kind, seed=s, counts=c.tolist())
            json.dump(res, open(js, "w", encoding="utf-8"))
            g = lambda k, d: res[k][d]["all"]["macro_f1"]
            print(f"[s{s} {kind}] val={g('best','val'):.4f}@{res['best_step']} test={g('best','test'):.4f} last={g('last','val'):.4f}/{g('last','test'):.4f} counts={c.tolist()} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
