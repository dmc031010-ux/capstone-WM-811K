"""글로 적힌 정의가 가짜 라벨을 검산하는가 (사전등록.md 관문 0, 학습 없음). 사용: gate0.py --data D --pick results/label_pick [--cpu]"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "문장으로 결함 가르치기", "code"))
import pick as P

NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
FIVE = [1, 2, 4, 5, 6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pick", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt"))
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda")
    ds = P.Pool(a.data, dev)
    Y, E, C = ds.labels[ds.tr], [], []
    cell = P.table_cells(np.load(os.path.join(a.pick, "two_numbers.npy"))).argmax(1)
    for s in range(3):
        f = os.path.join(a.pick, f"m5_s{s}.npy")
        if not os.path.exists(f):
            np.save(f, P.predict_probs(P.load_net(a.model.format(s=s), dev), ds, ds.tr, dev))
        M, T = np.load(f), np.load(os.path.join(a.pick, f"pool_s{s}.npz"))["p0"]
        lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
        un = np.ones(len(Y), bool)
        un[lab] = False
        share = np.zeros((cell.max() + 1, 9)) + 1e-3
        np.add.at(share, (cell[lab], Y[lab]), 1)
        share /= np.bincount(Y[lab], minlength=9)[None] + 1e-3        # 칸마다 이름별 비율(이름을 고르게 맞춘 뒤)
        two = share[cell]
        m1, t1, e, c = M.argmax(1), T.argmax(1), np.zeros((3, 9)), np.zeros((3, 9))
        for k in range(9):
            cand = np.nonzero(un & (m1 == k))[0]
            agree = cand[t1[cand] == k]
            n = len(agree)
            conf = cand[np.argsort(-M[cand, k], kind="stable")[:n]]
            simple = cand[np.argsort(-(two[cand, k] / two[cand].sum(1)), kind="stable")[:n]]
            e[:, k] = [(Y[i] != k).mean() if n else np.nan for i in (agree, conf, simple)]
            c[:, k] = n, len(cand), (Y[lab] == k).sum()
        E.append(e)
        C.append(c)
        print(f"[s{s}] 장수 n_k {c[0].astype(int).tolist()} / M의 1순위 {c[1].astype(int).tolist()} / 라벨 {c[2].astype(int).tolist()} / 비라벨 속 실제 {np.bincount(Y[un], minlength=9).tolist()}")
        for name, v in zip(("검산", "확신도", "두 숫자"), e):
            print(f"    {name:5s} 틀린 비율(%) {(v*100).round(1).tolist()} | 5종 평균 {v[FIVE].mean()*100:.2f}")
        print(f"    M 전체 1순위 틀린 비율(%) {[round(float((Y[un & (m1 == k)] != k).mean()*100), 1) for k in range(9)]}", flush=True)
    E, C = np.array(E), np.array(C).mean(0)
    f = E[:, :, FIVE].mean(2)
    g1, g2, g3 = f[:, 0].mean() <= f[:, 1].mean() / 2 and (f[:, 0] < f[:, 1]).all(), (f[:, 0] < f[:, 2]).all(), (C[0, FIVE] >= 5 * C[2, FIVE]).all()
    print(f"\n5종 평균 틀린 비율: 검산 {f[:,0].mean()*100:.2f} 확신도 {f[:,1].mean()*100:.2f} 두 숫자 {f[:,2].mean()*100:.2f} | 라벨 대비 장수 배수 {(C[0]/C[2]).round(1).tolist()}")
    print("관문 0:", "1", "통과" if g1 else "실패", "| 2", "통과" if g2 else "실패", "| 3", "통과" if g3 else "실패", "=>", "합격" if g1 and g2 and g3 else "탈락")


if __name__ == "__main__":
    main()
