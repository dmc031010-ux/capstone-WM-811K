"""y21 05 참고 항목 (판정에 안 씀, 재개 지시문): 칩 500-1199 / 1200+ 별 none→결함 수, Scratch 맞힘/오검출/놓침, AP. K4·A·B, 마지막 epoch, val 만. --k4: K4 만 (학습 전 시험)"""
import os, sys, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import y21_verdict as V
from sklearn.metrics import average_precision_score as AP
c = "C:/Users/annan/wafer_cache/"; arms = ("K4",) if "--k4" in sys.argv else V.ARM; W = {(a, *q): V.load(a, *q) for a in arms for q in V.LS}; vi = W[("K4", 0, 0)]["vi"]; assert all(np.array_equal(r["vi"], vi) for r in W.values())
y = np.load(c + "wm811k_labels.npy")[vi]; d = np.load(c + "wm811k_shapes_dies.npy")[vi, 2]; S = V.I("Scratch"); names = ("none->결함", "Scratch 맞힘", "Scratch 오검출", "Scratch 놓침", "Scratch F1", "Scratch AP")
for n, m in (("500-1199", (d >= 500) & (d < 1200)), ("1200+", d >= 1200)):
    R = {}
    for (a, *q), r in W.items():
        P = r["P"][m]; t = y[m]; cm = np.bincount(t * 9 + P.argmax(1), minlength=81).reshape(9, 9); tp = cm[S, S]; R[(a, *q)] = [cm[8, :8].sum(), tp, cm[:, S].sum() - tp, cm[S].sum() - tp, V.f1(cm)[S], AP(t == S, P[:, S])]
    print(f"\n[칩 {n}] Scratch {(y[m] == S).sum()}장, none {(y[m] == 8).sum()}장")
    for i, k in enumerate(names):
        f = "{:.4f}" if i > 3 else "{:.0f}"
        for a in arms: v = [R[(a, *q)][i] for q in V.LS]; print(f"  {k:14s} {a:2s} 평균 {np.mean(v):.4f} | " + " ".join(f.format(u) for u in v))
        for a, b in (("A", "K4"), ("B", "A"), ("B", "K4")):
            if a in arms: v = np.array([R[(a, *q)][i] - R[(b, *q)][i] for q in V.LS]); print(f"  {'':14s} {a}-{b} 평균 {v.mean():+.4f}, 양수 {(v > 0).sum()}/9, 음수 {(v < 0).sum()}/9")
