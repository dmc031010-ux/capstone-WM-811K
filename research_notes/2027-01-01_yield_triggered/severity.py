"""수율 낮은 웨이퍼에만 라벨이 있을 때 약한 결함을 놓치는가 (모래판: 얼린 SSL 특징 + 선형 분류기). 사용: severity.py 회수"""
import sys, time, warnings, numpy as np, torch
sys.path.insert(0, "F:/umm_export/capstone-WM-811K")
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"; R = "F:/umm_export/capstone-WM-811K/results/label_pick/"
y = np.load(D + "wm811k_labels.npy"); va, te = (np.load(D + f"splits/random_{k}.npy") for k in ("va", "te"))
Y = y[np.setdiff1d(np.nonzero(y >= 0)[0], np.concatenate([va, te]))].astype(int); F = np.load(R + "pool_s0.npz")["f"]; h = np.load(R + "two_numbers.npy"); fr = h[:, 0]
X = ((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float64); share = np.bincount(Y, minlength=9) ** .35; N9 = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
print("불량률 중앙값(%)", {n: round(float(np.median(fr[Y == k]) * 100), 1) for k, n in enumerate(N9)})
def fit(i):
    c = np.bincount(Y[i], minlength=9); w = (share / np.maximum(c, 1))[Y[i]]; return LogisticRegression(C=.1, max_iter=150, tol=1e-3).fit(X[i], Y[i], sample_weight=w / w.mean())
def f1(y, p):
    c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); return 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1), np.diag(c) / np.maximum(c.sum(1), 1)
# 약한 결함: 종류마다 불량률이 낮은 절반
mild = np.zeros(len(Y), bool)
for k in range(8): mild[Y == k] = fr[Y == k] < np.median(fr[Y == k])
res = {}
for r in range(int(sys.argv[1])):
    g = np.random.default_rng(300 + r); o = g.permutation(len(Y)); ev, U = o[:40000], o[40000:]; u = fr[U]
    sets = {"무작위": U[:6919]}
    for q in (.5, .7, .8, .9): c = U[u >= np.quantile(u, q)]; sets[f"불량률 상위 {100-q*100:.0f}%만"] = g.permutation(c)[:6919]
    for n in (1384,):
        sets[f"무작위 {n}"] = U[:n]; c = U[u >= np.quantile(u, .8)]; sets[f"상위 20%만 {n}"] = g.permutation(c)[:n]
    for n, s in sets.items():
        p = fit(s).predict(X[ev]); f, rc = f1(Y[ev], p); m = mild[ev]; d = Y[ev] != 8
        rm = np.mean([(p[(Y[ev] == k) & m] == k).mean() for k in range(8)]); rs = np.mean([(p[(Y[ev] == k) & ~m] == k).mean() for k in range(8)])
        lowfa = (p[(Y[ev] == 8)] != 8).mean(); res.setdefault(n, []).append([f.mean(), rm, rs, lowfa, f[6], f[4], (Y[s] != 8).sum(), (Y[s] == 6).sum()])
print("라벨 | Macro F1 | 약한 결함 재현율 | 심한 결함 재현율 | none 오경보율 | F1 Scratch | F1 Loc | 라벨 중 결함, Scratch")
for n, v in res.items(): v = np.array(v); m = v.mean(0); print(f"{n:16s} {m[0]:.3f}±{v[:,0].std():.3f} | {m[1]:.3f} | {m[2]:.3f} | {m[3]*100:.2f}% | {m[4]:.3f} | {m[5]:.3f} | {m[6]:.0f}, {m[7]:.0f}")
