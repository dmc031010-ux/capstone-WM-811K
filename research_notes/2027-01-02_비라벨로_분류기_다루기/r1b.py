"""1b. 비라벨(em)의 몫이 분류기 규제 C 탓인가. 확인 절반, 새 뽑기."""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from peakmem import peak
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
L = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); t0 = time.time(); res = []; CS, KS = (1., 10., 100.), (1, 3, 10)
fit = lambda X, t, C, sw=None: LogisticRegression(C=C, max_iter=200).fit(X, t, sample_weight=sw)
for s in range(3):
    d = np.load(D + f"v1_r1_s{s}.npz"); y, e, u = L[d["Li"]], L[d["Ei"]], L[d["Ui"]]
    mu, sd = d["L"].mean(0), d["L"].std(0) + 1e-6; X, V, E = ((d[a] - mu) / sd for a in "LUE")
    half = np.random.default_rng(55).random(len(e)) >= .5; E, e = E[half], e[half]
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.); pri = np.log(np.bincount(y, minlength=9) / len(y))
    def f1(m):
        q = (m.predict_log_proba(E) + pri).argmax(1); c = np.zeros((9, 9)); np.add.at(c, (e, q), w); return 100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean()
    rng = np.random.default_rng(s + 100)
    for k in KS:
        for r in range(10):
            ix = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:k] for c in range(9)]); t, row = y[ix], []
            for C in CS:
                m = fit(X[ix], t, C); row.append(f1(m))
                for _ in range(3):
                    q = m.predict_log_proba(V) + pri; q = np.exp(q - q.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); h, cf = q.argmax(1), q.max(1); ps = []
                    for c in range(9): j = np.flatnonzero(h == c); ps.append(j[np.argsort(-cf[j])][:max(1, min(len(j) // 2, 300))])
                    j = np.concatenate(ps); tt = np.r_[t, h[j]]; sw = np.r_[np.full(len(t), max(1, len(j) / len(t))), np.ones(len(j))]; tot = np.bincount(tt, sw, 9); m = fit(np.r_[X[ix], V[j]], tt, C, sw / tot[tt] * tot.mean())
                row.append(f1(m))
            res.append([s, k] + row)
res = np.array(res); np.save("results/head_unl/r1b.npy", res)
for k in KS:
    q = res[res[:, 1] == k]; a = q[:, 2:].mean(0); print(f"{k}장", " ".join(f"C={C:g}: 라벨만 {a[2*i]:.1f} em {a[2*i+1]:.1f}" for i, C in enumerate(CS)),
        "| C=10 차이(시드)", [round((q[q[:, 0] == s, 5] - q[q[:, 0] == s, 4]).mean(), 1) for s in range(3)], "| 각자 최고 차이 %.1f" % (a[1::2].max() - a[0::2].max()))
print("peak", peak(), "%.0fs" % (time.time() - t0))
