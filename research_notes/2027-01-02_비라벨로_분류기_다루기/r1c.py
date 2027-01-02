"""1c. 묶어서 고르기의 이득이 규제 C 탓인가."""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from peakmem import peak
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); t0 = time.time(); res = []; CS = (1., 10., 100.)
for s in range(3):
    d = np.load(D + f"v1_r1_s{s}.npz"); U, E, u, e = d["U"], d["E"], Y[d["Ui"]], Y[d["Ei"]]; mu, sd = U.mean(0), U.std(0) + 1e-6
    half = np.random.default_rng(55).random(len(e)) >= .5; U = ((U - mu) / sd).astype("f4"); E = ((E - mu) / sd).astype("f4")[half]; e = e[half]
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
    def f1(X, t, C, sw=None):
        q = LogisticRegression(C=C, max_iter=200).fit(X, t, sample_weight=sw).predict(E); c = np.zeros((9, 9)); np.add.at(c, (e, q), w); return 100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean()
    for K in (30, 100, 300):
        for r in range(3):
            g = np.random.default_rng(1000 * s + r + 7); i = g.choice(len(U), K, replace=False); km = KMeans(K, n_init=1, random_state=r + 7, max_iter=30).fit(U); D_ = km.transform(U); a, m = km.labels_, D_.argmin(0); n = np.bincount(a, minlength=K)
            res.append([s, K] + [f1(U[i], u[i], C) for C in CS] + [f1(U[m], u[m], C) for C in CS] + [f1(U[m], u[m], C, n / n.mean()) for C in CS] + [f1(U, u[m][a], 1.)])
    print(s, "%.0fs" % (time.time() - t0), flush=True)
res = np.array(res); np.save("results/head_unl/r1c.npy", res)
print("K | 무작위 C=1/10/100 | 중심 | 중심(뭉치 크기로 무게) | 중심+퍼뜨리기(C=1)")
for K in (30, 100, 300):
    a = res[res[:, 1] == K][:, 2:].mean(0); print(K, a.round(1), "| 고르기의 몫 %.1f" % (a[3:].max() - a[:3].max()))
print("peak", peak(), "%.0fs" % (time.time() - t0))
