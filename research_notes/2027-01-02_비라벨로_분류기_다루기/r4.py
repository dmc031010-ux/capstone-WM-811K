"""4회차 상상한 이름으로 고르기. 사용: r4.py SEED"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans, AgglomerativeClustering
from peakmem import peak
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); t0 = time.time(); s = int(sys.argv[1]); res = []
d = np.load(D + f"v1_r1_s{s}.npz"); U, E, u, e = d["U"], d["E"], Y[d["Ui"]], Y[d["Ei"]]; mu, sd = U.mean(0), U.std(0) + 1e-6; U, E = (((z - mu) / sd).astype("f4") for z in (U, E))
h = np.random.default_rng(55).random(len(e)) >= .5; E, e = E[h], e[h]; w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
def mf(t, q, w=None): c = np.zeros((9, 9)); np.add.at(c, (t, q), 1. if w is None else w); return 100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean()
def head(ix, t): return LogisticRegression(C=10., max_iter=40).fit(U[ix], t) if len(np.unique(t)) > 1 else None
g = np.random.default_rng(s + 500); H = []
for j in range(8):
    f = g.choice(36, 18, replace=False); km = KMeans(60, n_init=1, random_state=j, max_iter=20).fit(U[:, f]); H.append(AgglomerativeClustering(9).fit_predict(km.cluster_centers_)[km.labels_])
ev = g.choice(len(U), 3000, replace=False)
def dream(ix):
    o = 0
    for z in H:
        m = head(ix, z[ix]); o += mf(z[ev], m.predict(U[ev]) if m else np.full(len(ev), z[ix[0]])) / 8
    return o
real = lambda ix: mf(e, head(ix, u[ix]).predict(E), w)
for K in (30, 100):
    for r in range(3):
        m = KMeans(K, n_init=1, random_state=10 * s + r, max_iter=30).fit(U).transform(U).argmin(0); cur, b = m.copy(), dream(m); b0 = b
        for _ in range(250):
            z = cur.copy(); z[g.integers(K)] = g.integers(len(U)); v = dream(z)
            if v > b: b, cur = v, z
        res.append([s, K, r, real(m), real(cur)]); print(s, K, r, "중심 %.1f 상상 %.1f | 상상 점수 %.1f -> %.1f" % (*res[-1][3:], b0, b), "%.0fs" % (time.time() - t0), flush=True)
np.save(f"results/head_unl/r4_s{s}.npy", np.array(res)); print("peak", peak())
