"""고르기의 여지: 답을 아는 바꿔치기 탐색 (얼린 R1 특징, C=10)."""
import os, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from peakmem import peak
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); t0 = time.time(); res = []
for s in range(3):
    d = np.load(D + f"v1_r1_s{s}.npz"); U, E, u, e = d["U"], d["E"], Y[d["Ui"]], Y[d["Ei"]]; mu, sd = U.mean(0), U.std(0) + 1e-6; U, E = (((z - mu) / sd).astype("f4") for z in (U, E))
    dev = np.random.default_rng(55).random(len(e)) < .5; w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
    def f1(ix, v):
        q = LogisticRegression(C=10., max_iter=60).fit(U[ix], u[ix], sample_weight=v).predict(E); o = []
        for h in (dev, ~dev): c = np.zeros((9, 9)); np.add.at(c, (e[h], q[h]), w[h]); o.append(100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean())
        return np.array(o)
    for K in (30, 100):
        g = np.random.default_rng(s); m = KMeans(K, n_init=1, random_state=s, max_iter=30).fit(U).transform(U).argmin(0); v = np.ones(K); a = f1(m, v); b, cur = a.copy(), v
        for _ in range(400):
            z = cur.copy(); z[g.integers(K)] = g.choice([1e-6, 1/3, 1., 3.]); q = f1(m, z)
            if q[0] > b[0]: b, cur = q, z
        res.append([s, K, a[1], b[1]]); print(s, K, "무게 같음 %.1f -> 탐색 %.1f" % (a[1], b[1]), "버린 장수", int((cur < .1).sum()), "그중 none", int((u[m][cur < .1] == 8).sum()), "%.0fs" % (time.time() - t0), flush=True)
res = np.array(res); print({K: (res[res[:, 1] == K][:, 3] - res[res[:, 1] == K][:, 2]).round(1).tolist() for K in (30, 100)}, "peak", peak())
