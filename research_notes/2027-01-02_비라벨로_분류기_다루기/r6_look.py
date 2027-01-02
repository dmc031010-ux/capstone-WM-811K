"""6회차 틀린 곳만 고치기. 사용: r6.py SEED"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from peakmem import peak
Q = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/"; W = Q + "a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; S = Q + "30a07d24ee773f7a5ddf61a471c43811/cc/data/splits/"
s, t0 = int(sys.argv[1]), time.time(); Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
tr = np.setdiff1d(np.flatnonzero(Y >= 0), np.r_[np.load(S + "random_va.npy"), np.load(S + "random_te.npy")])
d = np.load(W + f"y5_s{s}.npz"); u, e = Y[d["Ui"]], Y[d["Ei"]]; mu, sd = d["U"].mean(0), d["U"].std(0) + 1e-6; U, E = (((d[k] - mu) / sd).astype("f4") for k in "UE"); N = len(U)
j = np.searchsorted(tr, d["Ui"]); assert (tr[j] == d["Ui"]).all(); pu = np.load(f"results/label_pick/pool_s{s}.npz")["p0"][j]
w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.); dev = np.random.default_rng(66).random(len(e)) < .5
b = np.load(W + "y5_blob.npy"); rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N; I, O = np.flatnonzero(rb >= .8), np.flatnonzero(rb < .8)
def lin(X, t, C=1., sw=None):
    q = LogisticRegression(C=C, max_iter=100).fit(X, t, sample_weight=sw).predict(E); o = []
    for h in (dev, ~dev): c = np.zeros((9, 9)); np.add.at(c, (e[h], q[h]), w[h]); o.append(100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean())
    return o

def per(X, t, C=1., sw=None):
    q = LogisticRegression(C=C, max_iter=100).fit(X, t, sample_weight=sw).predict(E)[~dev]; c = np.zeros((9, 9)); np.add.at(c, (e[~dev], q), w[~dev]); return 200 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)
T = np.full(N, 8); T[I] = pu[I].argmax(1); R = []
for r in range(2):
    K = 100; q = KMeans(K, n_init=1, random_state=100 * s + r, max_iter=30).fit(U[I]); m = q.transform(U[I]).argmin(0); g = np.random.default_rng(r).choice(O, 300, replace=False); bi = I[m]; t = T.copy(); t[bi] = u[bi]; sw = np.ones(N); sw[bi] = 100
    nn = T.copy(); nn[(u == 8)] = 8; kk = T.copy(); kk[I] = np.where(u[I] != 8, u[I], T[I])   # 진단: none 여부만 정답 / 결함 이름만 정답
    R.append([per(U, T), per(U[np.r_[bi, g]], np.r_[u[bi], np.full(300, 8)], 10.), per(U, t, 1., sw), per(U, nn), per(U, kk), per(U, u)])
np.save(f"results/head_unl/r6_look_s{s}.npy", np.mean(R, 0))
