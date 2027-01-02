"""7회차 경계만 고치기. 사용: r7.py SEED"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; from scipy.optimize import minimize; warnings.filterwarnings("ignore")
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

def score(q):
    o = []
    for h in (dev, ~dev): c = np.zeros((9, 9)); np.add.at(c, (e[h], q[h]), w[h]); o.append(100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean())
    return o
T = np.full(N, 8); T[I] = pu[I].argmax(1); M = LogisticRegression(C=1., max_iter=100).fit(U, T); zE = M.decision_function(E)
def fixhead(ix, t, C):
    B, z0, Yh = np.c_[U[ix], np.ones(len(ix))].astype(float), M.decision_function(U[ix]), np.eye(9)[t]
    def f(v):
        V = v.reshape(-1, 9); z = z0 + B @ V; z = z - z.max(1, keepdims=True); P = np.exp(z); l = P.sum(1, keepdims=True); return C * (np.log(l)[:, 0] - (z * Yh).sum(1)).sum() + .5 * (V ** 2).sum(), (C * B.T @ (P / l - Yh) + V).ravel()
    V = minimize(f, np.zeros(37 * 9), jac=True, method="L-BFGS-B", options=dict(maxiter=200)).x.reshape(-1, 9)
    return score((zE + np.c_[E, np.ones(len(E))] @ V).argmax(1))
p8 = pu[I][:, :8] + 1e-9; p8 /= p8.sum(1, keepdims=True); ent = -(p8 * np.log(p8)).sum(1) * (T[I] != 8) + .02; res = []
for K in (30, 100, 300):
    for r in range(2):
        row = []
        for sw in (None, ent):
            q = KMeans(K, n_init=1, random_state=100 * s + r, max_iter=30).fit(U[I], sample_weight=sw); bi = I[np.unique(q.transform(U[I]).argmin(0))]; t = T.copy(); t[bi] = u[bi]; nb = np.isin(np.arange(N), bi)
            row += [max(lin(U, t, 1., np.where(nb, v, 1.)) for v in (10., 100., 1000.))[1], max(fixhead(bi, u[bi], C) for C in (.001, .01, .1, 1.))[1]]
        res.append([s, K, r] + row); print(s, K, r, np.round(row, 1), "%.0fs" % (time.time() - t0), flush=True)
np.save(f"results/head_unl/r7_s{s}.npy", np.array(res)); print("peak", peak())
