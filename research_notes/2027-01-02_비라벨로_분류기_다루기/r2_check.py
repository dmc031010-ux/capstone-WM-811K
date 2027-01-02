"""2회차 거짓말 빼기 (PPI / doubly robust self-training 형태의 선형 분류기)."""
import os, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from scipy.optimize import minimize
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
L = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); I9 = np.eye(9); t0 = time.time()
def lsm(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def fit(Z, a, Q, lam=1e-3, w0=None, it=80):
    """sum_i [a_i logZ(x_i) - Q_i . z_i] + lam/2 |W|^2. Q는 음수여도 되고 a의 합이 1이면 볼록."""
    B = np.c_[Z, np.ones(len(Z))]; G = B.T @ Q
    def f(w):
        W = w.reshape(-1, 9); z = B @ W; m = z.max(1, keepdims=True); p = np.exp(z - m); s_ = p.sum(1, keepdims=True); R = W.copy(); R[-1] = 0
        return a @ (np.log(s_) + m)[:, 0] - (G * W).sum() + lam / 2 * (R ** 2).sum(), (B.T @ (p / s_ * a[:, None]) - G + lam * R).ravel()
    return minimize(f, np.zeros(B.shape[1] * 9) if w0 is None else w0.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=it, maxfun=4*it)).x.reshape(-1, 9)
out = lambda W, Z: lsm(np.c_[Z, np.ones(len(Z))] @ W)

s = 0; d = np.load(D + f"v1_r1_s{s}.npz"); t, e, u = L[d["Li"]], L[d["Ei"]], L[d["Ui"]]
mu, sd = d["L"].mean(0), d["L"].std(0) + 1e-6; A, V, E = (((d[q] - mu) / sd).astype(np.float64) for q in "LUE")
half = np.random.default_rng(55).random(len(e)) < .5; E, e = E[half], e[half]; n, N = len(t), len(V)
w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
def rep(W):
    o = out(W, E); q = o.argmax(1); c = np.zeros((9, 9)); np.add.at(c, (e, q), w); return "F1 %.1f 로그손실 %.4f" % (100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean(), -(w * o[np.arange(len(e)), e]).sum() / w.sum())
a = np.full(n, 1 / n); fo = np.random.default_rng(0).integers(5, size=n)
for mul in (1, 10, 100):
    lr = .1 * mul / n; W0 = fit(A, a, I9[t] / n, lr, it=300); print("규제", mul, "라벨만", rep(W0)); qZ, qA = 0, np.zeros((n, 9))
    for f in range(5):
        tr = fo != f; T = fit(A[tr], np.full(tr.sum(), 1 / tr.sum()), I9[t[tr]] / tr.sum(), lr, W0); qZ = qZ + np.exp(out(T, V)) / 5; qA[~tr] = np.exp(out(T, A[~tr]))
    for l in (.3, 1.):
        for it in (80, 600):
            print("   lam", l, "반복", it, rep(fit(np.r_[A, V], np.r_[(1 - l) * a, np.full(N, l / N)], np.r_[(I9[t] - l * qA) / n, l * qZ / N], lr, W0, it)), "%.0fs" % (time.time() - t0), flush=True)
