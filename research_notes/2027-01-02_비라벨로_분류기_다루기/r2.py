"""2회차 거짓말 빼기 (PPI / doubly robust self-training 형태의 선형 분류기)."""
import os, time
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np
from scipy.optimize import minimize
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
L = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); I9 = np.eye(9); t0 = time.time()
def lsm(z): z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def fit(Z, a, Q, lam=1e-3, w0=None):
    """sum_i [a_i logZ(x_i) - Q_i . z_i] + lam/2 |W|^2. Q는 음수여도 되고 a의 합이 1이면 볼록."""
    B = np.c_[Z, np.ones(len(Z))]; G = B.T @ Q
    def f(w):
        W = w.reshape(-1, 9); z = B @ W; m = z.max(1, keepdims=True); p = np.exp(z - m); s_ = p.sum(1, keepdims=True); R = W.copy(); R[-1] = 0
        return a @ (np.log(s_) + m)[:, 0] - (G * W).sum() + lam / 2 * (R ** 2).sum(), (B.T @ (p / s_ * a[:, None]) - G + lam * R).ravel()
    return minimize(f, np.zeros(B.shape[1] * 9) if w0 is None else w0.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=80)).x.reshape(-1, 9)
out = lambda W, Z: lsm(np.c_[Z, np.ones(len(Z))] @ W)
res = []
for s in range(3):
    d = np.load(D + f"v1_r1_s{s}.npz"); y, e, u = L[d["Li"]], L[d["Ei"]], L[d["Ui"]]
    mu, sd = d["L"].mean(0), d["L"].std(0) + 1e-6; X, V, E = (((d[a] - mu) / sd).astype(np.float64) for a in "LUE"); V = V[:12000]
    half = np.random.default_rng(55).random(len(e)) < .5; E, e = E[half], e[half]
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.); pri = np.bincount(y, minlength=9) / len(y)
    def f1(q, t, w):
        c = np.zeros((9, 9)); np.add.at(c, (t, q), w); return 100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean()
    rng = np.random.default_rng(s)
    for k in (3, 10, 30, 0):
        for r in range(6 if k else 1):
            ix = np.arange(len(y)) if k == 0 else np.concatenate([rng.permutation(np.flatnonzero(y == c))[:k] for c in range(9)])
            A, t = X[ix], y[ix]; nc = np.bincount(t, minlength=9); a = pri[t] / nc[t]; lr = .1 / len(t)
            fo = np.zeros(len(t), int); F = 3 if k == 3 else 5
            for c in range(9): j = rng.permutation(np.flatnonzero(t == c)); fo[j] = np.arange(len(j)) % F
            W0 = fit(A, a, I9[t] * a[:, None], lr)
            def ppi(A, t, a, fo, Z, lams):
                """교차 적합한 선생으로 만든 통계. 반환: lam마다의 분류기."""
                qZ, qA = 0, np.zeros((len(t), 9))
                for f in range(F):
                    tr = fo != f; T = fit(A[tr], a[tr] / a[tr].sum(), I9[t[tr]] * a[tr, None] / a[tr].sum(), lr); qZ = qZ + np.exp(out(T, Z)) / F; qA[~tr] = np.exp(out(T, A[~tr]))
                n = len(Z); BZ = np.r_[A, Z]
                return [fit(BZ, np.r_[(1 - l) * a, np.full(n, l / n)], np.r_[(I9[t] - l * qA) * a[:, None], l * qZ / n], lr, W0) for l in lams], fit(Z, np.full(n, 1 / n), qZ / n, lr, W0)
            LM = (.3, .6, 1.); row = [f1(out(W0, E).argmax(1), e, w)]
            for Z in (V, X):
                H_, self_ = ppi(A, t, a, fo, Z, LM); row += [f1(out(h, E).argmax(1), e, w) for h in H_] + [f1(out(self_, E).argmax(1), e, w)]
            res.append([s, k] + row)
        print(s, k, "%.0fs" % (time.time() - t0), flush=True)
res = np.array(res); np.save("results/head_unl/r2.npy", res)
print("k | 라벨만 | 비라벨 lam .3 .6 1 | 안 빼고 선생만 | 0장 대조 lam .3 .6 1 | 선생만")
for k in (3, 10, 30, 0):
    q = res[res[:, 1] == k]; print(k, " ".join("%.1f" % v for v in q[:, 2:].mean(0)), "| lam별 라벨만과 차이(시드)", [[round((q[q[:, 0] == s, 3 + i] - q[q[:, 0] == s, 2]).mean(), 1) for s in range(3)] for i in range(3)])
from peakmem import peak; print("peak", peak(), "%.0fs" % (time.time() - t0))
