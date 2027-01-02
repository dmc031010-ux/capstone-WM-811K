"""1회차 모의고사. 사용: r1.py  (시드 0,1,2 차례로)"""
import os, time, warnings, json
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import MiniBatchKMeans
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
L = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
fit = lambda X, t, C=1., sw=None: LogisticRegression(C=C, max_iter=200).fit(X, t, sample_weight=sw)
GA, GC, KS = (0., .5, 1.), (.01, .1, 1., 10.), (1, 3, 10, 30)
res, t0 = [], time.time()
for s in range(3):
    d = np.load(D + f"v1_r1_s{s}.npz"); y, e, u = L[d["Li"]], L[d["Ei"]], L[d["Ui"]]
    mu, sd = d["L"].mean(0), d["L"].std(0) + 1e-6
    X, V, E = ((d[a] - mu) / sd for a in "LUE")
    half = np.random.default_rng(55).random(len(e)) < .5; E, e = E[half], e[half]       # 개발 절반
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
    pri = np.log(np.bincount(y, minlength=9) / len(y))
    def f1(q, t=e, w=w):
        c = np.zeros((9, 9)); np.add.at(c, (t, q), w); return 100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean()

    def practice(Z, rng):
        """이름 없는 Z로 사전 방향과 k마다의 (a, C)를 정한다."""
        g = MiniBatchKMeans(50, random_state=s, n_init=3, batch_size=2048).fit_predict(Z); ok = np.flatnonzero(np.bincount(g, minlength=50) >= 60)
        j = np.concatenate([rng.permutation(np.flatnonzero(g == c))[:60] for c in ok])
        W = fit(Z[j], g[j]).coef_; S = W.T @ W; l, Q = np.linalg.eigh(S); l = np.maximum(l, l.max() * 1e-4)
        T = {a: (Q * (l ** (a / 2))) * np.sqrt(len(l) / (l ** a).sum()) for a in GA}
        pick = {}
        for k in KS:
            sc = np.zeros((len(GA), len(GC)))
            for _ in range(15):
                cs = rng.choice(ok, 9, replace=False); P = [rng.permutation(np.flatnonzero(g == c)) for c in cs]
                tr = np.concatenate([p[:k] for p in P]); te = np.concatenate([p[k:k + 30] for p in P])
                a_, b_ = np.repeat(np.arange(9), k), np.concatenate([np.full(len(p[k:k + 30]), i) for i, p in enumerate(P)])
                for i, a in enumerate(GA):
                    for m, C in enumerate(GC):
                        sc[i, m] += (fit(Z[tr] @ T[a], a_, C).predict(Z[te] @ T[a]) == b_).mean() / 15
            i, m = np.unravel_index(sc.argmax(), sc.shape); pick[k] = (GA[i], GC[m])
        return T, pick

    def em(Xl, t, Z, Ev, C=1.):
        m = fit(Xl, t, C)
        for _ in range(3):
            q = m.predict_log_proba(Z) + pri; q = np.exp(q - q.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); h, cf = q.argmax(1), q.max(1)
            j = np.concatenate([(lambda j: j[np.argsort(-cf[j])][:max(1, min(len(j) // 2, 300))])(np.flatnonzero(h == c)) for c in range(9)])
            tt = np.r_[t, h[j]]; sw = np.r_[np.full(len(t), max(1, len(j) / len(t))), np.ones(len(j))]; tot = np.bincount(tt, sw, 9)
            m = fit(np.r_[Xl, Z[j]], tt, C, sw / tot[tt] * tot.mean())
        return (m.predict_log_proba(Ev) + pri).argmax(1)

    Tu, pu = practice(V, np.random.default_rng(s)); Tl, pl = practice(X, np.random.default_rng(s))
    print(s, "고른 (a,C) 비라벨", pu, "| 0장 대조", pl, "%.0fs" % (time.time() - t0), flush=True)
    rng = np.random.default_rng(s)
    for k in KS:
        for r in range(6):
            ix = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:k] for c in range(9)]); t = y[ix]
            p = lambda T, a, C: f1((fit(X[ix] @ T[a], t, C).predict_log_proba(E @ T[a]) + pri).argmax(1))
            G = np.array([[p(Tu, a, C) for C in GC] for a in GA])
            a, C = pu[k]; a2, C2 = pl[k]
            res.append([s, k, G[0, 2], f1(em(X[ix], t, V, E)), p(Tu, a, C), p(Tl, a2, C2), f1(em(X[ix] @ Tu[a], t, V @ Tu[a], E @ Tu[a], C)), f1(em(X[ix] @ Tl[a2], t, X @ Tl[a2], E @ Tl[a2], C2)), *G.ravel()])
res = np.array(res); np.save("results/head_unl/r1.npy", res)
names = ["lab", "em", "모의고사", "모의고사0장", "모의고사+em", "모의고사+em 0장"]
print("k  " + " | ".join(names) + " || 격자 최고(답을 보고 고름)")
for k in KS:
    q = res[res[:, 1] == k]; print(k, " ".join("%.1f" % v for v in q[:, 2:8].mean(0)), "||", "%.1f" % q[:, 8:].mean(0).max(), (GA[q[:, 8:].mean(0).argmax() // 4], GC[q[:, 8:].mean(0).argmax() % 4]))
q = res[res[:, 1] < 30]
for a, b in ((4, 3), (4, 5), (6, 3), (6, 7)):
    print(names[a - 2], "-", names[b - 2], ["%+.1f" % (q[q[:, 0] == s, a] - q[q[:, 0] == s, b]).mean() for s in range(3)])
from peakmem import peak; print("peak", peak(), "%.0fs" % (time.time() - t0))
