"""탐색 4(판정 아님): 앞 lot(1~40000, 낮은 수율 쪽에 라벨이 몰림)의 라벨로 배워 뒤 lot(40001~, 거의 모두 라벨)을 읽으면 얼마나 잃나. 얼린 SSL 특징 + 선형 분류기, CPU.
사용: python -u history.py 회수 시작난수"""
import sys, time, warnings, numpy as np
sys.path.insert(0, "F:/umm_export/capstone-WM-811K/research_notes/문장으로 결함 가르치기/code")
from sklearn.linear_model import LogisticRegression
import torch, pick as P
warnings.filterwarnings("ignore"); t0 = time.time(); R = "F:/umm_export/capstone-WM-811K/results/label_pick/"; D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data"
ds = P.Pool(D, torch.device("cpu")); tr = np.asarray(ds.tr); Y = ds.labels[tr].astype(int); F = np.load(R + "pool_s0.npz")["f"]; X = ((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float64); fr = np.load(R + "two_numbers.npy")[:, 0]
lot = np.load("C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/f42998fa33b0a255106a199141395654/lot.npy")[tr]; die = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[tr]; early = lot <= 40000; N9 = ["Ce", "Do", "EL", "ER", "Lo", "Ra", "Sc", "NF", "no"]
share = np.bincount(Y, minlength=9) ** .35; lf = np.log(fr + .01); B = np.polyfit(lf, X, 1)[0]; Xr = X - np.outer(lf, B)
print("앞 / 뒤 장수", early.sum(), (~early).sum(), "| 앞 종류", np.bincount(Y[early], minlength=9), "| 뒤 종류", np.bincount(Y[~early], minlength=9))


def fit(x, y, w=None):
    c = np.bincount(y, minlength=9); v = (share / np.maximum(c, 1))[y] * (1 if w is None else w); return LogisticRegression(C=.1, max_iter=150, tol=1e-3).fit(x, y, sample_weight=v / v.mean())


def proba(m, x): q = np.zeros((len(x), 9)); q[:, m.classes_] = m.predict_proba(x); return q


def em(p, w, it=200):
    lik = p / w; pi = w / w.sum()
    for _ in range(it): q = lik * pi; q /= q.sum(1, keepdims=True); pi = q.mean(0)
    return lik * pi ** .35


def f1(y, p): c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); return 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1), (p[y == 8] != 8).mean(), np.mean([(p[y == k] == k).mean() for k in range(8)])


def draw(g, pool, n, counts=None):
    """counts가 있으면 그 종류별 장수에 맞춰 뽑는다."""
    if counts is None: return g.permutation(pool)[:n]
    o = []
    for k in range(9): q = pool[Y[pool] == k]; o.append(g.permutation(q)[:min(len(q), int(counts[k]))])
    return np.concatenate(o)


res = {}
for r in range(int(sys.argv[1])):
    g = np.random.default_rng(int(sys.argv[2]) + r); E, L = g.permutation(np.nonzero(early)[0]), g.permutation(np.nonzero(~early)[0]); ev, L = L[:40000], L[40000:]; n = 6919; y = Y[ev]
    ce = np.bincount(Y[E], minlength=9) / len(E) * n; cl = np.bincount(Y[L], minlength=9) / len(L) * n; A = {}
    a = draw(g, L, n); b = draw(g, E, n); c = draw(g, L, n, ce.round()); d = draw(g, E, n, cl.round())
    # 뒤 lot에서, 앞 lot과 같은 (이름, 불량률) 분포가 되게 뽑은 것: 라벨 고르기 차이만 흉내
    e = np.quantile(fr, np.linspace(0, 1, 21)[1:-1]); be, bl = np.digitize(fr[E], e), np.digitize(fr[L], e); w = (np.bincount(be * 9 + Y[E], minlength=180) + .0) / (np.bincount(bl * 9 + Y[L], minlength=180) + 1e-9); pw = w[bl * 9 + Y[L]]; s = g.choice(L, n, replace=False, p=pw / pw.sum())
    for nm, i in (("뒤 무작위 (목표)", a), ("앞 무작위 (과거 라벨)", b), ("뒤, 종류 비율만 앞처럼", c), ("앞, 종류 비율만 뒤처럼", d), ("뒤, 이름x불량률을 앞처럼", s)):
        m = fit(X[i], Y[i]); A[nm] = proba(m, X[ev]).argmax(1)
        if nm.startswith("앞 무"): A["앞 + EM 비율 보정"] = em(proba(m, X[ev]), share / share.sum()).argmax(1)
    A["앞 + 불량률 성분 제거"] = fit(Xr[b], Y[b]).predict(Xr[ev]); z = X.copy(); z[E] -= X[E].mean(0); z[~early] -= X[np.r_[L]].mean(0); A["앞 + 시기별 평균 맞춤"] = fit(z[b], Y[b]).predict(z[ev])
    both = np.r_[b[: n // 2], a[: n // 2]]; A["앞 반 + 뒤 반"] = fit(X[both], Y[both]).predict(X[ev]); q = a[: n // 2]; A["뒤 반만"] = fit(X[q], Y[q]).predict(X[ev])
    for nm, p in A.items(): v, fa, rc = f1(y, p); res.setdefault(nm, []).append(np.r_[v.mean(), fa, rc, v])
    print(f"{r}: {time.time()-t0:.0f}초", flush=True)
print("| 학습 라벨 (시험은 뒤 lot 40,000장) | Macro F1 | none 오경보 | 결함 평균 재현율 | 종류별 F1", N9)
for nm, v in res.items(): v = np.array(v); q = v.mean(0); print(f"| {nm} | {q[0]:.3f} {v[:,0].round(3).tolist()} | {q[1]*100:.2f}% | {q[2]:.3f} | {q[3:].round(2).tolist()}")
