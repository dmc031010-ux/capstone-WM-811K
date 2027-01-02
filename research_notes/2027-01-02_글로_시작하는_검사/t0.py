"""탐색(판정 아님): 글 설명 모델(라벨 0장)을 이름 없이 시작하는 검사의 기준선과 같은 웨이퍼, 같은 채점으로 비교. 사용: python t0.py"""
import os, sys, time, warnings; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans; from sklearn.linear_model import LogisticRegression
Q = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/"; W = Q + "a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; D = Q + "30a07d24ee773f7a5ddf61a471c43811/cc/data"; R = "F:/umm_export/capstone-WM-811K/"; t0 = time.time()
sys.path.insert(0, R + "research_notes/문장으로 결함 가르치기/code"); import torch, pick as P
tr = np.asarray(P.Pool(D, torch.device("cpu")).tr); Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); res = {}
for s in range(3):
    d = np.load(W + f"y5_s{s}.npz"); u, e = Y[d["Ui"]], Y[d["Ei"]]; mu, sd = d["U"].mean(0), d["U"].std(0) + 1e-6; U, E = ((d[k] - mu) / sd for k in "UE"); N = len(U); m5 = np.load(R + f"results/label_pick/pool_s{s}.npz")["p0"]
    at = lambda i: (lambda j: (m5[j], np.testing.assert_array_equal(tr[j], i))[0])(np.searchsorted(tr, i)); pu, pe = at(d["Ui"]), at(d["Ei"])
    w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.); b = np.load(W + "y5_blob.npy"); rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N; I = np.flatnonzero(rb >= .8)
    def f1(q): c = np.zeros((9, 9)); np.add.at(c, (e, q), w); f = 200 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9); return np.r_[f.mean(), f]
    lin = lambda t: LogisticRegression(C=1., max_iter=100).fit(U, t).predict(E)
    add = lambda n, v: res.setdefault(n, []).append((s, v))
    add("0장 | 글 모델 그대로", f1(pe.argmax(1))); add("0장 | 글 이름 -> 비라벨에 붙여 선형", f1(lin(pu.argmax(1))))
    t = np.full(N, 8); t[I] = pu[I].argmax(1); add("0장 | 위 + 덩어리 거르기", f1(lin(t)))
    for M in (30, 100, 300):
        for r in range(3):
            a = KMeans(M, n_init=1, random_state=100 * s + r, max_iter=40).fit(U[I]).labels_; V = np.stack([np.bincount(a, pu[I, k], minlength=M) for k in range(9)], 1); t = np.full(N, 8); t[I] = V.argmax(1)[a]; add(f"0장 | 군집 {M}개의 투표 + 거르기", f1(lin(t)))
    for K in (10, 20, 30):
        for r in range(3):
            q = KMeans(K, n_init=1, random_state=100 * s + r, max_iter=40).fit(U[I]); m = q.transform(U[I]).argmin(0); t = np.full(N, 8); t[I] = u[I[m]][q.labels_]; add(f"{K}장 | 기준선 (Y5)", f1(lin(t)))
    print(s, "%.0fs" % (time.time() - t0), flush=True)
print("방법 | Macro F1 (시드 0/1/2) | 종류별 [Ce Do EL ER Lo Ra Sc NF no]")
for n, v in res.items(): z = np.array([np.mean([x for q, x in v if q == s], 0) for s in range(3)]); print(f"{n} | {z[:,0].mean():.1f} {z[:,0].round(1).tolist()} | {z[:,1:].mean(0).round(0).astype(int).tolist()}")
