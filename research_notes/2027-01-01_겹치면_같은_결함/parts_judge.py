"""조각 재판정의 판정 시험 (사전등록_조각.md). 사용: parts_judge.py 7 --data D --pick P
웨이퍼의 불량 조각(KxK die)마다 종류별 조각 모음(라벨 5%, 8방향)에서 가장 닮은 것을 찾고, 평균 거리가 가장 작은 종류로 부른다."""
import argparse, os, warnings
import numpy as np, torch
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import cross_val_predict
import overlap as V
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("K", type=int); ap.add_argument("--data"); ap.add_argument("--pick"); a = ap.parse_args()
K, H = a.K, a.K // 2
torch.set_num_threads(6); torch.set_grad_enabled(False)
ds = V.P.Pool(a.data, torch.device("cpu"))
Y, D = ds.labels[ds.tr], np.load(os.path.join(a.data, "wm811k_shapes_dies.npy"))[ds.tr, :2].astype(int)
half = np.random.default_rng(77).random(len(Y)) < .5
E8 = np.ones((3, 3))


def pieces(idx, rng, cap):
    """이웃 불량이 있는 불량 die를 중심으로 자른 조각(+1 불량, -1 정상, 0 바깥), 웨이퍼 번호, 가장 긴 덩어리 크기."""
    X = ds.fetch(ds.tr[idx], torch.device("cpu")).numpy().reshape(-1, 96, 96)
    P, W, L = [], [], []
    for i, x in enumerate(X):
        d = V.native(x, *D[idx[i]]); f = d == 2
        l, _ = ndimage.label(f, E8); sz = np.bincount(l.ravel()); sz[0] = 0
        L.append(sz.max())
        v = np.pad(np.where(f, 1, np.where(d > 0, -1, 0)).astype(np.int8), H)
        r, c = np.nonzero(f & (sz[l] >= 2))
        o = rng.permutation(len(r))[:cap]
        P += [v[y:y + K, z:z + K] for y, z in zip(r[o], c[o])]; W += [i] * len(o)
    return np.array(P, np.int8).reshape(-1, K, K), np.array(W), np.array(L, float)


def near(q, bank):
    """조각마다 모음에서 가장 닮은 조각과의 닮음(-1~1)."""
    b = torch.from_numpy(np.concatenate([np.rot90(z, r, (1, 2)) for z in (bank, bank[:, ::-1]) for r in range(4)]).reshape(-1, K * K).astype(np.float32))
    q = torch.from_numpy(q.reshape(-1, K * K).astype(np.float32))
    return torch.cat([(z @ b.T).max(1)[0] for z in q.split(2048)]).numpy() / (K * K)


def f1(pred, y):
    tp = ((pred == 6) & (y == 6)).sum()
    return 200 * tp / ((pred == 6).sum() + (y == 6).sum())


NM = ("모델 그대로", "모델만 다시 맞춤", "모델+길이", "모델+길이+조각", "모델+길이+다른 시드")
Ms = [np.load(os.path.join(a.pick, f"m5_s{s}.npy")) for s in range(3)]
lg = lambda M, i: np.log((M[i, 6] + 1e-6) / (M[i, 8] + 1e-6))
res, cnt = [], []
for s in range(3):
    rng, M = np.random.default_rng(50 + s), Ms[s]
    lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
    un = np.ones(len(Y), bool); un[lab] = False
    bank = {}
    for k in (6, 8):
        p = pieces(rng.permutation(lab[Y[lab] == k])[:50], rng, 60)[0]
        bank[k] = p[rng.permutation(len(p))[:1000]]
    q = M[:, 6] / (M[:, 6] + M[:, 8] + 1e-9)
    idx = np.nonzero(un & (M[:, 6] + M[:, 8] > .5) & (q > .02) & (q < .98))[0]
    p, w, L = pieces(idx, rng, 40)
    n = np.bincount(w, minlength=len(idx)).clip(1)
    part = (np.bincount(w, near(p, bank[6]), len(idx)) - np.bincount(w, near(p, bank[8]), len(idx))) / n
    c, ln = lg(M, idx), np.log(L + 1)
    dev, t = half[idx], Y[idx] == 6
    sides = {d: np.nonzero(un & (half == d))[0] for d in (True, False)}
    row = [f1(M[sides[False]].argmax(1), Y[sides[False]])]
    for X in ([c], [c, ln], [c, ln, part], [c, ln, lg(Ms[(s + 1) % 3], idx)]):
        X = np.column_stack(X); mu, sd = X[dev].mean(0), X[dev].std(0) + 1e-9; X = (X - mu) / sd
        g = LogisticRegression().fit(X[dev], t[dev]).decision_function(X)
        def whole(th, d):
            pr = M.argmax(1); pr[idx] = np.where(g > th, 6, 8)
            return f1(pr[sides[d]], Y[sides[d]])
        ths = np.quantile(g[dev], np.linspace(.3, .99, 70))
        row.append(whole(ths[np.argmax([whole(x, True) for x in ths])], False))
    res.append(row); cnt.append((len(idx), t.sum(), (~dev).sum()))
    print(f"[s{s}] 재판정 대상 {cnt[-1]} (전체, 그중 Scratch, 판정 절반)", np.round(row, 2).tolist(), flush=True)
r = np.array(res)
for j, nme in enumerate(NM): print(f"{nme:12s} Scratch F1 {r[:, j].mean():.2f}  시드별 {r[:, j].round(2).tolist()}")
d1, d0, d2 = r[:, 3] - r[:, 2], r[:, 3] - r[:, 0], r[:, 4] - r[:, 2]
ok1, ok2 = d1.mean() >= 1 and (d1 > 0).all(), d0.mean() >= 1.5 and (d0 > 0).all()
print(f"기준 1 조각의 몫 {d1.mean():+.2f} {d1.round(2).tolist()} {'통과' if ok1 else '실패'} | 기준 2 모델 대비 {d0.mean():+.2f} {d0.round(2).tolist()} {'통과' if ok2 else '실패'} | 진단: 다른 시드의 몫 {d2.mean():+.2f}")
