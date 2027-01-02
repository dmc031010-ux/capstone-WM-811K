"""Scratch를 조각내 다시 합치면 다른 Scratch가 되는가 (진단, 학습 없음, 개발 절반). 사용: parts.py K --data D --pick P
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


rows = []
for s in range(3):
    rng = np.random.default_rng(s)
    M = np.load(os.path.join(a.pick, f"m5_s{s}.npy"))
    lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
    un = half.copy(); un[lab] = False
    bank = []
    for k in range(9):
        p = pieces(rng.permutation(lab[Y[lab] == k])[:50], rng, 60)[0]
        bank.append(p[rng.permutation(len(p))[:1000]])                         # 종류마다 조각 수를 같게
    def score(idx):
        p, w, L = pieces(idx, rng, 40)
        n = np.bincount(w, minlength=len(idx)).clip(1)
        return np.stack([np.bincount(w, near(p, b), len(idx)) / n for b in bank], 1), L
    bal = np.concatenate([rng.permutation(np.nonzero(un & (Y == k))[0])[:80] for k in range(9)])
    sc, _ = score(bal); y, pred = Y[bal], sc.argmax(1)
    q = M[:, 6] / (M[:, 6] + M[:, 8])
    hard = np.nonzero(un & np.isin(Y, (6, 8)) & (M[:, 6] + M[:, 8] > .8) & (q > .05) & (q < .95))[0]
    sh, L = score(hard); t = Y[hard] == 6; part = sh[:, 6] - sh[:, 8]
    lo = np.log(q[hard] / (1 - q[hard])); z = lambda *c: np.column_stack([(v - v.mean()) / (v.std() + 1e-9) for v in c])
    cv = lambda X: auc(t, cross_val_predict(LogisticRegression(), X, t, cv=5, method="decision_function"))
    rows.append([100 * (pred[y == 6] == 6).mean(), 100 * (pred[y != 6] == 6).mean(), 100 * (pred[y == 8] == 6).mean(),
                 auc(t, part), auc(t, L), auc(t, lo), cv(z(lo, np.log(L + 1))), cv(z(lo, np.log(L + 1), part)), t.sum(), len(t)])
r = np.array(rows); m = r.mean(0)
print(f"조각 {K}x{K}: Scratch 맞힘 {m[0]:.0f}% | 다른 종류를 Scratch로 {m[1]:.0f}% (none은 {m[2]:.0f}%)")
print(f"   모델이 망설이는 웨이퍼 {m[9]:.0f}장(Scratch {m[8]:.0f}) 가르기 AUC: 조각 {m[3]:.3f} | 가장 긴 덩어리 길이 {m[4]:.3f} | 모델 {m[5]:.3f} | 모델+길이 {m[6]:.3f} | 모델+길이+조각 {m[7]:.3f}  시드별 더한 몫 {(r[:,7]-r[:,6]).round(3).tolist()}", flush=True)
