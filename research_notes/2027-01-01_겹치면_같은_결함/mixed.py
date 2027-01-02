"""다른 결함에 섞인 Scratch를 조각이 찾는가 (진단, 학습 없음, 개발 절반). 사용: mixed.py 7 --data D --pick P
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


from wafer import models as wm
N9 = V.NAMES
ax = lambda n: ((np.arange(96) + .5) * n / 96).astype(int)                     # 원본을 만든 식과 같음
up = lambda d: d[np.ix_(ax(d.shape[0]), ax(d.shape[1]))]
nat = lambda i: V.native(ds.fetch(ds.tr[[i]], torch.device("cpu")).numpy().reshape(96, 96), *D[i])
chk = np.random.default_rng(1).choice(np.nonzero(D.max(1) <= 96)[0], 100, replace=False)
print("다시 그린 그림이 원본과 같은 비율", np.mean([(up(nat(i)) == ds.fetch(ds.tr[[i]], torch.device("cpu")).numpy().reshape(96, 96)).mean() > .999 for i in chk]))


def pc(d, rng, cap=150):
    f = d == 2; l, _ = ndimage.label(f, E8); sz = np.bincount(l.ravel()); sz[0] = 0
    v = np.pad(np.where(f, 1, np.where(d > 0, -1, 0)).astype(np.int8), H)
    r, c = np.nonzero(f & (sz[l] >= 2)); o = rng.permutation(len(r))[:cap]
    return np.array([v[y:y + K, z:z + K] for y, z in zip(r[o], c[o])], np.int8).reshape(-1, K, K)


out = {}
for s in range(3):
    rng = np.random.default_rng(20 + s)
    lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
    un = half.copy(); un[lab] = False
    bank = {k: (lambda p: p[rng.permutation(len(p))[:1000]])(pieces(rng.permutation(lab[Y[lab] == k])[:50], rng, 60)[0]) for k in range(9)}
    net = V.P.load_net(f"results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt", torch.device("cpu")).eval()
    key = D[:, 0] * 1000 + D[:, 1]; okd = D.max(1) <= 96
    sets, meta = [], []
    for k in (8, 0, 1, 2, 3, 4, 5):
        base = np.nonzero(un & (Y == k) & okd)[0]; scr = np.nonzero(un & (Y == 6) & okd)[0]; loc = np.nonzero(un & (Y == 4) & okd)[0]
        n = 0
        for b in rng.permutation(base):
            i, j = scr[key[scr] == key[b]], loc[(key[loc] == key[b]) & (loc != b)]
            if not len(i) or not len(j): continue
            db, di, dj = nat(b), nat(rng.choice(i)), nat(rng.choice(j))
            # 더하는 것: 진짜 Scratch / 같은 수를 흩은 것 / 다른 결함(Loc)
            on = np.argwhere(db > 0); m = int((di == 2).sum())
            sc = db.copy(); r = on[rng.permutation(len(on))[:m]]; sc[r[:, 0], r[:, 1]] = 2
            add = lambda o: np.where((db > 0) & (o == 2), 2, db)
            sets += [add(di), sc, add(dj)]; meta.append(k); n += 1
            if n == 60: break
    X = torch.from_numpy(np.stack([up(d) for d in sets])[:, None])
    x0 = ds.fetch(ds.tr[:1], torch.device("cpu")); X = X.to(x0.dtype).reshape(-1, *x0.shape[1:])
    lo = torch.cat([net(wm.to_input(z)) for z in X.split(256)]).numpy()
    ps = [pc(d, rng) for d in sets]; w = np.repeat(np.arange(len(ps)), [len(p) for p in ps]); allp = np.concatenate(ps)
    g = near(allp, bank[6]) - np.max([near(allp, bank[k]) for k in (0, 1, 2, 3, 4, 5, 8)], 0)
    part = np.array([np.sort(g[w == i])[-10:].mean() if (w == i).any() else -1 for i in range(len(ps))])
    meta = np.array(meta); sf = np.exp(lo - lo.max(1, keepdims=True)); sf /= sf.sum(1, keepdims=True)
    for k in np.unique(meta):
        m = meta == k; row = [m.sum(), (lo[::3][m].argmax(1) == 6).mean()]
        for v in (part, lo[:, 6], np.log(sf[:, 6] + 1e-9)):
            q = v.reshape(-1, 3)[m]; row += [auc([1] * len(q) + [0] * len(q), np.r_[q[:, 0], q[:, j]]) for j in (1, 2)]
        out.setdefault(k, []).append(row)
print("바탕 결함 | 쌍 | 모델이 Scratch라 부름 | AUC Scratch 대 흩은 불량: 조각, 모델 | AUC Scratch 대 Loc: 조각, 모델 (모델은 두 점수 중 나은 것)")
T = []
for k in (8, 0, 1, 2, 3, 4, 5):
    r = np.mean(out[k], 0); T.append([r[2], max(r[4], r[6]), r[3], max(r[5], r[7])])
    print(f"  {N9[k]:10s} {r[0]:3.0f} | {100*r[1]:3.0f}% | {T[-1][0]:.3f}, {T[-1][1]:.3f} | {T[-1][2]:.3f}, {T[-1][3]:.3f}")
print("  결함 6종 평균        ", np.mean(T[1:], 0).round(3).tolist())
