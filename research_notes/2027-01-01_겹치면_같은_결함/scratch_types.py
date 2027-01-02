"""Scratch를 유형으로 나누면 되는가 (진단, 학습 없음). 1) 본보기 수를 늘린 곡선 2) 유형별 모델의 놓침. 사용: types.py --data D --pick P"""
import argparse, os, time, warnings
import numpy as np, torch
from scipy import ndimage
import overlap as V
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--pick"); a = ap.parse_args()
torch.set_num_threads(6); torch.set_grad_enabled(False)
V.TF, V.FREE = V.TF[:1], ("F1",)
ds = V.P.Pool(a.data, torch.device("cpu")); cpu = torch.device("cpu")
Y, D = ds.labels[ds.tr], np.load(os.path.join(a.data, "wm811k_shapes_dies.npy"))[ds.tr, :2].astype(int)
half = np.random.default_rng(77).random(len(Y)) < .5
rng = np.random.default_rng(0)
print("학습 웨이퍼 속 Scratch", (Y == 6).sum(), "장", flush=True)
# 1) 본보기는 판정 절반, 대상은 개발 절반. 본보기 라벨을 모두 아는 상한 시험이다.
tg = np.concatenate([rng.permutation(np.nonzero(half & (Y == k))[0])[:(250 if k == 6 else 60)] for k in range(9)])
tp = [rng.permutation(np.nonzero(~half & (Y == k))[0])[:400] for k in range(9)]
C = V.cand_polar(V.maps(ds, ds.tr[tg], D[tg], rng))
allt = np.concatenate(tp)
B = torch.cat([V.bank_polar(V.maps(ds, ds.tr[z], D[z], rng)[:, 2]) for z in np.array_split(allt, 6)])
order = np.concatenate([np.arange(len(z)) for z in tp])
print("본보기 수 | Scratch를 맞힘 | 다른 결함을 Scratch로 부름 | 나머지 결함(Random, none, Near-full 제외) 맞힘")
for n in (5, 20, 50, 150, 400):
    u = order < n
    p = V.match(C, B[torch.from_numpy(u)], torch.from_numpy(Y[allt[u]]))[0]["F1", 1].numpy().argmax(1)
    y = Y[tg]
    print(f"{n:5d}  | {100*(p[y==6]==6).mean():5.1f}% | {100*(p[y!=6]==6).mean():5.1f}% | {100*np.mean([(p[y==k]==k).mean() for k in range(5)]):5.1f}%", flush=True)
# 2) 유형: 가장 긴 불량 덩어리로 잰 길이와 자리
idx = np.nonzero(Y == 6)[0]
X = ds.fetch(ds.tr[idx], cpu).numpy().reshape(-1, 96, 96)
F = []
for x, i in zip(X, idx):
    d = V.native(x, *D[i]); f = d == 2
    l, m = ndimage.label(f, np.ones((3, 3)))
    sz = np.bincount(l.ravel())[1:]; r, c = np.nonzero(l == sz.argmax() + 1)
    y, xx = (r + .5) / d.shape[0] * 2 - 1, (c + .5) / d.shape[1] * 2 - 1
    w = np.linalg.eigvalsh(np.cov(np.stack([r, c]))) if len(r) > 2 else np.array([0, 1.])
    F.append((sz.max(), np.hypot(y, xx).mean(), (max(w[0], 0) + 1/12) / (w[1] + 1/12), f.sum() / (d > 0).sum(), sz.max() / f.sum()))
F = np.array(F)
Ms = []
for s in range(3):
    M = np.load(os.path.join(a.pick, f"m5_s{s}.npy"))[idx].argmax(1).astype(float)
    M[np.isin(ds.tr[idx], np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))] = np.nan
    Ms.append(M)
Ms = np.array(Ms)
def show(t, m):
    q = Ms[:, m]; ok = ~np.isnan(q)
    print(f"  {t:34s} {m.sum():4d}장 | 맞힘 {100*(q[ok]==6).mean():5.1f}% | none으로 {100*(q[ok]==8).mean():5.1f}% | Loc으로 {100*(q[ok]==4).mean():5.1f}%")
print("유형별 5% 모델의 결과(3시드)")
show("전체", np.ones(len(idx), bool))
L = F[:, 0]
for lo, hi in ((0, 6), (6, 10), (10, 16), (16, 30), (30, 9999)): show(f"가장 긴 덩어리 {lo}~{hi-1} die", (L >= lo) & (L < hi))
show("가장자리 쪽(반지름 0.7 이상)", F[:, 1] >= .7); show("안쪽(0.7 미만)", F[:, 1] < .7)
show("곧고 가늚(폭/길이 분산비 0.1 미만)", F[:, 2] < .1); show("휘거나 뭉툭함", F[:, 2] >= .1)
show("끊어짐(가장 긴 덩어리가 불량의 1/4 미만)", F[:, 4] < .25); show("이어짐", F[:, 4] >= .25)
np.save("results/overlap_same/scratch_types.npy", np.column_stack([ds.tr[idx], F]))
