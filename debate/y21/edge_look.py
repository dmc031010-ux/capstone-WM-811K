"""Edge-Loc·Loc 오류 모양 보기 (val 만). K4 9회 마지막 epoch 다수 예측 기준."""
import sys, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from wafer.data import WM811K
from sklearn.metrics import roc_auc_score as auc
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
W = "C:/Users/annan/wafer_cache"; ds = WM811K(W, size=96, split_seed=0); sh = np.load(W + "/wm811k_shapes_dies.npy"); rng = np.random.default_rng(3)
def L(a): return [np.load(f"runs/{'y16' if l == 0 else 'y20'}/ver3ft_resnet18_{a}_wc_lab{l}_s{s}_valprobs.npz") for l in range(3) for s in range(3)]
Z = L("K4"); vi = Z[0]["val_idx"]; y = ds.labels[vi]; p = np.stack([z["last"].argmax(1) for z in Z]); pS = np.stack([z["last"].argmax(1) for z in L("S")])
v = lambda c, q=p: (q == c).sum(0); hi = 6
G = {"none->EdgeLoc": (y == 8) & (v(2) >= hi), "EdgeLoc ok": (y == 2) & (v(2) >= hi), "EdgeLoc->none": (y == 2) & (v(8) >= hi), "none->Loc": (y == 8) & (v(4) >= hi), "Loc ok": (y == 4) & (v(4) >= hi), "Loc->none": (y == 4) & (v(8) >= hi), "EdgeLoc->Loc": (y == 2) & (v(4) >= hi), "Loc->EdgeLoc": (y == 4) & (v(2) >= hi), "none ok": (y == 8) & (v(8) >= hi)}
t = (np.arange(96) + .5) / 48 - 1; yy, xx = np.meshgrid(t, t, indexing="ij"); rr = np.hypot(yy, xx); th = np.arctan2(yy, xx); T = np.arange(36) * np.pi / 18
D = abs((th[None] - T[:, None, None] + np.pi) % (2 * np.pi) - np.pi) < np.pi / 8
def feat(i):
    x = ds.fetch(i, "cpu")[:, 0].numpy(); f, w = x > 1.5, x > .5; R = rr > .75; o = []
    for a, b in zip(f, w):
        e = lambda m: (a & m).sum() / max((b & m).sum(), 1); s = np.array([e(R & d) for d in D]); inn = e(rr < .75); o.append([e(rr < 9), e(R), inn, s.max(), s.max() - np.median(s), (s > .5 * s.max()).mean()])
    return np.array(o)
N = ["불량률", "테두리 불량률", "안쪽 불량률", "테두리 최대 부채꼴", "최대-중앙 부채꼴", "뭉친 각도 폭"]; F = {}
for k, m in G.items():
    j = np.nonzero(m)[0]; F[k] = feat(vi[j if len(j) <= 400 else rng.choice(j, 400, replace=False)]); print(f"{k:14s} n={len(j):5d} die {np.median(sh[vi[j], 2]):.0f} | " + " ".join(f"{n} {q:.3f}" for n, q in zip(N, np.median(F[k], 0))))
a, b = F["EdgeLoc ok"], F["none->EdgeLoc"]; print("Edge-Loc 정답 vs none 오탐 AUC", {n: round(auc(np.r_[np.ones(len(a)), np.zeros(len(b))], np.r_[a[:, j], b[:, j]]), 3) for j, n in enumerate(N)})
e = y == 2; print("Edge-Loc 1회당 재현율·none 오탐: K4 %.3f %.0f | S %.3f %.0f" % ((p[:, e] == 2).mean(), (p[:, y == 8] == 2).sum(1).mean(), (pS[:, e] == 2).mean(), (pS[:, y == 8] == 2).sum(1).mean()))
print("K4 만 자주 틀리는 none->Edge-Loc (K4>=6, S<=3):", ((y == 8) & (v(2) >= hi) & (v(2, pS) <= 3)).sum(), "| S 만:", ((y == 8) & (v(2) <= 3) & (v(2, pS) >= hi)).sum(), "| 둘 다:", ((y == 8) & (v(2) >= hi) & (v(2, pS) >= hi)).sum())
for nm, ks in (("edge", ["none->EdgeLoc", "EdgeLoc ok", "EdgeLoc->none"]), ("loc", ["none->Loc", "Loc ok", "Loc->none", "EdgeLoc->Loc", "Loc->EdgeLoc"])):
    q = 16 if nm == "edge" else 8; rows = len(ks) * q // 8; f, ax = plt.subplots(rows, 8, figsize=(16, 2.1 * rows)); ax = ax.ravel(); [x.axis("off") for x in ax]
    for r, k in enumerate(ks):
        j = np.nonzero(G[k])[0]; j = rng.permutation(j)[:q]
        for c, u in enumerate(j): x = ax[r * q + c]; x.imshow(ds.fetch([vi[u]], "cpu")[0, 0], cmap=ListedColormap(["white", "#d5dbe3", "#c00000"]), vmin=0, vmax=2, interpolation="nearest"); x.set_title(k, fontsize=9)
    f.tight_layout(); f.savefig(f"debate/y21/look_{nm}.png", dpi=70)
