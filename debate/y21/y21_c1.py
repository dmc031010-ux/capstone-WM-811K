"""02 C1: 줄인 뒤 가장 큰 덩어리가 원래 덩어리 밖으로 바뀌는 비율, 8칩 미만 비율 (라벨 5%, 9개 조합). 인자: 라벨 묶음. seed 0 전환 사례를 그림으로 저장."""
import sys, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
_l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k); sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y21")
from wafer.data import WM811K, CLASSES, unpack2bit
from scripts import shrink_aug as SA
C = "C:/Users/annan/wafer_cache"; ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); L = int(sys.argv[1]); a = np.asarray(ds.labeled_subset(.05, L)); y = ds.labels[a]
for s in range(3):
    A = SA.ShrinkAug(ds, a, sh, L, s); ex = {}; print(f"묶음 {L} seed {s}: 클래스 | 버전 수 | 전환 (비율) | 전환된 원본 웨이퍼 수/전체 | 줄인 뒤 최대 덩어리 <8")
    for c in SA.TARGETS:
        r = A.row[(y == CLASSES.index(c)) & (A.row >= 0)]; sw = np.zeros((len(r), 16), bool); sm = sw.copy()
        for n, k in enumerate(r):
            i = A.wafer_idx[k]; H, W = (int(v) for v in sh[i][:2]); g = SA.down_grid(ds.fetch([i], "cpu")[0, 0].numpy(), H, W); p = {tuple(q) for q in SA.largest(g)}
            for v, x in enumerate(unpack2bit(torch.from_numpy(np.array(A.var[k])))[:, 0].numpy()): q = SA.largest(SA.down_grid(x, H, W)); sw[n, v] = tuple(q[0]) not in p; sm[n, v] = len(q) < 8
            if sw[n].any(): ex.setdefault(c, []).append((i, k, int(sw[n].argmax())))
        print(f"  {c:9s} {sw.size} | {sw.sum()} ({sw.mean():.1%}) | {sw.any(1).sum()}/{len(r)} | {sm.sum()}")
    if s == 0:
        rng = np.random.default_rng(0); fig, ax = plt.subplots(4, 12, figsize=(18, 6.4)); [q.axis("off") for q in ax.ravel()]
        for u, c in enumerate(SA.TARGETS):
            e = ex.get(c, []); 
            for t, j in enumerate(rng.permutation(len(e))[:6]):
                i, k, v = e[j]; X = ds.fetch([i], "cpu")[0, 0].numpy(), unpack2bit(torch.from_numpy(np.array(A.var[k][v:v + 1])))[0, 0].numpy()
                for z in (0, 1): ax[u, 2 * t + z].imshow(X[z], cmap="viridis", vmin=0, vmax=2, interpolation="nearest"); ax[u, 2 * t + z].set_title(f"{c} {'shrunk' if z else 'orig'}", fontsize=8)
        fig.tight_layout(); fig.savefig(f"debate/y21/switch_examples_{L}.png", dpi=75)
