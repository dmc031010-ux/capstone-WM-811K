"""02 C2·C3 보고용: 축소 맵의 실제 칩 수·원본 복귀·실제 변경 비율과, 96×96 입력에서 실제 저칩과의 비교. 라벨 5% 만 쓴다. 학습이 끝난 뒤 CPU 로 돌린다. 인자: 라벨 묶음"""
import sys, numpy as np, torch
_l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k); sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y22")
from scipy.ndimage import distance_transform_cdt, label
from wafer.data import WM811K, CLASSES, unpack2bit
from scripts import coarsen_aug as CA
C = "C:/Users/annan/wafer_cache"; ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); L = int(sys.argv[1]); a = np.asarray(ds.labeled_subset(.05, L)); y = ds.labels[a]; dies = sh[a, 2]
def feat(x):
    f = x == 2; lb, m = label(f, np.ones((3, 3)))
    if not m: return f.sum() / (x > 0).sum(), 0, 0
    c = lb == 1 + np.bincount(lb.ravel())[1:].argmax(); return f.sum() / (x > 0).sum(), c.sum(), 2 * distance_transform_cdt(np.pad(c, 1), "chessboard").max() - 1
for s in range(3):
    A = CA.CoarsenAug(ds, a, sh, L, s, keep_grids=True); print(f"묶음 {L} seed {s}: 클래스 | 버전 수, 원본 복귀, 칩 <500 / 500-1199 / 1200+ (복귀 제외) | 원본과 실제로 다른 버전 비율")
    for c in A.stat:
        r = A.row[(y == CLASSES.index(c)) & (A.row >= 0)]; n = np.array([(g > 0).sum() for k in r for g in A.grids[k] if g is not None]); ch = np.mean([(A.var[k] != ds.packed[A.wafer_idx[k]][None]).any((1, 2)).mean() for k in r]); print(f"  {c:9s} {len(r)*16} {A.stat[c]['fallback']} {(n < 500).mean():.1%} / {((n >= 500) & (n < 1200)).mean():.1%} / {(n >= 1200).mean():.1%} | {ch:.3f}")
        if s == 0 and c in ("Scratch", "Loc", "Edge-Loc", "Center", "Donut", "none"):
            j = np.nonzero((y == CLASSES.index(c)) & (dies >= 500) & (dies < 1200))[0][:300]; med = lambda v: np.round(np.median(np.array(v), 0), 3).tolist(); v = [feat(x) for k in r[:150] for x in unpack2bit(torch.from_numpy(np.array(A.var[k][:4])))[:, 0].numpy()]
            print(f"      96x96 중앙값 [불량 픽셀 비율, 최대 덩어리 픽셀, 덩어리 최대 두께]: 실제 저칩 {med([feat(ds.fetch([a[u]], 'cpu')[0, 0].numpy()) for u in j])} | 축소 {med(v)}")
