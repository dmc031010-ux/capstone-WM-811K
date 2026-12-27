"""02 C2 보고용 (판정에 안 씀): B−A, 같은 웨이퍼의 예측 전환 (마지막 epoch, 9쌍 합). 덩어리 크기는 원래 칩 격자로 되돌릴 수 있는 웨이퍼 (h, w ≤ 96) 만 칩 수로 재고, 넘는 웨이퍼는 따로 센다."""
import os, sys, numpy as np
sys.dont_write_bytecode = True; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "C:/Users/annan/umm_y21"]
_l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k)
import y21_verdict as V
from wafer.data import WM811K
from scripts.shrink_aug import down_grid, largest
c = "C:/Users/annan/wafer_cache"; X, Y = ("K4", "K4") if "--k4" in sys.argv else ("A", "B"); W = {(a, *q): V.load(a, *q) for a in {X, Y} for q in V.LS}; vi = W[(X, 0, 0)]["vi"]; ds = WM811K(c, size=96, split_seed=0); sh = np.load(c + "/wm811k_shapes_dies.npy")[vi]; y = ds.labels[vi]
print(f"{X} -> {Y}, 9쌍 합 | 클래스 크기 (장수) | none→정답 / 정답→none | none→다른 결함 / 다른 결함→none | 다른 결함→정답 / 정답→다른 결함 | 재현율 9회 평균")
for k in ("Scratch", "Loc", "Edge-Loc", "Center"):
    t = V.I(k); j = np.nonzero(y == t)[0]; big = sh[j, :2].max(1) > 96; n = np.array([0 if b else len(largest(down_grid(ds.fetch([vi[i]], "cpu")[0, 0].numpy(), *sh[i, :2]))) for i, b in zip(j, big)])
    for nm, m in (("<15칩", ~big & (n < 15)), ("15-30칩", ~big & (n >= 15) & (n <= 30)), (">30칩", ~big & (n > 30)), ("격자>96 (칩 수 못 잼)", big)):
        T = np.zeros((3, 3), int); ra = []; rb = []
        for q in V.LS:
            g = lambda a: (lambda p: np.where(p == t, 0, np.where(p == 8, 1, 2)))(W[(a, *q)]["P"][j[m]].argmax(1)); u, v = g(X), g(Y); np.add.at(T, (u, v), 1); ra.append((u == 0).mean() if m.any() else np.nan); rb.append((v == 0).mean() if m.any() else np.nan)
        print(f"  {k:8s} {nm} ({m.sum()}) | {T[1, 0]} / {T[0, 1]} | {T[1, 2]} / {T[2, 1]} | {T[2, 0]} / {T[0, 2]} | {np.mean(ra):.3f} -> {np.mean(rb):.3f}")
