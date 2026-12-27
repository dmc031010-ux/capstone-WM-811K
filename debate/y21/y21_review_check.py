"""06 의 새 숫자 재계산 (val 만, 저장된 마지막 epoch 확률). 판정에 안 씀."""
import sys, numpy as np
sys.dont_write_bytecode = True; sys.path[:0] = ["debate/y21", "C:/Users/annan/umm_y21"]
_l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k)
import y21_verdict as V
from sklearn.metrics import average_precision_score as AP
from wafer.data import WM811K
from scripts.shrink_aug import down_grid, largest
c = "C:/Users/annan/wafer_cache"; W = {(a, *q): V.load(a, *q) for a in V.ARM for q in V.LS}; vi = W[("K4", 0, 0)]["vi"]; ds = WM811K(c, size=96, split_seed=0); sh = np.load(c + "/wm811k_shapes_dies.npy")[vi]; y = ds.labels[vi]; d = sh[:, 2]; small = (d >= 500) & (d < 1200)
cm = lambda p: np.bincount(y * 9 + p, minlength=81).reshape(9, 9); PR = {}
for q in V.LS:
    n = np.bincount(ds.labels[ds.labeled_subset(.05, q[0])], minlength=9)
    for a in V.ARM: PR[(a, *q)] = W[(a, *q)]["P"]
    s = np.log(PR[("K4", *q)] + 1e-30) + .5 * np.log(n / n.sum()); e = np.exp(s - s.max(1, keepdims=True)); PR[("K4+0.5log", *q)] = e / e.sum(1, keepdims=True)
M = {}
for a in (*V.ARM, "K4+0.5log"):
    r = []
    for q in V.LS: P = PR[(a, *q)]; m = cm(P.argmax(1)); tp = m[:8, :8].sum(); r.append([tp / m[:, :8].sum(), tp / m[:8].sum(), m[6, 6] / m[:, 6].sum(), m[6, 6] / m[6].sum(), V.f1(m).mean(), AP(y[small] == 6, P[small, 6]), *(m[k, k] / m[k].sum() for k in (1, 7))])
    M[a] = np.mean(r, 0); print(f"{a:10s} 결함 검출 P {M[a][0]:.3f} R {M[a][1]:.3f} | Scratch P {M[a][2]:.3f} R {M[a][3]:.3f} | macro {M[a][4]:.6f} | Scratch AP 500-1199 {M[a][5]:.4f} | 재현율 Donut {M[a][6]:.3f} Near-full {M[a][7]:.3f}")
print(f"보정이 재현한 A 의 ep90 macro 상승 비율 {(M['K4+0.5log'][4] - M['K4'][4]) / (M['A'][4] - M['K4'][4]):.3f}\n\n[같은 격자 기준 재현율, 격자 ≤ 96] 클래스 크기 (장수) K4 / A / B")
for k in ("Scratch", "Loc", "Edge-Loc", "Center"):
    j = np.nonzero((y == V.I(k)) & (sh[:, :2].max(1) <= 96))[0]; n = np.array([len(largest(down_grid(ds.fetch([vi[i]], "cpu")[0, 0].numpy(), *sh[i, :2]))) for i in j])
    for nm, m in (("<15", n < 15), ("15-30", (n >= 15) & (n <= 30)), (">30", n > 30)): print(f"  {k:8s} {nm:5s} ({m.sum()}) " + " / ".join(f"{np.mean([(PR[(a, *q)][j[m]].argmax(1) == V.I(k)).mean() for q in V.LS]):.3f}" for a in V.ARM))
for x, z, rm in (("A", "K4", {(1, 0)}), ("B", "A", {(0, 0), (1, 0)})): v = [W[(x, *q)]["late"] - W[(z, *q)]["late"] for q in V.LS if q not in rm]; print(f"다시 돌린 쌍 제외 {x}-{z} 61-90 macro: {np.mean(v):+.6f} ({sum(u > 0 for u in v)}/{len(v)} 양수)")
