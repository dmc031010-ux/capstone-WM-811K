"""K4 warmcos 9회 마지막 epoch val 약점 집계. test 는 쓰지 않는다."""
import sys, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from wafer.data import WM811K, CLASSES as C
W = "C:/Users/annan/wafer_cache"; ds = WM811K(W, size=96, split_seed=0); sh = np.load(W + "/wm811k_shapes_dies.npy"); fr = np.load(W + "/fail_ratio.npy")
def L(a): return [np.load(f"runs/{'y16' if l == 0 else 'y20'}/ver3ft_resnet18_{a}_wc_lab{l}_s{s}_valprobs.npz") for l in range(3) for s in range(3)]
Z = L("K4"); vi = Z[0]["val_idx"]; y = ds.labels[vi]; P = np.stack([z["last"] for z in Z]).astype(float); p = P.argmax(2); pS = np.stack([z["last"] for z in L("S")]).argmax(2)
cm = lambda q, m=slice(None): np.stack([np.bincount(y[m] * 9 + r[m], minlength=81).reshape(9, 9) for r in q]).astype(float)
def prf(M): t = np.einsum("kii->ki", M); pr = t / np.maximum(M.sum(1), 1); rc = t / np.maximum(M.sum(2), 1); return pr.mean(0), rc.mean(0), (2 * t / np.maximum(M.sum(1) + M.sum(2), 1)).mean(0)
M = cm(p); pr, rc, f = prf(M); fs = prf(cm(pS))[2]; A = M.mean(0); n = A.sum(1); print("macro", f.mean().round(4))
W_ = (p != y).sum(0); print("\n클래스 | val수 | P | R | F1 (S) | macro 손실 몫 | 9회 모두 틀림 / 1회 이상 틀림 | 틀릴 때 확신(평균 최대확률)")
for c in np.argsort(f):
    m = y == c; e = p[:, m] != c; print(f"{C[c]:9s} | {m.sum()} | {pr[c]:.3f} | {rc[c]:.3f} | {f[c]:.3f} ({fs[c]:.3f}) | {(1-f[c])/(1-f).sum():.0%} | {(W_[m]==9).sum()} / {(W_[m]>0).sum()} | {P[:, m].max(2)[e].mean():.2f}")
print("\n가장 많은 혼동 (9회 평균 장수, 실제 -> 예측, 실제 클래스 중 비율, 예측 클래스 중 비율)")
B = A.copy(); np.fill_diagonal(B, 0)
for k in np.argsort(-B.ravel())[:16]: i, j = divmod(k, 9); print(f"{C[i]} -> {C[j]}: {B[i,j]:.0f}장, {B[i,j]/n[i]:.1%}, {B[i,j]/A[:,j].sum():.1%}")
print("\n소수 클래스의 오류 행선지")
for c in (6, 4, 2, 1, 5, 7): print(C[c], "놓침 ->", {C[j]: round(B[c, j], 1) for j in np.argsort(-B[c])[:4] if B[c, j] > .3}, "| 오탐 <-", {C[j]: round(B[j, c], 1) for j in np.argsort(-B[:, c])[:4] if B[j, c] > .3})
d = sh[vi, 2]; print("\ndie 수별 F1 (P/R, 장수)")
for nm, m in (("<500", d < 500), ("500-1199", (d >= 500) & (d < 1200)), (">=1200", d >= 1200)):
    a, b, g = prf(cm(p, m)); print(nm, " | ".join(f"{C[c]} {g[c]:.2f} ({a[c]:.2f}/{b[c]:.2f}, {(y[m]==c).sum()})" for c in range(8)))
print("\n불량률 중앙값: 9회 중 7회 이상 맞힘 / 7회 이상 틀림")
for c in (6, 4, 2, 1, 5, 7, 0): m = y == c; print(C[c], f"{np.median(fr[vi][m & (W_ <= 2)]):.3f} ({(m & (W_<=2)).sum()}) / {np.median(fr[vi][m & (W_ >= 7)]) if (m & (W_>=7)).any() else float('nan'):.3f} ({(m & (W_>=7)).sum()})")
u = np.stack([prf(cm(p[[i]]))[2] for i in range(9)]).reshape(3, 3, 9); print("\nF1 흔들림: 묶음 평균 간 폭 / 같은 묶음 seed SD"); print({C[c]: (round(np.ptp(u.mean(1)[:, c]), 3), round(u.std(1, ddof=1).mean(0)[c], 3)) for c in range(9)})
