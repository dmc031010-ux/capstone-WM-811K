"""06 이 새로 낸 숫자 재계산 (val 만, 저장된 마지막 epoch 확률)"""
import sys; sys.dont_write_bytecode = True
sys.path[:0] = ["debate/y23", "C:/Users/annan/umm_y21"]
import numpy as np
import y23_verdict as V
_l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k)
from wafer.data import WM811K
ds = WM811K("C:/Users/annan/wafer_cache", size=96, split_seed=0); y = ds.labels[ds.val]; LS, SC = V.LS, V.SC
def P(a, L, s):
    r, t = {"SA": ("y23", f"SA_lab{L}"), "KA": ("y21", f"A_lab{L}")}.get(a, ("y16" if L == 0 else "y20", f"{a}_wc_lab{L}"))
    z = np.load(f"runs/{r}/ver3ft_resnet18_{t}_s{s}_valprobs.npz"); assert np.array_equal(z["val_idx"], ds.val); return np.log(z["last"].astype(float) + 1e-30)
X = {(a, *q): P(a, *q) for a in V.ARM for q in LS}
def rec(s, pos, n):  # 오탐 n 개 이하를 지키는 가장 낮은 문턱에서의 재현율
    neg = np.sort(s[~pos])[::-1]; return (s[pos] > neg[n]).mean()
d = y != 8; sd = lambda p: p[:, :8].max(1) - p[:, 8]
print("[R1] 오탐(none->결함) 수를 쌍별 SA 의 argmax 오탐 수에 맞춘 결함 재현율, 9회 평균")
R = {a: np.array([rec(sd(X[(a, *q)]), d, int(((X[("SA", *q)].argmax(1) != 8) & ~d).sum())) for q in LS]) for a in V.ARM}
for a in V.ARM: print(f"  {a:2s} {R[a].mean():.4f}")
for x, z in (("SA", "S"), ("KA", "K4"), ("KA", "SA")): v = R[x] - R[z]; print(f"  {x}-{z} {v.mean():+.4f} ({v.min():+.4f} ~ {v.max():+.4f}) 양수 {(v > 0).sum()}/9")
print("[R2] 재학습 - 로짓 보정(+0.5log), ep90 macro")
f = lambda p: V.f1(np.bincount(y * 9 + p, minlength=81).reshape(9, 9)).mean()
for x, z in (("SA", "S"), ("KA", "K4")):
    v = []
    for q in LS: n = np.bincount(ds.labels[ds.labeled_subset(.05, q[0])], minlength=9); v.append(f(X[(x, *q)].argmax(1)) - f((X[(z, *q)] + .5 * np.log(n / n.sum())).argmax(1)))
    v = np.array(v); print(f"  {x} - ({z}+0.5log) {v.mean():+.6f} ({v.min():+.6f} ~ {v.max():+.6f}) 양수 {(v > 0).sum()}/9")
print("[Scratch] 오검출 수를 쌍별 SA argmax 수에 맞춘 재현율")
c = y == SC
for nm, g in (("Scratch 확률 순", lambda p: p[:, SC]), ("Scratch - 나머지 최대", lambda p: p[:, SC] - np.delete(p, SC, 1).max(1))):
    r = {a: np.array([rec(g(X[(a, *q)]), c, int(((X[("SA", *q)].argmax(1) == SC) & ~c).sum())) for q in LS]) for a in ("SA", "KA")}; print(f"  {nm}: SA {r['SA'].mean():.3f} KA {r['KA'].mean():.3f} 양수 {(r['KA'] > r['SA']).sum()}/9")
