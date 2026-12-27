"""각도 흩기 점검. 기준은 00_step0_criteria.md. val 만."""
import importlib.util, sys, time, json
import numpy as np, torch
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from wafer import models as wm
from wafer.data import CLASSES
from scripts.run_wafer_recl import _build_resnet18_encoder
sp = importlib.util.spec_from_file_location("cb", "C:/Users/annan/umm_cleanbg/scripts/clean_bg.py"); cb = importlib.util.module_from_spec(sp); sp.loader.exec_module(cb)
from wafer.data import unpack2bit
W = "C:/Users/annan/wafer_cache"; t0 = time.time(); PK = np.load(W + "/wm811k_96_packed.npy", mmap_mode="r"); Y = np.load(W + "/wm811k_labels.npy"); sh = np.load(W + "/wm811k_shapes_dies.npy"); rng = np.random.default_rng(0)
RUN = [(l, s) for l in range(3) for s in range(3)]; path = lambda a, l, s, k: f"runs/{'y16' if l == 0 else 'y20'}/ver3ft_resnet18_{a}_wc_lab{l}_s{s}_{k}"
Z = [np.load(path("K4", l, s, "valprobs.npz")) for l, s in RUN]; vi = Z[0]["val_idx"]; y = Y[vi]; v = sum((z["last"].argmax(1) == 2).astype(int) for z in Z)
SETS = {"Edge-Loc": (vi[y == 2], .6, 2), "Loc": (vi[y == 4], -1, 4), "none오탐(E)": (vi[(y == 8) & (v >= 6)], .6, 2)}; REP, FR = 4, (0, .25, .5, 1.)
def make(i, r0):
    h, w = (int(q) for q in sh[i, :2])
    if max(h, w) > 96: return None
    x = unpack2bit(torch.from_numpy(np.array(PK[[i]])))[0, 0]; g = cb.to_grid(x, h, w).numpy().astype(np.int8).ravel(); r = np.hypot((np.arange(h)[:, None] + .5) * 2 / h - 1, (np.arange(w)[None] + .5) * 2 / w - 1).ravel()
    src = np.nonzero((g == 2) & (r > r0))[0]; near = {q: np.nonzero((g > 0) & (abs(r - r[q]) <= .04))[0] for q in src}; out = []; dr = 0
    for _ in range(REP):
        a = g.copy(); o = rng.permutation(src); cut = [int(round(f * len(o))) for f in FR]; out.append(a.copy()); k = 0
        for c in cut[1:]:
            for q in o[k:c]:
                n = near[q]; n = n[a[n] == 1]
                if len(n) and a[q] == 2: j = n[rng.integers(len(n))]; a[q] = 1; a[j] = 2
            k = c; out.append(a.copy())
        assert (a == 2).sum() == (g == 2).sum(); dr = max(dr, abs(r[a == 2].mean() - r[g == 2].mean()))
    V = np.stack(out).reshape(-1, h, w); return V[:, cb.up_idx(h)][:, :, cb.up_idx(w)].astype(np.uint8), dr
D = {}
for k, (ix, r0, c) in SETS.items():
    q = [u for u in (make(i, r0) for i in ix) if u is not None]; D[k] = np.stack([u[0] for u in q]); print(f"{k}: {len(q)}/{len(ix)}장, 평균 거리 변화 최대 {max(u[1] for u in q):.4f}")
print(f"만들기 {time.time()-t0:.0f}s"); R = {}
for a in ("K4", "S"):
    for l, s in RUN:
        m = _build_resnet18_encoder(num_classes=9).cuda(); m.load_state_dict(torch.load(path(a, l, s, "last.pt"), map_location="cuda", weights_only=True)); m.eval()
        for k, X in D.items():
            x = torch.from_numpy(X.reshape(-1, 96, 96)); o = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(x), 1024): o.append(m(wm.to_input(x[i:i+1024].cuda().float().unsqueeze(1))).argmax(1).cpu())
            p = torch.cat(o).numpy().reshape(len(X), REP, 4); c = SETS[k][2]; p = p[p[:, 0, 0] == c]; R.setdefault((k, a), []).append([[(p[:, :, f] == j).mean() for j in range(9)] for f in range(4)])
print("\n0% 에서 그 클래스로 답한 웨이퍼만, 9회 평균")
for (k, a), r in R.items():
    r = np.array(r); c = SETS[k][2]; e = r.mean(0)[3]; print(f"{k:11s} {a:2s} | 그대로 {CLASSES[c]}: 25% {r[:,1,c].mean():.3f}, 50% {r[:,2,c].mean():.3f}, 100% {r[:,3,c].mean():.3f} (회차 {r[:,3,c].min():.2f}~{r[:,3,c].max():.2f}) | 100% 뒤 답: " + ", ".join(f"{CLASSES[j]} {e[j]:.2f}" for j in np.argsort(-e)[:4]))
u = float(np.array(R[("Edge-Loc", "K4")])[:, 3, 2].mean()); vd = "접는다" if u <= .1 else "진행 후보" if u >= .3 else "경계"; print(f"\n판정: {u:.4f} {vd}  ({time.time()-t0:.0f}s)"); json.dump(dict(share=u, verdict=vd), open("debate/y21/step0_angle.json", "w"))
