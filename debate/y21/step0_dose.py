"""y21 0단계: 진짜 Scratch 의 선을 조금씩 무너뜨릴 때 K4/S 점수 순서. 기준은 00_step0_criteria.md. test 는 쓰지 않는다."""
import importlib.util, json, sys, time
import numpy as np, torch
from scipy.ndimage import label
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from wafer import models as wm
from wafer.data import WM811K
from scripts.run_wafer_recl import _build_resnet18_encoder
sp = importlib.util.spec_from_file_location("cb", "C:/Users/annan/umm_cleanbg/scripts/clean_bg.py"); cb = importlib.util.module_from_spec(sp); sp.loader.exec_module(cb)
C = "C:/Users/annan/wafer_cache"; SC, NO = 6, 8; REP, FR = 8, (0., .25, .5, 1.); dev = "cuda"; t0 = time.time()
ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); rng = np.random.default_rng(0)

def comp(f):
    lb, n = label(f, np.ones((3, 3)))
    if not n: return None
    k = np.bincount(lb.ravel())[1:].argmax() + 1; p = np.argwhere(lb == k)
    if len(p) < 6: return None
    e = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p.T.astype(float))), 0)); return p if e[1] >= 3 * max(e[0], 1e-6) else None

def move(g, pts):
    g = g.copy(); h, w = g.shape
    for r, c in pts:
        a, b = np.mgrid[max(r-4, 0):min(r+5, h), max(c-4, 0):min(c+5, w)]; ok = (g[a, b] == 1) & (np.maximum(abs(a-r), abs(b-c)) >= 2)
        q = np.argwhere(ok) + (a[0, 0], b[0, 0]) if ok.any() else np.argwhere(g == 1)
        if len(q): i, j = q[rng.integers(len(q))]; g[i, j] = 2; g[r, c] = 1
    return g

def build(idx):
    X, keep, nm = [], [], []
    for i in idx:
        h, w = (int(v) for v in sh[i, :2])
        if h > 96 or w > 96: continue
        x = ds.fetch([i], "cpu")[0, 0]; g = cb.to_grid(x, h, w).numpy().astype(np.int64); p = comp(g == 2)
        if p is None: continue
        assert torch.equal(cb.from_grid(torch.from_numpy(g), h, w).float(), x); out = {tuple(v) for v in p}
        o = np.array([v for v in np.argwhere(g == 2) if tuple(v) not in out]).reshape(-1, 2); V = []
        for _ in range(REP):
            P, O = rng.permutation(p), rng.permutation(o)
            for S in (P, O):
                for f in FR: V.append(move(g, S[:int(round(f * len(p)))]))
        for v in V: assert (v == 2).sum() == (g == 2).sum() and ((v > 0) == (g > 0)).all()
        r, c = cb.up_idx(h), cb.up_idx(w); X.append(np.stack(V)[:, r][:, :, c].astype(np.uint8)); keep.append(i); nm.append(len(p))
    return np.stack(X), np.array(keep), np.array(nm)

def score(m, X):
    x = torch.from_numpy(X.reshape(-1, 96, 96)); o = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(x), 512): o.append(m(wm.to_input(x[i:i+512].to(dev).float().unsqueeze(1))).float().cpu())
    o = torch.cat(o).numpy(); return (o[:, SC] - o[:, NO]).reshape(len(X), REP, 2, len(FR)), o.argmax(1).reshape(len(X), REP, 2, len(FR))

lab5 = ds.labeled_subset(.05, 0); tr = ds.train[ds.labels[ds.train] == SC]; tr = np.setdiff1d(tr, lab5); va = ds.val; sets = {"train_scratch": tr, "val_scratch": va[ds.labels[va] == SC]}
fp = []
for s in range(3):
    z = np.load(f"runs/y16/ver3ft_resnet18_K4_wc_lab0_s{s}_valprobs.npz"); fp.append(z["val_idx"][(z["last"].argmax(1) == SC) & (ds.labels[z["val_idx"]] == NO)])
sets["val_none_fp"] = np.unique(np.concatenate(fp)); assert not any(np.intersect1d(v, ds.test).size for v in sets.values())
D = {k: build(v) for k, v in sets.items()}
for k, (X, i, n) in D.items(): print(f"{k}: 전체 {len(sets[k])} 대상 {len(i)} 덩어리 칩 중앙값 {np.median(n):.0f}")
print(f"만들기 {time.time()-t0:.0f}s\n"); R = {}
for a in ("K4", "S"):
    for s in range(3):
        m = _build_resnet18_encoder(num_classes=9).to(dev); m.load_state_dict(torch.load(f"runs/y16/ver3ft_resnet18_{a}_wc_lab0_s{s}_last.pt", map_location=dev, weights_only=True)); m.eval()
        for k, (X, _, _) in D.items():
            z, pr = score(m, X); acc = (z[..., :-1] > z[..., 1:]).mean((0, 1)); mg = np.median(z, (0, 1)); ps = (pr == SC).mean((0, 1)); R[f"{a}_s{s}_{k}"] = dict(order=acc.tolist(), median=mg.tolist(), pred_scratch=ps.tolist())
for k in D:
    for a in ("K4", "S"):
        for j, nm in enumerate(("선", "대조")):
            g = lambda q: np.array([R[f"{a}_s{s}_{k}"][q][j] for s in range(3)]); o = g("order")
            print(f"{k:13s} {a:2s} {nm} | 0>25 25>50 50>100: {o.mean(0).round(3)} (seed별 0>25 {o[:,0].round(3)}, 25>50 {o[:,1].round(3)}) | 점수 중앙값 {g('median').mean(0).round(2)} | Scratch 예측 {g('pred_scratch').mean(0).round(3)}")
o = np.mean([R[f"K4_s{s}_train_scratch"]["order"][0] for s in range(3)], 0); v = "접는다" if (o >= .9).all() else "진행 후보" if min(o[:2]) < .8 else "경계"
print("\n판정:", o.round(4), v); json.dump(dict(R=R, order=o.tolist(), verdict=v), open("debate/y21/step0_dose.json", "w"), indent=1); print(f"{time.time()-t0:.0f}s")
