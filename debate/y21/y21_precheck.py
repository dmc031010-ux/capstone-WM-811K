"""y21 학습 전 검사. 실패하면 학습하지 않는다. test 행은 겹침 확인에만 쓴다 (내용은 읽지 않음).
python -X utf8 debate/y21/y21_precheck.py            전체 검사 (GPU 포함) → y21_precheck.json, shrink_examples.png
python -X utf8 debate/y21/y21_precheck.py --resume   큐 시작·재개 때: 해시·인코더·라벨만 → y21_precheck_resume.json"""
import hashlib, importlib.util, json, os, sys, tempfile, time
import numpy as np, torch
C = "C:/Users/annan/wafer_cache"; WY16, WY21 = "C:/Users/annan/umm_y16", "C:/Users/annan/umm_y21"; R = f"{C}/ver3/runs/resnet18/p0.05"; RES = "--resume" in sys.argv
sys.dont_write_bytecode = True; TMP = tempfile.mkdtemp(prefix="y21_precheck_"); res = {}; t0 = time.time(); dev = "cuda"
CODE = {"m6v_ft_only.py": "3ca658be26d4d7f48d55d6aaeff1d2b92fb9dfe480743ac7deaa470bfbf230a8", "eval_ver3_ft.py": "a86dc10529d293392b6833f914586dd56a284b3ac02b4bf9a0b25d364f45c6cc", "shrink_aug.py": "08427c8d533ce8060be4c8105f3ac80351af32fa2e3c4ea4e845bff7cb161d6b"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); Nm = lambda p: os.path.normcase(os.path.normpath(p))
def chk(n, ok, **i): res[n] = dict(ok=bool(ok), **i); print("OK  " if ok else "FAIL", n, json.dumps(i, default=float, ensure_ascii=False)[:600], flush=True)
def finish():
    res["all_ok"] = all(v["ok"] for v in res.values()); json.dump(res, open("debate/y21/y21_precheck%s.json" % ("_resume" if RES else ""), "w", encoding="utf8"), indent=1, ensure_ascii=False, default=float)
    print("all_ok", res["all_ok"], f"{time.time()-t0:.0f}s"); sys.exit(0 if res["all_ok"] else 1)
def load(root, tag):
    for k in [k for k in sys.modules if k in ("scripts", "sp_wnet", "wafer") or k.startswith(("scripts.", "run_spwnet", "wafer."))]: del sys.modules[k]
    sys.path[:] = [q for q in sys.path if "umm_y" not in q]; sys.path[:0] = [root, root + "/scripts"]
    sp = importlib.util.spec_from_file_location("ev_" + tag, root + "/scripts/eval_ver3_ft.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

for f, h in CODE.items(): chk("code " + f, sha(f"{WY21}/scripts/{f}") == h)
man = json.load(open("runs/label_subset/inputs_manifest.json", encoding="utf8"))
for s in range(3):
    p = f"{R}/seed{s}/k13_4_lab0_e50.pt"; ref = json.load(open(f"runs/y16/K4_wc_lab0_s{s}_eval.json", encoding="utf8"))["enc_ckpt"]; h = sha(p)
    chk(f"encoder K4 s{s}", h == man["encoders"][p]["sha256"] and Nm(ref) == Nm(p), sha=h[:12])
E16 = None if RES else load(WY16, "y16"); E21 = load(WY21, "y21")
from wafer.data import WM811K, CLASSES, unpack2bit
from wafer.engine import BalancedSampler
from scripts import shrink_aug as SA
ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); LAB = {L: np.asarray(ds.labeled_subset(.05, L)) for L in range(3)}
for L, a in LAB.items():
    ok = len(a) == 6919 and not np.intersect1d(a, ds.val).size and not np.intersect1d(a, ds.test).size and np.isin(a, ds.train).all()
    h = hashlib.sha256(np.sort(a).astype(np.int64).tobytes()).hexdigest()
    if str(L) in man["label_idx_sha256"]: ok &= h == man["label_idx_sha256"][str(L)]["sha256"]
    chk(f"label subset {L}", ok, sha=h[:12])
if RES: finish()
chk("outputs absent", not any(os.path.exists(p) for p in ("runs/y21", "runs/y21_queue.log")))

# A 배치 구성
y0 = ds.labels[LAB[0]]; cnt = np.bincount(y0, minlength=9); exp = 256 * cnt ** .5 / (cnt ** .5).sum(); sm = BalancedSampler(y0, 0, power=.5); got = np.bincount(y0[np.concatenate([sm(256) for _ in range(2520)])], minlength=9) / 2520
chk("A batch composition", abs(got[8] - 126) < 2 and abs(got[6] - 11) < 1 and abs(got[7] - 4) < 1 and np.abs(got - exp).max() < 1, per_batch={c: round(v, 1) for c, v in zip(CLASSES, got)})

# B 줄인 데이터: 9 조합 모두
from scipy.ndimage import label as cc
big = lambda g: len(SA.largest(g)); T = [CLASSES.index(c) for c in SA.TARGETS]; tab = {}; keep0 = None
for L in range(3):
    for s in range(3):
        a = LAB[L]; y = ds.labels[a]; A_ = SA.ShrinkAug(ds, a, sh, L, s); keep0 = keep0 or A_; bad = dict(valid=0, outside=0, more=0, tiny=0); sz = {c: ([], []) for c in SA.TARGETS}; un = 0
        for j in np.nonzero(A_.row >= 0)[0]:
            i = a[j]; H, W = sh[i, :2]; g = SA.down_grid(ds.fetch([i], "cpu")[0, 0].numpy().astype(np.uint8), H, W); p = SA.largest(g); m = np.zeros(g.shape, bool); m[p[:, 0], p[:, 1]] = True; o, n = sz[CLASSES[y[j]]]; o.append(len(p))
            for v in unpack2bit(torch.from_numpy(A_.var[A_.row[j]]))[:, 0].numpy().astype(np.uint8):
                q = SA.down_grid(v, H, W); d = q != g; bad["valid"] += int(((q > 0) != (g > 0)).any()); bad["outside"] += int((d & ~m).any()); bad["more"] += int((q == 2).sum() > (g == 2).sum()); bad["tiny"] += int((q[m] == 2).sum() < 8); un += int(not d.any()); n.append(big(q))
        sel = A_.row >= 0; nt = np.nonzero(~np.isin(y, T))[0]; B_ = SA.ShrinkAug(ds, a, sh, L, s); same = np.array_equal(A_.var, B_.var); pos = nt[:512]; eq = torch.equal(B_.fetch(ds, a[pos], pos, "cpu"), ds.fetch(a[pos], "cpu")) and B_.n_used == 0
        ov = np.intersect1d(A_.wafer_idx, np.r_[ds.val, ds.test]).size
        chk(f"B data lab{L} s{s}", not any(bad.values()) and np.isin(y[sel], T).all() and eq and same and ov == 0, bad=bad, n_shrink=int(sel.sum()), too_small=A_.kept_original, unchanged_variants=un, overlap_val_test=ov)
        if s == 0: tab[L] = {c: dict(orig=np.percentile(o, [10, 25, 50, 75, 90]).tolist(), shrunk=np.percentile(n, [10, 25, 50, 75, 90]).tolist()) for c, (o, n) in sz.items()}
chk("largest component size (10/25/50/75/90%)", True, **{f"lab{L} {c}": v for L in tab for c, v in tab[L].items()})
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import ListedColormap
f, ax = plt.subplots(8, 6, figsize=(13, 17.5)); rg = np.random.default_rng(0)
for k, c in enumerate(SA.TARGETS):
    for m, j in enumerate(rg.choice(np.nonzero((keep0.row >= 0) & (y0 == CLASSES.index(c)))[0], 6, replace=False)):
        for r, x in enumerate((ds.fetch([LAB[0][j]], "cpu")[0, 0].numpy(), unpack2bit(torch.from_numpy(keep0.var[keep0.row[j]][[0]]))[0, 0].numpy())):
            u = ax[2 * k + r, m]; H, W = sh[LAB[0][j], :2]; u.imshow(SA.down_grid(x, H, W), cmap=ListedColormap(["white", "#d5dbe3", "#c00000"]), vmin=0, vmax=2, interpolation="nearest", aspect="auto"); u.axis("off"); u.set_title(f"{c} {'orig' if r == 0 else 'shrunk'} {big(SA.down_grid(x, H, W))}", fontsize=9)
f.tight_layout(); f.savefig("debate/y21/shrink_examples.png", dpi=65)

# GPU: 끔 == umm_y16, A 와 B 순서·회전, 2 epoch 시험
def run(mod, tag, det, **kw):
    rec = dict(loss=[], rng=[], pos=[]); ce, wk, BS = mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler
    def _ce(*a, **k): o = ce(*a, **k); rec["loss"].append(float(o.detach())); return o
    def _wk(x, m): rec["rng"].append(torch.cuda.get_rng_state().clone()); return wk(x, m)
    class S(BS):
        def __call__(self, n): o = super().__call__(n); rec["pos"].append(o.copy()); return o
    mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler = _ce, _wk, S; torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det, not det
    try: o = mod.run_ver3_ft_one(name="pc_" + tag, backbone="resnet18", preset=None, enc_ckpt=f"{R}/seed0/k13_4_lab0_e50.pt", ds=ds, lab_idx=LAB[0], dies_val=None, dies_test=None, device=torch.device(dev), out_dir=f"{TMP}/{tag}", epochs=2, batch_size=256, lr=1e-3, wd=3e-4, seed=0, schedule="warmcos", no_test=True, save_extra=True, **kw)
    finally: mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler = ce, wk, BS
    return dict(rec, out=o)
a, b = run(E16, "y16", True), run(E21, "off", True); W = [torch.load(r["out"]["last_path"], map_location="cpu", weights_only=True) for r in (a, b)]
chk("off == umm_y16 (56 steps, deterministic)", len(a["loss"]) == 56 and a["loss"] == b["loss"] and all(torch.equal(W[0][k], W[1][k]) for k in W[0]) and a["out"]["history"] == b["out"]["history"], first3=b["loss"][:3])
A1 = run(E21, "A", False, sample_pow=.5); SB = SA.ShrinkAug(ds, LAB[0], sh, 0, 0); B1 = run(E21, "B", False, sample_pow=.5, shrink=SB)
chk("A, B same order and rotation RNG", all(np.array_equal(p, q) for p, q in zip(A1["pos"], B1["pos"])) and len(A1["pos"]) == 56 and all(torch.equal(p, q) for p, q in zip(A1["rng"], B1["rng"])))
for n, r in (("A", A1), ("B", B1)):
    o = r["out"]; chk(f"2 epoch trial {n}", np.isfinite(r["loss"]).all() and len(r["loss"]) == 56 and not any(k.startswith("test") for k in o) and os.path.exists(o["val_probs_path"]) and o["sample_pow"] == .5, loss_first=r["loss"][0], loss_last=r["loss"][-1], shrink=o["shrink"])
finish()
