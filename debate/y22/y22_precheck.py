"""y22 학습 전 검사. 실패하면 학습하지 않는다. test 행은 겹침 확인에만 쓴다 (내용은 읽지 않음).
--data L : 라벨 묶음 L 의 줄인 데이터 검사 (CPU) → y22_pc_data{L}.json    --gpu : 끔 = umm_y16, 순서·회전, 2 epoch 시험 → y22_pc_gpu.json
--merge  : 위 결과 합치기 → y22_precheck.json                             --resume : 큐 시작·재개 때 해시·인코더·라벨만 → y22_precheck_resume.json"""
import hashlib, importlib.util, json, os, sys, tempfile, time
import numpy as np, torch
C = "C:/Users/annan/wafer_cache"; WY16, WY22 = "C:/Users/annan/umm_y16", "C:/Users/annan/umm_y22"; R = f"{C}/ver3/runs/resnet18/p0.05"; D = "debate/y22/"; MODE = sys.argv[1]; res = {}; t0 = time.time(); sys.dont_write_bytecode = True
CODE = {"m6v_ft_only.py": "436c09945b8a9b010116265f505c95559ef2247c457d8fd622641f52fb1a2092", "eval_ver3_ft.py": "ad16bb8dd80452673e44c6a35f639daf6d3bcd03113a8aa75b37db687d23e2f3", "coarsen_aug.py": "e7d4fdc768cde68efb32e6560245f08471d2f9d19bc124c622dcdd917b517498"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); Nm = lambda p: os.path.normcase(os.path.normpath(p))
def chk(n_, ok, **i): res[n_] = dict(ok=bool(ok), **i); print("OK  " if ok else "FAIL", n_, json.dumps(i, default=float, ensure_ascii=False)[:700], flush=True)
def finish(f):
    res["all_ok"] = all(v["ok"] for k, v in res.items() if k != "all_ok"); json.dump(res, open(D + f, "w", encoding="utf8"), indent=1, ensure_ascii=False, default=float); print("all_ok", res["all_ok"], f"{time.time()-t0:.0f}s"); sys.exit(0 if res["all_ok"] else 1)
def load(root, tag):
    for k in [k for k in sys.modules if k in ("scripts", "sp_wnet", "wafer") or k.startswith(("scripts.", "run_spwnet", "wafer."))]: del sys.modules[k]
    sys.path[:] = [q for q in sys.path if "umm_y" not in q]; sys.path[:0] = [root, root + "/scripts"]
    sp = importlib.util.spec_from_file_location("ev_" + tag, root + "/scripts/eval_ver3_ft.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
if MODE == "--merge":
    for f in ("y22_pc_data0.json", "y22_pc_data1.json", "y22_pc_data2.json", "y22_pc_gpu.json"):
        d = json.load(open(D + f, encoding="utf8")); res.update({k: v for k, v in d.items() if k != "all_ok"}); res["part " + f] = dict(ok=d["all_ok"])
    finish("y22_precheck.json")
if MODE != "--gpu":  # 압축 맵을 RAM 에 다 올리지 않는다 (값은 같음)
    _l = np.load; np.load = lambda p, *a, **k: _l(p, mmap_mode="r") if "packed" in str(p) else _l(p, *a, **k); sys.path.insert(0, WY22)
E16 = load(WY16, "y16") if MODE == "--gpu" else None; E22 = load(WY22, "y22") if MODE == "--gpu" else None
from wafer.data import WM811K, CLASSES, unpack2bit
from scripts import coarsen_aug as CA
ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy")

if MODE == "--resume":
    man = json.load(open("runs/label_subset/inputs_manifest.json", encoding="utf8"))
    for f, h in CODE.items(): chk("code " + f, sha(f"{WY22}/scripts/{f}") == h)
    for s in range(3):
        p = f"{R}/seed{s}/k13_4_lab0_e50.pt"; h = sha(p); ref = json.load(open(f"runs/y16/K4_wc_lab0_s{s}_eval.json", encoding="utf8"))["enc_ckpt"]; chk(f"encoder K4 s{s}", h == man["encoders"][p]["sha256"] and Nm(ref) == Nm(p), sha=h[:12])
    for L in range(3):
        a = np.asarray(ds.labeled_subset(.05, L)); h = hashlib.sha256(np.sort(a).astype(np.int64).tobytes()).hexdigest(); m = man["label_idx_sha256"].get(str(L))
        chk(f"label subset {L}", len(a) == 6919 and np.isin(a, ds.train).all() and not np.intersect1d(a, np.r_[ds.val, ds.test]).size and (m is None or m["sha256"] == h) and (L or h.startswith("f0f88ca19b2f")), sha=h[:12])
    finish("y22_precheck_resume.json")

if MODE == "--data":
    L = int(sys.argv[2]); a = np.asarray(ds.labeled_subset(.05, L)); y = ds.labels[a]; dies = sh[a, 2]
    if L == 0:
        m1 = np.ones((4, 4), np.uint8); m1[0, 0] = 2; m2 = np.array([[0, 0, 0, 1], [0, 2, 0, 1], [0, 1, 1, 1], [2, 1, 1, 1]], np.uint8); m3 = np.ones((3, 5), np.uint8); m3[2, 4] = m3[0, 2] = 2
        for n, m, k, e in (("m1 4x4->2x2 any fail", m1, (2, 2), [[2, 1], [1, 1]]), ("m2 valid half rule", m2, (2, 2), [[0, 1], [2, 1]]), ("m3 3x5->2x3 uneven", m3, (2, 3), [[1, 2, 1], [1, 1, 2]])):
            g = CA.coarsen(m, *k); chk("hand " + n, np.array_equal(g, e), got=g.tolist())
    want = (dies >= 1200) & ~np.isin(y, [CLASSES.index(c) for c in CA.EXCLUDE])
    for s in range(3):
        A = CA.CoarsenAug(ds, a, sh, L, s, keep_grids=(s == 0)); non = np.nonzero(~want)[0]; eq = all(torch.equal(A.fetch(ds, a[q], q, "cpu"), ds.fetch(a[q], "cpu")) for q in np.array_split(non, 8)) and A.n_used == 0
        ov = np.intersect1d(A.wafer_idx, np.r_[ds.val, ds.test]).size; pos = np.resize(np.nonzero(want)[0], 20000); A.fetch(ds, a[pos], pos, "cpu"); st = A.stat
        chk(f"data lab{L} s{s}", np.array_equal(A.row >= 0, want) and eq and ov == 0 and abs(A.n_used / 20000 - .5) < .02, n_target=int(want.sum()), used_rate=A.n_used / 20000, overlap_val_test=ov, rejected_rate={c: round(v["rejected"] / v["made"], 3) for c, v in st.items()}, fallback={c: f"{v['fallback']}/{v['wafers']*16}" for c, v in st.items()})
        if s: continue
        K = A
    gr = lambda i: CA.down_grid(ds.fetch([i], "cpu")[0, 0].numpy().astype(np.uint8), *sh[i, :2]); F = lambda g: ((g == 2).sum() / (g > 0).sum(), CA.comp_size(g), (g > 0).sum()); med = lambda v: [round(float(q), 3) for q in np.median(np.array(v), 0)] if len(v) else None
    for c in K.stat:
        j = np.nonzero((y == CLASSES.index(c)) & (dies >= 500) & (dies < 1200))[0][:400]; t = np.nonzero(want & (y == CLASSES.index(c)))[0][:400]; q = [F(g) for u in t for g in K.grids[K.row[u]] if g is not None]
        chk(f"lab{L} {c} [fail rate, comp, dies] median", True, real_500_1199=med([F(gr(a[u])) for u in j]), coarsened=med(q), original_1200up=med([F(gr(a[u])) for u in t]), n_real=len(j), n_orig=len(t), dies_10_90=np.percentile([v[2] for v in q], [10, 90]).round().tolist())
    if L == 0:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.colors import ListedColormap
        fg, ax = plt.subplots(14, 6, figsize=(12, 28)); rg = np.random.default_rng(0)
        for k, c in enumerate(K.stat):
            for m, u in enumerate(rg.choice(np.nonzero(want & (y == CLASSES.index(c)))[0], 6, replace=False)):
                q = next((g for g in K.grids[K.row[u]] if g is not None), None)
                for r, g in enumerate((gr(a[u]), q)):
                    x = ax[2 * k + r, m]; x.axis("off")
                    if g is not None: x.imshow(g, cmap=ListedColormap(["white", "#d5dbe3", "#c00000"]), vmin=0, vmax=2, interpolation="nearest", aspect="auto"); x.set_title(f"{c} {'orig' if r == 0 else 'coarse'} {(g > 0).sum()}", fontsize=8)
        fg.tight_layout(); fg.savefig(D + "coarsen_examples.png", dpi=58)
    finish(f"y22_pc_data{L}.json")

TMP = tempfile.mkdtemp(prefix="y22_precheck_"); LAB = np.asarray(ds.labeled_subset(.05, 0)); chk("outputs absent", not any(os.path.exists(p) for p in ("runs/y22", "runs/y22_queue.log")))
for f, h in CODE.items(): chk("code " + f, sha(f"{WY22}/scripts/{f}") == h)
def run(mod, tag, det, **kw):
    rec = dict(loss=[], rng=[], pos=[]); ce, wk, BS = mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler
    def _ce(*a, **k): o = ce(*a, **k); rec["loss"].append(float(o.detach())); return o
    def _wk(x, m): rec["rng"].append(torch.cuda.get_rng_state().clone()); return wk(x, m)
    class S(BS):
        def __call__(self, n): o = super().__call__(n); rec["pos"].append(o.copy()); return o
    mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler = _ce, _wk, S; torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = det, not det
    try: o = mod.run_ver3_ft_one(name="pc_" + tag, backbone="resnet18", preset=None, enc_ckpt=f"{R}/seed0/k13_4_lab0_e50.pt", ds=ds, lab_idx=LAB, dies_val=None, dies_test=None, device=torch.device("cuda"), out_dir=f"{TMP}/{tag}", epochs=2, batch_size=256, lr=1e-3, wd=3e-4, seed=0, schedule="warmcos", no_test=True, save_extra=True, **kw)
    finally: mod.F.cross_entropy, mod.A.weak, mod.BalancedSampler = ce, wk, BS
    return dict(rec, out=o)
a, b = run(E16, "y16", True), run(E22, "off", True); W = [torch.load(r["out"]["last_path"], map_location="cpu", weights_only=True) for r in (a, b)]
chk("off == umm_y16 (56 steps, deterministic)", len(a["loss"]) == 56 and a["loss"] == b["loss"] and all(torch.equal(W[0][k], W[1][k]) for k in W[0]) and a["out"]["history"] == b["out"]["history"], first3=b["loss"][:3])
g = run(E22, "G", False, coarsen=CA.CoarsenAug(ds, LAB, sh, 0, 0)); o = g["out"]
chk("on: same order and rotation RNG as umm_y16", len(g["pos"]) == 56 and all(np.array_equal(p, q) for p, q in zip(a["pos"], g["pos"])) and all(torch.equal(p, q) for p, q in zip(a["rng"], g["rng"])))
chk("2 epoch trial G", np.isfinite(g["loss"]).all() and len(g["loss"]) == 56 and not any(k.startswith("test") for k in o) and os.path.exists(o["val_probs_path"]) and o["coarsen"]["n_used"] > 0, loss_first=g["loss"][0], loss_last=g["loss"][-1], n_used=o["coarsen"]["n_used"], n_drawn=o["coarsen"]["n_drawn"])
finish("y22_pc_gpu.json")
