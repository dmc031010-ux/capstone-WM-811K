"""y18 학습 전 검사 (지시문 + 01). 실패하면 학습하지 않는다. test 행은 쓰지 않는다.
python -X utf8 debate/y18/y18_precheck.py  (작업 디렉터리 umm) → debate/y18/y18_precheck.json
0) 숫자 파일: runs/y18/sig7_lab0_p0.05.npz 가 없으면 y18_sig.py 로 만든다 (라벨 5% + val 만).
1) 숫자: 유한, 손으로 만든 작은 맵 3개 (덩어리·비율은 손 계산, 뚜렷함은 창별 직접 반복문), 격자 되돌리기, 웨이퍼 순서 (무작위 30장 하나씩 다시 계산),
   val 부분이 sig.py 가 저장한 sig.npy 와 같음, dies 와 격자 유효 칩 수 비교 (보고).
2) 옵션 끔 = umm_y16: 결정적 cuDNN, K4 s0 인코더, warmcos 2 epoch (56 step) 손실 전부·best 가중치 비교.
3) 옵션 켬: 첫 forward 출력 (첫 step logits) 이 끔과 같음, 샘플러 생성 시점의 CPU·CUDA 난수 상태가 끔과 같음 (MLP 초기화가 난수 순서를 안 바꿈).
4) 2 epoch 시험 (cudnn.benchmark, 실제 설정): 켬 A 열, NaN 없음, 파일 저장, test 필드 없음. B 열 (3,6) 표 만들기 확인.
"""
import importlib.util, json, os, subprocess, sys, tempfile
import numpy as np
import torch

U = "C:/Users/annan/OneDrive/바탕 화면/umm"; C = "C:/Users/annan/wafer_cache"
WY16, WY18 = "C:/Users/annan/umm_y16", "C:/Users/annan/umm_y18"
ENC = f"{C}/ver3/runs/resnet18/p0.05/seed0/k13_4_lab0_e50.pt"
SIGF = f"{U}/runs/y18/sig7_lab0_p0.05.npz"; SIGNPY = "C:/Users/annan/AppData/Local/Temp/err_an/sig.npy"
OUT = os.path.dirname(os.path.abspath(__file__)); TMP = tempfile.mkdtemp(prefix="y18_precheck_")
res = {}


def chk(name, ok, **info):
    res[name] = dict(ok=bool(ok), **info); print(("OK  " if ok else "FAIL"), name, json.dumps(info, default=float, ensure_ascii=False)[:400], flush=True)


# 0) 숫자 파일
if not os.path.exists(SIGF):
    r = subprocess.run([sys.executable, "-X", "utf8", f"{OUT}/y18_sig.py", "--out", SIGF], capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip(), r.stderr.strip()[-500:]); assert r.returncode == 0
spec = importlib.util.spec_from_file_location("y18_sig", f"{OUT}/y18_sig.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

# 1) 숫자
z = np.load(SIGF); idx, Fz = z["idx"], z["F"]; nl, nv = int(z["n_lab"]), int(z["n_val"])
chk("sig finite", np.isfinite(Fz).all(), shape=list(Fz.shape), n_lab=nl, n_val=nv)


def brute_sig(x):
    f = x > 1.5; v = x > .5; p = (f.sum() + 1) / (v.sum() + 2); H, W = x.shape; best = 0.0
    for w in (3, 5, 7):
        h = w // 2
        for i in range(H):
            for j in range(W):
                a = f[max(0, i - h):i + h + 1, max(0, j - h):j + h + 1].sum(); n = v[max(0, i - h):i + h + 1, max(0, j - h):j + h + 1].sum()
                best = max(best, (a - n * p) / np.sqrt(n * p * (1 - p) + .5))
    return best


L = np.log; maps = []
m1 = np.ones((5, 5), int); m1[0, 0] = m1[1, 1] = m1[4, 4] = 2
maps.append(("m1 대각 2칩 + 외딴 1칩", m1, 25, [L(3), L(2), L(3), L(4 / 27), 2 / 3, None, L(25)]))
m2 = np.ones((4, 4), int)
maps.append(("m2 불량 없음", m2, 16, [0, 0, 0, L(1 / 18), 0, 0.0, L(16)]))
m3 = np.ones((6, 6), int); m3[0, 0] = m3[0, 5] = m3[5, 0] = m3[5, 5] = 0; m3[2, 1:5] = 2; m3[4, 1] = m3[4, 4] = 2
maps.append(("m3 모서리 밖 + 4칩 선 + 외딴 2칩", m3, 32, [L(5), L(2), L(5), L(7 / 34), 4 / 6, None, L(32)]))
for nm, g, D, exp in maps:
    got = S.sig7_grid(g, D); exp = [brute_sig(g) if e is None and i == 5 else e for i, e in enumerate(exp)]
    d = max(abs(a - b) for a, b in zip(got, exp))
    chk(f"hand {nm}", d < 1e-9, got=[round(float(v), 6) for v in got], max_abs_diff=d)
g = np.random.default_rng(0).integers(0, 3, (7, 5)); up = g[np.ix_(((np.arange(96) + .5) * 7 / 96).astype(int), ((np.arange(96) + .5) * 5 / 96).astype(int))]
chk("down_grid restores 7x5", np.array_equal(S.down_grid(up, 7, 5), g))

sys.path.insert(0, WY18); sys.dont_write_bytecode = True
from wafer.data import WM811K
ds = WM811K(C, size=96, split_seed=0); lab = ds.labeled_subset(0.05, 0); val = np.asarray(ds.val)
chk("sig idx = lab + val", np.array_equal(idx, np.concatenate([lab, val])) and nl == len(lab) and nv == len(val)
    and len(np.intersect1d(idx, np.asarray(ds.test))) == 0, n=len(idx))
shapes = np.load(C + "/wm811k_shapes_dies.npy").astype(int)
pick = np.random.default_rng(1).choice(len(idx), 30, replace=False); dmax = 0.0
for r_ in pick:
    i = idx[r_]; x = ds.fetch(np.array([i]), "cpu").numpy()[0, 0]; H, W, D = shapes[i]
    dmax = max(dmax, float(np.abs(np.array(S.sig7_grid(S.down_grid(x, H, W), D)) - Fz[r_]).max()))
chk("order: 30 wafers recomputed one by one", dmax == 0.0, max_abs_diff=dmax)
if os.path.exists(SIGNPY):
    ref = np.load(SIGNPY); dv = float(np.abs(ref - Fz[nl:]).max()) if ref.shape == Fz[nl:].shape else None
    chk("val part == sig.py sig.npy", dv is not None and dv < 1e-12, max_abs_diff=dv)
pk = np.random.default_rng(2).choice(len(idx), 2000, replace=False); same = 0; small = 0; rel = []
for r_ in pk:
    i = idx[r_]; H, W, D = shapes[i]
    if max(H, W) > 96: continue
    small += 1; x = S.down_grid(ds.fetch(np.array([i]), "cpu").numpy()[0, 0], H, W); n = int((x > .5).sum())
    same += int(n == D); rel.append(abs(n - D) / D)
res["dies_vs_grid_valid"] = dict(ok=True, n_small=small, n_equal=same, rel_diff_median=float(np.median(rel)), rel_diff_max=float(np.max(rel)),
                                 n_big_gt96=int((np.maximum(shapes[idx, 0], shapes[idx, 1]) > 96).sum()))
print("info dies_vs_grid_valid", res["dies_vs_grid_valid"])
chk("feature ranges (lab+val)", True, min=[round(float(v), 4) for v in Fz.min(0)], max=[round(float(v), 4) for v in Fz.max(0)])

# 2–4) GPU
dev = torch.device("cuda")


def load(root, tag):
    for k in [k for k in list(sys.modules) if k in ("scripts", "sp_wnet", "wafer") or k.startswith(("scripts.", "run_spwnet", "wafer."))]:
        del sys.modules[k]
    sys.path[:] = [q for q in sys.path if "umm_y16" not in q and "umm_y18" not in q]
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    mods = []
    for f in ("eval_ver3_ft", "m6v_ft_only"):
        sp = importlib.util.spec_from_file_location(f"{f}_{tag}", os.path.join(root, "scripts", f + ".py")); m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m); mods.append(m)
    from wafer.data import WM811K as W
    return mods[0], mods[1], W


REC = dict(losses=[], first_logits=None, rng=None)


def run(mod, W, tag, deterministic, **kw):
    ds_ = W(C, size=96, split_seed=0); lab_ = ds_.labeled_subset(0.05, 0)
    _ce = mod.F.cross_entropy; _BS = mod.BalancedSampler
    REC.update(losses=[], first_logits=None, rng=None)

    def ce(logits, y, *a, **k):
        if REC["first_logits"] is None: REC["first_logits"] = logits.detach().clone()
        out = _ce(logits, y, *a, **k); REC["losses"].append(float(out.detach())); return out

    def bs(*a, **k):
        REC["rng"] = (torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()); return _BS(*a, **k)

    mod.F.cross_entropy = ce; mod.BalancedSampler = bs
    torch.backends.cudnn.deterministic = deterministic; torch.backends.cudnn.benchmark = not deterministic
    sig = kw.pop("sig_cols", None)
    if sig is not None:
        kw["sig"], _ = M6.build_sig(SIGF, sig, 32, ds_, lab_, 0)
    try:
        out = mod.run_ver3_ft_one(name=f"pc_{tag}", backbone="resnet18", preset=None, enc_ckpt=ENC, ds=ds_, lab_idx=lab_, dies_val=None,
                                  dies_test=None, device=dev, out_dir=os.path.join(TMP, tag), epochs=2, batch_size=256, lr=1e-3, wd=3e-4,
                                  seed=0, schedule="warmcos", no_test=True, **kw)
    finally:
        mod.F.cross_entropy = _ce; mod.BalancedSampler = _BS
    return dict(REC, out=out, losses=list(REC["losses"]))


E16, _, W16 = load(WY16, "y16"); r16 = run(E16, W16, "y16", True)
E18, M6, W18 = load(WY18, "y18"); r18 = run(E18, W18, "y18off", True)
sd = lambda t: torch.load(os.path.join(TMP, t, f"ver3ft_pc_{t}_s0_best.pt"), map_location="cpu", weights_only=True)
a, b = sd("y16"), sd("y18off")
dl = max(abs(x - y) for x, y in zip(r16["losses"], r18["losses"])); dw = max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
chk("off == umm_y16 (56 step loss, best weights)", len(r16["losses"]) == len(r18["losses"]) == 56 and dl == 0.0 and dw == 0.0
    and r16["out"]["history"] == r18["out"]["history"], n=len(r18["losses"]), first30_max=max(abs(x - y) for x, y in zip(r16["losses"][:30], r18["losses"][:30])),
    all_max=dl, weights_max=dw, loss_first3=r18["losses"][:3])
rA = run(E18, W18, "y18onA", True, sig_cols="0,1,2,3,4,5,6")
chk("on: first forward logits == off", torch.equal(rA["first_logits"], r18["first_logits"]) and rA["losses"][0] == r18["losses"][0],
    loss0_on=rA["losses"][0], loss0_off=r18["losses"][0], loss1_on=rA["losses"][1], loss1_off=r18["losses"][1])
chk("on: RNG state at sampler == off", torch.equal(rA["rng"][0], r18["rng"][0]) and torch.equal(rA["rng"][1], r18["rng"][1]))
chk("on: MLP params 9x... ", rA["out"]["sig"]["mlp_params"] == 7 * 32 + 32 + 32 * 9 + 9, sig=rA["out"]["sig"]) if "sig" in rA["out"] else \
    chk("on: sig meta present", False)
rT = run(E18, W18, "y18trial", False, sig_cols="0,1,2,3,4,5,6", save_extra=True); o = rT["out"]
files = [o.get("last_path"), o.get("val_probs_path"), o["last_path"].replace("_last.pt", "_last_sigmlp.pt"),
         os.path.join(TMP, "y18trial", "ver3ft_pc_y18trial_s0_best_sigmlp.pt")]
chk("2 epoch trial (A, benchmark)", np.isfinite(rT["losses"]).all() and len(rT["losses"]) == 56 and all(os.path.exists(f) for f in files)
    and not any(k.startswith("test") for k in o) and len(o["history"]) == 2, loss_first=rT["losses"][0], loss_last=rT["losses"][-1],
    val_macro=[h["val_macro_f1"] for h in o["history"]], lr_end=[h["lr_end"] for h in o["history"]])
# 02 C3: B = 7입력, 정규화 뒤 3·6 이외 열을 0 으로 고정. A 와 입력 차원·초기화 seed 가 같다.
sA, mA = M6.build_sig(SIGF, "0,1,2,3,4,5,6", 32, ds, lab, 0)
sB, mB = M6.build_sig(SIGF, "0,1,2,3,4,5,6", 32, ds, lab, 0, "0,1,2,4,5")
tA, tB = sA["table"], sB["table"]
chk("B table (7 cols, 0,1,2,4,5 zeroed)", tB.shape == tA.shape and np.isfinite(tB).all() and (tB[:, [0, 1, 2, 4, 5]] == 0).all()
    and np.array_equal(tB[:, [3, 6]], tA[:, [3, 6]]) and sB["init_seed"] == sA["init_seed"] and mB["sig_zero_cols"] == [0, 1, 2, 4, 5],
    mean36=[mB["sig_mean"][3], mB["sig_mean"][6]], std36=[mB["sig_std"][3], mB["sig_std"][6]])

gs = sorted(l for l in subprocess.run(["git", "-C", WY18, "status", "--short"], capture_output=True, text=True).stdout.split("\n") if l.strip())
chk("umm_y18 status", gs == [" M scripts/eval_ver3_ft.py", "?? scripts/m6v_ft_only.py"], lines=gs)
res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict) and "ok" in v)
json.dump(res, open(f"{OUT}/y18_precheck.json", "w", encoding="utf8"), indent=1, ensure_ascii=False, default=float)
print("all_ok", res["all_ok"]); sys.exit(0 if res["all_ok"] else 1)
