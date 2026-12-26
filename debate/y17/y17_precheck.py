"""y17 학습 전 검사 (01 + 03). 실패하면 학습하지 않음. test 웨이퍼 입력·die 수·예측·지표는 읽지 않음.
1. 코드 해시 4개, umm_y14 git 상태·diff = y14 패치
2. z 재현: seed 0 부분집합·섞기 seed 0 으로 compute_z 재계산 (메모리만) → 기존 z_seed0_subset.npz 와 비교 (03 C4)
3. 입력: seed 1·2 부분집합 (100k, 중복 없음, 모두 unlabeled), die 파일, K4 warmcos JSON 메타·history
4. 출력 부재
python -X utf8 debate/y17/y17_precheck.py  (작업 디렉터리 umm)"""
import hashlib, json, os, subprocess, sys, time
import numpy as np, torch

U = "C:/Users/annan/OneDrive/바탕 화면/umm"; C = "C:/Users/annan/wafer_cache"; R = f"{C}/ver3/runs/resnet18/p0.05"
WY14, WY16, WCB = "C:/Users/annan/umm_y14", "C:/Users/annan/umm_y16", "C:/Users/annan/umm_cleanbg"
sys.path.insert(0, WCB); sys.path.insert(0, f"{WCB}/scripts")
import clean_bg as CB  # noqa: E402
from wafer.data import WM811K  # noqa: E402

res, ok = {}, True
def chk(name, cond, **info):
    global ok
    res[name] = dict(ok=bool(cond), **info); ok &= bool(cond); print(("OK  " if cond else "FAIL"), name, info, flush=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
N = lambda v: os.path.normcase(os.path.normpath(v))

# 1. 코드
H = {f"{WY14}/scripts/run_k13_ssl.py": "b4d712a6991ef1643dab165abae8ce44feb12bb19421c34df210e35229d6f976",
     f"{WY16}/scripts/m6v_ft_only.py": "b4efe8d4de03c221d8d5df19d69845d6b30292607a9a4587d6d14112c43b11eb",
     f"{WY16}/scripts/eval_ver3_ft.py": "ca4b69468996031574f32e40333abd525247f36cf279bd829b7616093fa3a4bd",
     f"{WCB}/scripts/clean_bg.py": "9250797ac817b2a7f75b98ec4eb97ca50fa94f719873dea778fe513968a7b40d"}
for p, h in H.items():
    chk(f"hash {os.path.basename(p)}", sha(p) == h, path=p, sha=sha(p)[:12])
st = subprocess.run(["git", "-C", WY14, "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
chk("umm_y14 status", st == [" M scripts/run_k13_ssl.py"], status=st)
cur = subprocess.run(["git", "-C", WY14, "diff"], capture_output=True, text=True, encoding="utf-8").stdout
ref = open(f"{U}/debate/y14/y14_code_vs_b5fe8ef.patch", encoding="utf-8").read()
strip = lambda s: [l.rstrip("\r") for l in s.splitlines() if not l.startswith("index ")]
chk("umm_y14 diff == y14 patch", strip(cur) == strip(ref))

# 2. z 재현
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ds = WM811K(C, size=96, split_seed=0)
shapes = np.load(f"{C}/wm811k_shapes_dies.npy")
sub0 = np.load(f"{R}/seed0/ssl_subset_random.npy")
t = time.time(); r = CB.compute_z(ds, sub0, shapes, dev, seed=0); tz = time.time() - t
old = np.load(f"{C}/ver3/clean_bg/z_seed0_subset.npz")
for k in ("idx", "h", "w", "big", "eligible", "nfail"):
    chk(f"z repro {k}", np.array_equal(r[k], old[k]), n_diff=int((np.asarray(r[k]) != old[k]).sum()))
zn, on = np.isnan(r["z"]), np.isnan(old["z"]); fin = ~zn & ~on
chk("z repro nan pos", np.array_equal(zn, on), n_nan=int(on.sum()))
chk("z repro finite", fin.any() and np.array_equal(r["z"][fin], old["z"][fin]), max_abs=float(np.abs(r["z"][fin] - old["z"][fin]).max()))
mk = lambda z: np.nan_to_num(z, nan=-np.inf) > 3.0
chk("z repro excl mask", np.array_equal(mk(r["z"]), mk(old["z"])), n_excl=int(mk(old["z"]).sum()), sec=round(tz, 1))

# 3. 입력
unl = set(np.asarray(ds.unlabeled).tolist())
for s in (1, 2):
    sp = f"{R}/seed{s}/ssl_subset_random.npy"; sb = np.load(sp)
    chk(f"subset s{s}", len(sb) == 100000 and len(np.unique(sb)) == 100000 and all(int(i) in unl for i in sb),
        n=len(sb), overlap_s0=int(len(np.intersect1d(sb, sub0))))
    k = json.load(open(f"{U}/runs/y16/K4_wc_lab0_s{s}_eval.json", encoding="utf-8")); f = k["ft"]
    chk(f"K4 wc s{s} json", k["seed"] == s and k["label_seed"] == 0 and k["n_labeled"] == 6919 and k["schedule"] == "warmcos"
        and k["no_test"] and [h["epoch"] for h in f["history"]] == list(range(1, 91)) and N(k["enc_ckpt"]) == N(f"{R}/seed{s}/k13_4_lab0_e50.pt"),
        late=float(np.mean([h["val_macro_f1"] for h in f["history"][60:90]])))
    chk(f"enc K4 s{s} exists", os.path.exists(f"{R}/seed{s}/k13_4_lab0_e50.pt"))

# 4. 출력 부재
outs = [f"{U}/runs/y17"]
for s in (1, 2):
    outs += [f"{C}/ver3/clean_bg/z_seed{s}_subset.npz", f"{R}/seed{s}/y14_diesep_lab0_e50.pt", f"{R}/seed{s}/y14_diesep_lab0_e50.pt.ckpt",
             f"{U}/runs/resnet18/p0.05/seed{s}/k13.4_ssl50_ft30_y14_diesep_lab0"]
    outs += [f"{U}/runs/y17_{x}_s{s}.log" for x in ("z", "ssl", "ft")]
outs.append(f"{U}/runs/y17_queue.log")
ex = [p for p in outs if os.path.exists(p)]
chk("outputs absent", not ex, existing=ex)

res["all_ok"] = bool(ok)
json.dump(res, open(f"{U}/debate/y17/y17_precheck.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("all_ok", ok)
