"""y23 학습 전 검사 (실패하면 학습하지 않음). 전체: GPU 2 epoch 로 SA 와 y21-A 의 샘플 순서·회전 난수 비교까지 → y23_precheck.json. --resume: 해시·인코더·라벨만 → y23_precheck_resume.json. test 행은 겹침 확인에만 쓴다."""
import hashlib, importlib.util, json, os, sys, tempfile, time
import numpy as np, torch
C = "C:/Users/annan/wafer_cache"; WY = "C:/Users/annan/umm_y21"; R = f"{C}/ver3/runs/resnet18/p0.05"; RES = "--resume" in sys.argv; sys.dont_write_bytecode = True; res = {}; t0 = time.time()
CODE = {"m6v_ft_only.py": "3ca658be26d4d7f48d55d6aaeff1d2b92fb9dfe480743ac7deaa470bfbf230a8", "eval_ver3_ft.py": "a86dc10529d293392b6833f914586dd56a284b3ac02b4bf9a0b25d364f45c6cc", "shrink_aug.py": "08427c8d533ce8060be4c8105f3ac80351af32fa2e3c4ea4e845bff7cb161d6b"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); Nm = lambda p: os.path.normcase(os.path.normpath(p)); enc = lambda a, s: f"{R}/seed{s}/{'simclr_random_cut_e50' if a == 'SA' else 'k13_4_lab0_e50'}.pt"
def chk(n, ok, **i): res[n] = dict(ok=bool(ok), **i); print("OK  " if ok else "FAIL", n, json.dumps(i, default=float, ensure_ascii=False)[:400], flush=True)
def finish():
    res["all_ok"] = all(v["ok"] for v in res.values()); json.dump(res, open("debate/y23/y23_precheck%s.json" % ("_resume" if RES else ""), "w", encoding="utf8"), indent=1, ensure_ascii=False, default=float); print("all_ok", res["all_ok"], f"{time.time()-t0:.0f}s"); sys.exit(0 if res["all_ok"] else 1)
for f, h in CODE.items(): chk("code " + f, sha(f"{WY}/scripts/{f}") == h)
man = json.load(open("runs/label_subset/inputs_manifest.json", encoding="utf8"))
for s in range(3):
    p = enc("SA", s); h = sha(p); used = [json.load(open(f"runs/{'y16' if L == 0 else 'y20'}/S_wc_lab{L}_s{s}_eval.json", encoding="utf8"))["enc_ckpt"] for L in range(3)]
    chk(f"encoder S s{s} = y16·y20 S", h == man["encoders"][p]["sha256"] and all(Nm(u) == Nm(p) for u in used), sha=h[:12])
    d = [json.load(open(f"runs/y21/A_lab{L}_s{s}_eval.json", encoding="utf8")) for L in range(3)]; chk(f"y21-A s{s} 조건", all(q["sample_pow"] == .5 and not q["shrink"] and q["schedule"] == "warmcos" and q["no_test"] and Nm(q["enc_ckpt"]) == Nm(enc("KA", s)) for q in d))
sys.path[:0] = [WY, WY + "/scripts"]
from wafer.data import WM811K
from wafer.engine import BalancedSampler
ds = WM811K(C, size=96, split_seed=0); LAB = {L: np.asarray(ds.labeled_subset(.05, L)) for L in range(3)}
for L, a in LAB.items():
    h = hashlib.sha256(np.sort(a).astype(np.int64).tobytes()).hexdigest(); chk(f"label subset {L}", len(a) == 6919 and h == man["label_idx_sha256"][str(L)]["sha256"] if str(L) in man["label_idx_sha256"] else len(a) == 6919 and h.startswith("f0f88ca19b2f"), sha=h[:12], in_train=bool(np.isin(a, ds.train).all())); res[f"label subset {L}"]["ok"] &= bool(np.isin(a, ds.train).all() and not np.intersect1d(a, np.r_[ds.val, ds.test]).size)
if RES: finish()
chk("출력 없음", not any(os.path.exists(p) for p in ("runs/y23", "runs/y23_queue.log")))
sp = importlib.util.spec_from_file_location("ev", WY + "/scripts/eval_ver3_ft.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M); TMP = tempfile.mkdtemp(prefix="y23_pc_")
def run(a, L, s):
    rec = dict(pos=[], rng=[], loss=[]); ce, wk, BS = M.F.cross_entropy, M.A.weak, M.BalancedSampler
    def _ce(*x, **k): o = ce(*x, **k); rec["loss"].append(float(o.detach())); return o
    def _wk(x, m): rec["rng"].append(torch.cuda.get_rng_state().clone()); return wk(x, m)
    class S(BS):
        def __call__(self, n): o = super().__call__(n); rec["pos"].append(o.copy()); return o
    M.F.cross_entropy, M.A.weak, M.BalancedSampler = _ce, _wk, S
    try: rec["out"] = M.run_ver3_ft_one(name="pc_" + a, backbone="resnet18", preset=None, enc_ckpt=enc(a, s), ds=ds, lab_idx=LAB[L], dies_val=None, dies_test=None, device=torch.device("cuda"), out_dir=f"{TMP}/{a}{L}{s}", epochs=2, batch_size=256, lr=1e-3, wd=3e-4, seed=s, schedule="warmcos", no_test=True, save_extra=True, sample_pow=.5)
    finally: M.F.cross_entropy, M.A.weak, M.BalancedSampler = ce, wk, BS
    return rec
for L, s in ((0, 0), (1, 1), (2, 2)):  # 인코더 seed 3개와 라벨 묶음 3개를 한 번씩
    x, k = run("SA", L, s), run("KA", L, s)
    chk(f"SA 와 y21-A 순서·회전 난수 lab{L} s{s}", len(x["pos"]) == 56 and all(np.array_equal(p, q) for p, q in zip(x["pos"], k["pos"])) and all(torch.equal(p, q) for p, q in zip(x["rng"], k["rng"])) and x["loss"] != k["loss"] and np.isfinite(x["loss"]).all() and x["out"]["sample_pow"] == .5 and x["out"]["shrink"] is None and not any(q.startswith("test") for q in x["out"]))
    sm = BalancedSampler(ds.labels[LAB[L]], s, power=.5); chk(f"배치 순서 재현 lab{L} s{s}", all(np.array_equal(sm(256), p) for p in x["pos"]))
finish()
