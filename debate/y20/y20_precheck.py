"""y20 실행 전 확인. test 행은 쓰지 않는다. python -X utf8 debate/y20/y20_precheck.py (작업 디렉터리 umm)
--resume: 재개 때 입력만 다시 확인하고 출력 부재 검사는 건너뛴다. 큐가 시작할 때마다 부른다."""
import hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, "C:/Users/annan/umm_y16"); sys.dont_write_bytecode = True
from wafer.data import WM811K
R = "C:/Users/annan/wafer_cache/ver3/runs/resnet18/p0.05"; ENC = {"S": "simclr_random_cut_e50.pt", "K4": "k13_4_lab0_e50.pt"}
WANT = {1: "16e1693da310", 2: "2afd667cdad7"}
res = {}
def chk(name, ok, **i): res[name] = dict(ok=bool(ok), **i); print("OK  " if ok else "FAIL", name, i)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); N = lambda p: os.path.normcase(os.path.normpath(p))
man = json.load(open("runs/label_subset/inputs_manifest.json", encoding="utf8"))
for s in range(3):
    for a, f in ENC.items():
        p = f"{R}/seed{s}/{f}"; m = man["encoders"][p]; mt = os.path.getmtime(p); j = f"runs/y16/{a}_wc_lab0_s{s}_eval.json"
        h = sha(p); d = json.load(open(j, encoding="utf8")); lr = [e["lr_end"] for e in d["ft"]["history"]]
        chk(f"encoder {a} s{s}", h == m["sha256"] and time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mt)) == m["mtime"]
            and N(d["enc_ckpt"]) == N(p) and mt < os.path.getmtime(j) and d["seed"] == s and d["schedule"] == "warmcos" and len(lr) == 90, sha=h[:12], mtime=m["mtime"])
for f, h in (("m6v_ft_only.py", "b4efe8d4de03c221d8d5df19d69845d6b30292607a9a4587d6d14112c43b11eb"), ("eval_ver3_ft.py", "ca4b69468996031574f32e40333abd525247f36cf279bd829b7616093fa3a4bd")):
    chk("code " + f, sha("C:/Users/annan/umm_y16/scripts/" + f) == h)
ds = WM811K("C:/Users/annan/wafer_cache", size=96, split_seed=0)
for L in (1, 2):
    a = np.asarray(ds.labeled_subset(0.05, L)); h = hashlib.sha256(np.sort(a).astype(np.int64).tobytes()).hexdigest()  # 02 C1: 이전 실험 (ls_precheck.py) 과 같은 정렬 해시. FT 의 순서는 그대로
    chk(f"label subset {L}", len(a) == 6919 and h == man["label_idx_sha256"][str(L)]["sha256"] and h.startswith(WANT[L]) and not np.intersect1d(a, ds.val).size, n=len(a), sha=h[:12])
ex = [p for p in ["runs/y20", "runs/y20_queue.log"] + [f"runs/y20_{a}_lab{L}_s{s}.log" for a in ENC for L in (1, 2) for s in range(3)] if os.path.exists(p)]
if "--resume" not in sys.argv:
    chk("outputs absent", not ex, existing=ex)
res["all_ok"] = all(v["ok"] for v in res.values()); json.dump(res, open("debate/y20/y20_precheck%s.json" % ("_resume" if "--resume" in sys.argv else ""), "w", encoding="utf8"), indent=1, ensure_ascii=False)
print("all_ok", res["all_ok"]); sys.exit(not res["all_ok"])
