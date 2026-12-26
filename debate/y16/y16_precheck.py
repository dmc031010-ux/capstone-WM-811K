"""y16 학습 전 검사. GPU 사용. test 는 계산하지 않는다.

python -X utf8 debate/y16/y16_precheck.py → debate/y16/y16_precheck.json
1) const = 기존 코드: 결정적 cuDNN, 같은 seed, K4 s0 인코더로 2 epoch (56 step) 학습해 앞 30 step 손실과 epoch 별 val macro 비교.
   기존 코드 (umm_m6) 는 학습 뒤 test 추론을 하므로, test 인덱스로 predict_probs 를 부르는 순간 예외로 멈춘다 (test 계산 없음).
2) lr: make_warmcos_lambda 가 y11 식 (wafer/selfsup.py finetune, 문자열 복사본) 과 같은지 epoch 1, 5, 45, 90 시작·끝 step 에서 비교.
   실제 90 epoch 설정 optimizer 의 lr 도 확인. 2 epoch warmcos 시험 (no_test, save_extra) 에 NaN 없음, 파일 저장 확인.
"""
import importlib.util, json, math, os, subprocess, sys, tempfile
import numpy as np
import torch
import torch.nn.functional as F

U = "C:/Users/annan/OneDrive/바탕 화면/umm"; C = "C:/Users/annan/wafer_cache"
W6 = "C:/Users/annan/umm_m6"; WY = "C:/Users/annan/umm_y16"
ENC = f"{C}/ver3/runs/resnet18/p0.05/seed0/k13_4_lab0_e50.pt"
OUT = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="y16_precheck_")
dev = torch.device("cuda")
res = {}


def load_mod(root, tag):
    for k in [k for k in list(sys.modules) if k == "scripts" or k.startswith("scripts.") or k.startswith("run_spwnet") or k == "sp_wnet" or k == "wafer" or k.startswith("wafer.")]:
        del sys.modules[k]
    sys.path[:] = [q for q in sys.path if "umm_m6" not in q and "umm_y16" not in q]
    sys.path[:0] = [root, os.path.join(root, "scripts")]
    spec = importlib.util.spec_from_file_location(f"evalft_{tag}", os.path.join(root, "scripts", "eval_ver3_ft.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    del sys.path[:2]
    return m


class StopBeforeTest(Exception):
    pass


LOSSES = []
_ce = F.cross_entropy


def ce_rec(*a, **k):
    out = _ce(*a, **k)
    LOSSES.append(float(out.detach()))
    return out


def run(mod, tag, **kw):
    from wafer.data import WM811K
    ds = WM811K(C, size=96, split_seed=0)
    lab = ds.labeled_subset(0.05, 0)
    test_ids = np.asarray(ds.test)
    _pp = mod.predict_probs

    def pp_guard(model, ds_, idx, device):
        if len(idx) == len(test_ids) and np.array_equal(np.asarray(idx), test_ids):
            raise StopBeforeTest()
        return _pp(model, ds_, idx, device)

    mod.predict_probs = pp_guard
    LOSSES.clear(); mod.F.cross_entropy = ce_rec
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    out = None
    try:
        out = mod.run_ver3_ft_one(name=f"pc_{tag}", backbone="resnet18", preset=None, enc_ckpt=ENC, ds=ds, lab_idx=lab,
                                  dies_val=None, dies_test=None, device=dev, out_dir=os.path.join(TMP, tag), epochs=2,
                                  batch_size=256, lr=1e-3, wd=3e-4, seed=0, **kw)
        stopped = False
    except StopBeforeTest:
        stopped = True
    finally:
        mod.F.cross_entropy = _ce
    return list(LOSSES), out, stopped


# 1) const = 기존 코드. 기존 코드의 history 는 반환 전에 멈추므로 best.pt 파일 가중치로도 비교.
ORIG = load_mod(W6, "orig")
l_orig, _, st_orig = run(ORIG, "orig")
sd_orig = torch.load(os.path.join(TMP, "orig", "ver3ft_pc_orig_s0_best.pt"), map_location="cpu", weights_only=True)
NEW = load_mod(WY, "new")
l_new, out_new, st_new = run(NEW, "new", schedule="const", no_test=True)
sd_new = torch.load(os.path.join(TMP, "new", "ver3ft_pc_new_s0_best.pt"), map_location="cpu", weights_only=True)
d30 = max(abs(a - b) for a, b in zip(l_orig[:30], l_new[:30]))
dw = max(float((sd_orig[k].float() - sd_new[k].float()).abs().max()) for k in sd_orig)
res["const_equals_orig"] = dict(n_loss_orig=len(l_orig), n_loss_new=len(l_new), orig_stopped_before_test=st_orig, new_stopped=st_new,
                                first30_max_abs_diff=d30, all_steps_max_abs_diff=max(abs(a - b) for a, b in zip(l_orig, l_new)),
                                best_weights_max_abs_diff=dw, loss_first3=l_new[:3],
                                ok=bool(st_orig and not st_new and len(l_orig) >= 30 and d30 == 0.0 and dw == 0.0))

# 2) lr 식
SRC_Y11 = '''
def ref(k, steps, total_steps, warmup_steps):
    if k < warmup_steps:
        return 0.1 + 0.9 * (k / max(1, warmup_steps))
    progress = (k - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
'''
ns = {"math": math}; exec(SRC_Y11, ns)
sf = open(os.path.join(W6, "wafer", "selfsup.py"), encoding="utf8").read()
src_match = all(t in sf for t in ("return 0.1 + 0.9 * (k / max(1, warmup_steps))",
                                  "progress = (k - warmup_steps) / max(1, total_steps - warmup_steps)",
                                  "return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))"))
steps, E = math.ceil(6919 / 256), 90
lam = NEW.make_warmcos_lambda(steps, E)
rows = []
for ep in (1, 5, 45, 90):
    for k in ((ep - 1) * steps, ep * steps - 1):
        rows.append(dict(epoch=ep, step=k, new=lam(k), y11=ns["ref"](k, steps, steps * E, 5 * steps)))
# 실제 optimizer: 90 epoch 설정에서 step 을 돌려 각 epoch 첫 step 의 lr
m = torch.nn.Linear(2, 2); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=3e-4)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lam); lr_at = {}
for k in range(steps * E):
    ep = k // steps + 1
    if k % steps == 0 and ep in (1, 5, 45, 90): lr_at[ep] = opt.param_groups[0]["lr"]
    opt.step(); sch.step()
res["lr"] = dict(steps_per_epoch=steps, y11_source_lines_found=src_match, rows=rows, optimizer_lr_first_step=lr_at,
                 max_abs_diff=max(abs(r["new"] - r["y11"]) for r in rows),
                 ok=bool(src_match and max(abs(r["new"] - r["y11"]) for r in rows) == 0.0
                         and abs(lr_at[1] - 1e-4) < 1e-12 and abs(lr_at[90] - 1e-3 * lam(89 * steps)) < 1e-12))

# 3) 2 epoch warmcos 시험 (결정적 모드 해제)
l_w, out_w, st_w = run(NEW, "warm", schedule="warmcos", no_test=True, save_extra=True)
h = out_w["history"] if out_w else []
files = [out_w.get("last_path"), out_w.get("val_probs_path")] if out_w else []
pz = np.load(out_w["val_probs_path"]) if out_w else None
res["warmcos_2ep"] = dict(n_steps=len(l_w), finite=bool(np.all(np.isfinite(l_w))), loss_first=l_w[0], loss_last=l_w[-1],
                          history_lr_end=[e.get("lr_end") for e in h], val_macro=[e["val_macro_f1"] for e in h],
                          files_exist=[bool(f and os.path.exists(f)) for f in files],
                          probs_shapes=(list(pz["best"].shape), list(pz["last"].shape)) if pz is not None else None,
                          no_test_fields=bool(out_w and not any(k.startswith("test") for k in out_w)),
                          ok=bool(out_w and not st_w and np.all(np.isfinite(l_w)) and all(bool(f and os.path.exists(f)) for f in files)
                                  and not any(k.startswith("test") for k in out_w)))

gs = sorted(g for g in subprocess.run(["git", "-C", WY, "status", "--short"], capture_output=True, text=True).stdout.split("\n") if g.strip())
res["worktree_status"] = dict(lines=gs, ok=gs == [" M scripts/eval_ver3_ft.py", "?? scripts/m6v_ft_only.py"])
res["all_ok"] = all(res[k]["ok"] for k in ("const_equals_orig", "lr", "warmcos_2ep", "worktree_status"))
json.dump(res, open(os.path.join(OUT, "y16_precheck.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
sys.exit(0 if res["all_ok"] else 1)
