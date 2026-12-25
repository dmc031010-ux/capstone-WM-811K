"""y15 (k13.4 + --hide_fail) 학습 전 검사. GPU 사용.

python -X utf8 debate/y15/y15_precheck.py  → debate/y15/y15_precheck.json, y15_examples.png
1) --hide_fail 끔: 수정 후 코드 = 수정 전 코드 (같은 seed). 합성 배치 직접 비교 + 작은 부분집합 1 epoch pretrain_k13 (손실 통계·인코더 가중치)
2) 정답: 최종 입력에 값 3 없음, 정답 픽셀이 모두 입력에서 1, 회전·뒤집기 뒤 위치가 원래 불량 위치와 맞는지 (그림 8장)
3) 64장 외우기: 세 손실 (분류, 위치, 숨김) 이 모두 내려가는지, NaN 없는지
4) 손실에 쓰이는 웨이퍼 비율, epoch 당 예상 시간
"""
import importlib.util, json, os, subprocess, sys, time, types
import numpy as np
import torch
import torch.nn.functional as F

WT = "C:/Users/annan/umm_y15"
sys.path.insert(0, WT)
from scripts import run_k13_ssl as NEW  # noqa: E402
from scripts import hidden_fail as HF  # noqa: E402
from wafer.data import WM811K  # noqa: E402
from wafer.engine import set_seed  # noqa: E402
from wafer.models import to_input  # noqa: E402

C = "C:/Users/annan/wafer_cache"
SUB = f"{C}/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy"
DIES = f"{C}/wm811k_shapes_dies.npy"
OUT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("TEMP", "."), "y15_precheck_tmp")
os.makedirs(TMP, exist_ok=True)
dev = torch.device("cuda")
res = {}

# 수정 전 코드 (b5fe8ef + label_seed 패치) 를 임시 모듈로
orig_src = subprocess.run(["git", "-C", WT, "show", "HEAD:scripts/run_k13_ssl.py"], capture_output=True, text=True, encoding="utf-8").stdout
orig_path = os.path.join(WT, "scripts", "_orig_k13_y15_tmp.py")
open(orig_path, "w", encoding="utf-8").write(orig_src)
r = subprocess.run(["git", "-C", WT, "apply", "--include=scripts/_orig_k13_y15_tmp.py", "-"], input=open(
    "C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/run_k13_ssl_label_seed.patch", encoding="utf-8").read().replace(
    "scripts/run_k13_ssl.py", "scripts/_orig_k13_y15_tmp.py"), capture_output=True, text=True, encoding="utf-8")
assert r.returncode == 0, r.stderr
spec = importlib.util.spec_from_file_location("scripts._orig_k13_y15_tmp", orig_path)
ORIG = importlib.util.module_from_spec(spec); spec.loader.exec_module(ORIG)
os.remove(orig_path)

ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB)
coords = NEW._get_grid_coords(ds.size, dev)
chips = HF.ChipIndex(np.load(DIES), dev)
dies_all = np.load(DIES)[:, 2]


def mkargs(hide):
    return types.SimpleNamespace(seed=0, batch_size=128, ssl_epochs=1, ssl_lr=1e-3, arch="resnet18", bg_noise_max=0.04,
                                 loc_weight=1.0, sym_weight=1.0, con_weight=0.25, mask_ratio=0.35, no_resume=True,
                                 hide_fail=hide, dies=DIES)


# 1a) 합성 배치 직접 비교 (같은 seed, 5 배치)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
bad = 0
for s in range(5):
    idx = np.sort(sub[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    set_seed(100 + s); a = ORIG.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
    set_seed(100 + s); b = NEW.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
    bad += int(len(b) != 3 or any(not torch.equal(u, v) for u, v in zip(a, b)))
res["off_batch_equal"] = dict(batches=5, mismatched=bad, ok=bad == 0)

# 1b) pretrain_k13 3 step (384장): 원 코드 두 번 (잡음 확인), 수정 코드 끔, 수정 코드 켬
small = np.sort(sub[:384])
outs = {}
for name, mod, hide in (("orig", ORIG, False), ("orig2", ORIG, False), ("new_off", NEW, False), ("new_on", NEW, True)):
    p = os.path.join(TMP, f"{name}.pt")
    for f in (p, p + ".ckpt"):
        if os.path.exists(f): os.remove(f)
    st = mod.pretrain_k13("synth_hn", ds, small, mkargs(hide), dev, p)
    outs[name] = (st, torch.load(p, map_location="cpu", weights_only=True))


def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)


d_off = maxdiff(outs["orig"][1], outs["new_off"][1])
res["off_equals_orig"] = dict(orig_rerun_max_abs_diff=maxdiff(outs["orig"][1], outs["orig2"][1]), stats_orig=outs["orig"][0],
                              stats_new_off=outs["new_off"][0], enc_max_abs_diff=d_off,
                              ok=(d_off == 0.0 and outs["orig"][0]["loss"] == outs["new_off"][0]["loss"]))
res["on_runs"] = dict(stats_new_on=outs["new_on"][0], enc_max_abs_diff_vs_off=maxdiff(outs["orig"][1], outs["new_on"][1]),
                      ok=all(np.isfinite(v) for v in (outs["new_on"][0]["loss"], outs["new_on"][0]["hf_loss"])))
torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True

# 2) 정답 검사: 학습 코드와 같은 순서 (숨기기 → 절반 선택 → 합성) 200 배치. 회전 기준 영상은 같은 난수로 숨기기 전 맵을 회전해 만든다.
CAP = {}
_rot, _agn = NEW.A.rotate, NEW.add_grain_matched_noise


def rot_cap(x):
    st = torch.cuda.get_rng_state()
    out = _rot(x)
    after = torch.cuda.get_rng_state()
    if "x_plain" in CAP and x.shape == CAP["x_plain"].shape and "ref" not in CAP:
        torch.cuda.set_rng_state(st); CAP["ref"] = _rot(CAP["x_plain"]); torch.cuda.set_rng_state(after)
    return out


def agn_cap(x, g, r_):
    if "x_rot" not in CAP:
        CAP["x_rot"] = x.clone()
    return _agn(x, g, r_)


NEW.A.rotate, NEW.add_grain_matched_noise = rot_cap, agn_cap


def make_on(x, idx):
    m_hid, n_hid, _ = HF.hide_chips(x, chips.cid(idx))
    sel = torch.rand(len(idx), device=dev) < NEW.HF_WAFER_FRAC
    xh = torch.where(sel.view(-1, 1, 1, 1), m_hid, x)
    n_hid = torch.where(sel, n_hid, torch.zeros_like(n_hid))
    CAP.clear(); CAP["x_plain"] = x
    xr, ys, am, hid = NEW.inject_synthetic_defects(xh, coords, bg_noise_max=0.04, hard_neg_clean=True, hide_fail=True)
    cand = (xr[:, 0] > 0.5) & (xr[:, 0] < 1.5)
    tgt = hid & cand
    keep = (n_hid >= HF.MIN_HID) & (tgt.flatten(1).sum(1) >= 1)
    return xr, ys, am, hid, cand, tgt, keep, sel, n_hid


set_seed(0); perm = np.random.default_rng(0).permutation(sub)
viol = dict(value3_in_input=0, tgt_not_one=0, hid_outside_sel=0, rot_mismatch=0, hid_not_orig_fail=0)
cnt = dict(n=0, sel=0, keep=0, hid_px=0, hid_lost_to_2=0, tgt_px=0, cand_px_keep=0)
keep_dies = []
ex_batch = None
for s in range(200):
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        xr, ys, am, hid, cand, tgt, keep, sel, n_hid = make_on(x, idx)
    ref, xrot = CAP["ref"][:, 0], CAP["x_rot"][:, 0]  # ref: 숨기기 전 맵을 같은 각도로 회전 (뒤집기 전), xrot: 3→1 뒤
    viol["value3_in_input"] += int((xr[:, 0] > 2.5).flatten(1).any(1).sum())
    viol["tgt_not_one"] += int((tgt & ~((xr[:, 0] > 0.5) & (xr[:, 0] < 1.5))).flatten(1).any(1).sum())
    viol["hid_outside_sel"] += int((hid.flatten(1).any(1) & ~sel).sum())
    # 위치: xrot 는 (ref 또는 좌우 뒤집은 ref) 에서 숨긴 픽셀만 2→1 로 바꾼 것과 정확히 같아야 하고, 숨긴 픽셀은 원래 불량이어야 함
    for i in range(len(idx)):
        ok_any = False
        for rr in (ref[i], torch.flip(ref[i], dims=[1])):
            if torch.equal(torch.where(hid[i], torch.ones_like(rr), rr), xrot[i]) and bool((rr[hid[i]] > 1.5).all()):
                ok_any = True; break
        viol["rot_mismatch"] += int(not ok_any)
    cnt["n"] += len(idx); cnt["sel"] += int(sel.sum()); cnt["keep"] += int(keep.sum())
    cnt["hid_px"] += int(hid.sum()); cnt["hid_lost_to_2"] += int((hid & (xr[:, 0] > 1.5)).sum()); cnt["tgt_px"] += int(tgt[keep].sum())
    cnt["cand_px_keep"] += int(cand[keep].sum())
    keep_dies.append(dies_all[idx][keep.cpu().numpy()])
    if ex_batch is None:
        ex_batch = (xr, ys, am, hid, cand, tgt, keep, sel, n_hid, ref, xrot, idx)
NEW.A.rotate, NEW.add_grain_matched_noise = _rot, _agn
kd = np.concatenate(keep_dies)
res["targets"] = dict(violations=viol, ok=all(v == 0 for v in viol.values()))
res["usage"] = dict(**cnt, sel_frac=cnt["sel"] / cnt["n"], keep_frac_all=cnt["keep"] / cnt["n"], keep_frac_of_sel=cnt["keep"] / max(cnt["sel"], 1),
                    hid_lost_to_injection_or_noise_frac=cnt["hid_lost_to_2"] / max(cnt["hid_px"], 1),
                    mean_tgt_px_per_kept=cnt["tgt_px"] / max(cnt["keep"], 1), mean_cand_px_per_kept=cnt["cand_px_keep"] / max(cnt["keep"], 1),
                    kept_chips_lt1200_frac=float((kd < 1200).mean()) if len(kd) else None)

# 그림 8장: 숨긴 웨이퍼 중 keep 인 것 8장. 위: 숨기기 전 (같은 회전), 가운데: 최종 입력, 아래: 정답 (빨강) / 보이는 불량 (파랑)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
xr, ys, am, hid, cand, tgt, keep, sel, n_hid, ref, xrot, idx = ex_batch
order = [int(i) for i in torch.nonzero(keep)[:8, 0]]
names = ["Clean", "Scratch", "Loc", "Edge-Loc", "Center", "Donut", "Edge-Ring"]
fig, ax = plt.subplots(3, 8, figsize=(16, 6.4))
for j, i in enumerate(order):
    xi = xr[i, 0].cpu().numpy(); t = tgt[i].cpu().numpy(); f = xi > 1.5
    rr = ref[i].cpu().numpy()
    if not np.array_equal(np.where(hid[i].cpu().numpy(), 1.0, rr), xrot[i].cpu().numpy()):
        rr = rr[:, ::-1]
    ax[0, j].imshow(rr, cmap="viridis", vmin=0, vmax=2); ax[0, j].set_title(f"before hide, chips {int(dies_all[idx[i]])}", fontsize=8)
    ax[1, j].imshow(xi, cmap="viridis", vmin=0, vmax=2); ax[1, j].set_title(f"input ({names[int(ys[i])]})", fontsize=8)
    rgb = np.zeros((96, 96, 3)); rgb[xi > 0.5] = 0.85; rgb[f] = [0.2, 0.4, 1.0]; rgb[t] = [1.0, 0.1, 0.1]
    ax[2, j].imshow(rgb); ax[2, j].set_title(f"target {int(t.sum())} px / hidden chips {int(n_hid[i])}", fontsize=8)
for a_ in ax.ravel(): a_.axis("off")
fig.suptitle("y15 hide_fail: row1 original fails (same rotation), row2 model input, row3 red = hidden target (still 1), blue = visible fail")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "y15_examples.png"), dpi=90); plt.close(fig)

# 3) 64장 외우기: 고정 배치 (keep 인 웨이퍼 우선 64장), 전체 손실 (cls + loc + 0.2 hf) 300 step
set_seed(0); perm = np.random.default_rng(5).permutation(sub)
pool = []
for s in range(10):
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        out = make_on(x, idx)
    pool.append(out)
cat = [torch.cat([p[k] for p in pool]) for k in range(9)]
kp = cat[6]
sel64 = torch.cat([torch.nonzero(kp)[:, 0], torch.nonzero(~kp)[:, 0]])[:64]
xi, yi, ai, hi, ci, ti, ki, _, nhi = [c[sel64] for c in cat]
tgt_loc = F.max_pool2d(ai.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_hf_dec=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
curve = []
finite = True
for it in range(301):
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, hl = model(to_input(xi))
    l_cls = F.cross_entropy(cl.float(), yi)
    l_loc = F.binary_cross_entropy_with_logits(lo.float(), tgt_loc) + NEW._dice_loss_from_logits(lo.float(), tgt_loc)
    nll, rel = HF.hf_nll(hl.float(), ti, ci)
    l_hf = nll[ki].mean()
    loss = l_cls + l_loc + NEW.HF_WEIGHT * l_hf
    finite &= bool(torch.isfinite(loss))
    if it % 50 == 0: curve.append([it, float(l_cls), float(l_loc), float(l_hf), float(rel[ki].mean())])
    if it == 300: break
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
c0, c1 = curve[0], curve[-1]
res["memorize64"] = dict(n_keep=int(ki.sum()), curve_it_cls_loc_hf_rel=curve, finite=finite,
                         ok=bool(finite and c1[1] < c0[1] and c1[2] < c0[2] and c1[3] < c0[3]))

# 4) 시간: 실제 배치 25 step 중 뒤 20 step (ON 전체 학습 step)
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_hf_dec=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
perm = np.random.default_rng(2).permutation(sub); torch.cuda.reset_peak_memory_stats()
for s in range(25):
    if s == 5: torch.cuda.synchronize(); t0 = time.time()
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        xr, ys, am, hid, cand, tgt, keep, sel, n_hid = make_on(x, idx)
    tl = F.max_pool2d(am.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, hl = model(to_input(xr))
    nll, _ = HF.hf_nll(hl.float(), tgt, cand)
    loss = F.cross_entropy(cl.float(), ys) + F.binary_cross_entropy_with_logits(lo.float(), tl) + NEW._dice_loss_from_logits(lo.float(), tl) + NEW.HF_WEIGHT * nll[keep].mean()
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize(); ms = (time.time() - t0) / 20 * 1000
res["speed"] = dict(ms_per_step=round(ms, 1), est_epoch_sec=round(ms * 781 / 1000, 1), est_ssl_min=round(ms * 781 * 50 / 60000, 1),
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

gs = sorted(g for g in subprocess.run(["git", "-C", WT, "status", "--short"], capture_output=True, text=True).stdout.split("\n") if g.strip())
res["worktree_status"] = dict(lines=gs, ok=gs == [" M scripts/run_k13_ssl.py", "?? scripts/hidden_fail.py"])
res["all_ok"] = all(res[k]["ok"] for k in ("off_batch_equal", "off_equals_orig", "on_runs", "targets", "memorize64", "worktree_status"))
json.dump(res, open(os.path.join(OUT, "y15_precheck.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
sys.exit(0 if res["all_ok"] else 1)
