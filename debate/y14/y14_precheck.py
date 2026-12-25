"""y14 (k13.4 + --die_sep) 학습 전 검사. GPU 사용 → y13 이 끝난 뒤 실행.

python -X utf8 debate/y14/y14_precheck.py  → debate/y14/y14_precheck.json, y14_examples.png
1) --die_sep 끔: 수정 후 코드 = 수정 전 코드 (같은 seed, 작은 부분집합 1 epoch pretrain_k13: 손실 통계·인코더 가중치 비교)
2) 정답: 정답 1 픽셀이 모두 입력에서 불량, 결함 마스크가 회전 뒤 입력과 같은 좌표계인지 (그림 8장)
3) 64장 외우기 (die_sep 손실)
4) 손실에서 빠지는 웨이퍼 비율 (z>3, 불량 픽셀 없음), epoch 당 예상 시간
"""
import importlib.util, json, os, subprocess, sys, time, types
import numpy as np
import torch
import torch.nn.functional as F

WT = "C:/Users/annan/umm_y14"
sys.path.insert(0, WT)
from scripts import run_k13_ssl as NEW  # noqa: E402
from wafer.data import WM811K  # noqa: E402
from wafer.engine import set_seed  # noqa: E402
from wafer.models import to_input  # noqa: E402

C = "C:/Users/annan/wafer_cache"
SUB = f"{C}/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy"
ZP = f"{C}/ver3/clean_bg/z_seed0_subset.npz"
OUT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ.get("TEMP", "."), "y14_precheck_tmp")
os.makedirs(TMP, exist_ok=True)
dev = torch.device("cuda")
res = {}

# 수정 전 코드 (b5fe8ef + label_seed 패치) 를 임시 모듈로
orig_src = subprocess.run(["git", "-C", WT, "show", "HEAD:scripts/run_k13_ssl.py"], capture_output=True, text=True, encoding="utf-8").stdout
orig_path = os.path.join(WT, "scripts", "_orig_k13_y14_tmp.py")
open(orig_path, "w", encoding="utf-8").write(orig_src)
r = subprocess.run(["git", "-C", WT, "apply", "--include=scripts/_orig_k13_y14_tmp.py", "-"], input=open(
    "C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/run_k13_ssl_label_seed.patch", encoding="utf-8").read().replace(
    "scripts/run_k13_ssl.py", "scripts/_orig_k13_y14_tmp.py"), capture_output=True, text=True, encoding="utf-8")
assert r.returncode == 0, r.stderr
spec = importlib.util.spec_from_file_location("scripts._orig_k13_y14_tmp", orig_path)
ORIG = importlib.util.module_from_spec(spec); spec.loader.exec_module(ORIG)

ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB)

def mkargs(die_sep):
    return types.SimpleNamespace(seed=0, batch_size=128, ssl_epochs=1, ssl_lr=1e-3, arch="resnet18", bg_noise_max=0.04,
                                 loc_weight=1.0, sym_weight=1.0, con_weight=0.25, mask_ratio=0.35, no_resume=True,
                                 die_sep=die_sep, die_sep_z=ZP, die_sep_weight=0.5, clean_bg=False)

# 1) OFF = 수정 전 (작은 부분집합 384장 = 3 step, 결정적 cuDNN)
torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
small = np.sort(sub[:384])
outs = {}
for name, mod, dsp in (("orig", ORIG, False), ("orig2", ORIG, False), ("new_off", NEW, False), ("new_on", NEW, True)):
    p = os.path.join(TMP, f"{name}.pt")
    for f in (p, p + ".ckpt"):
        if os.path.exists(f): os.remove(f)
    st = mod.pretrain_k13("synth_hn", ds, small, mkargs(dsp), dev, p)
    outs[name] = (st, torch.load(p, map_location="cpu", weights_only=True))
def maxdiff(a, b):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in a)
d_off = maxdiff(outs["orig"][1], outs["new_off"][1])
res["off_equals_orig"] = dict(orig_rerun_max_abs_diff=maxdiff(outs["orig"][1], outs["orig2"][1]), stats_orig=outs["orig"][0], stats_new_off=outs["new_off"][0], enc_max_abs_diff=d_off,
                              ok=(d_off == 0.0 and outs["orig"][0]["loss"] == outs["new_off"][0]["loss"]))
res["on_runs"] = dict(stats_new_on=outs["new_on"][0], enc_max_abs_diff_vs_off=maxdiff(outs["orig"][1], outs["new_on"][1]))
torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True
os.remove(orig_path)

# 2) 정답 검사 (SSL 한 바퀴 일부: 200 배치 = 25,600장)
zf = np.load(ZP); zex = np.zeros(len(ds.labels), bool); zex[zf["idx"]] = np.nan_to_num(zf["z"], nan=-np.inf) > 3.0
coords = NEW._get_grid_coords(ds.size, dev)
dies_all = np.load(f"{C}/wm811k_shapes_dies.npy")[:, 2]
CAP = {}
_agn, _snap = NEW.add_grain_matched_noise, NEW.snap_mask_to_grain
def agn_cap(x, g, r):
    out = _agn(x, g, r); CAP["x_rot"] = x; CAP["x_base"] = out; CAP["snaps"] = []; return out
def snap_cap(m, g):
    out = _snap(m, g); CAP["snaps"].append(out); return out
NEW.add_grain_matched_noise, NEW.snap_mask_to_grain = agn_cap, snap_cap
neg_cat = {k: np.zeros((2, 3)) for k in ("orig", "noise", "shape_overlap", "invisible_trace", "hn", "pos")}  # [칩<1200/≥1200, 불량률 3구간]
neg_cat_scr = {k: 0 for k in neg_cat}
set_seed(0); perm = np.random.default_rng(0).permutation(sub)
viol = dict(pos_not_fail=0, mask_not_fail=0, mask_on_offwafer=0)
cnt = dict(n=0, z_excl=0, no_fail=0, used=0, only_pos=0, only_neg=0, both=0)
pos_px = neg_px = 0
per_cls = np.zeros((7, 2))
keep_batch = None
for s in range(200):
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    xr, ys, am = NEW.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
    fail = xr[:, 0] > 1.5; pos = fail & (am > 0.5); neg = fail & ~(am > 0.5)
    viol["pos_not_fail"] += int(((am > 0.5) & ~fail).any(dim=(1, 2)).sum())  # 정답 1 인데 입력이 불량이 아님
    viol["mask_not_fail"] += int(((am > 0.5) & (xr[:, 0] != 2)).any(dim=(1, 2)).sum())
    viol["mask_on_offwafer"] += int(((am > 0.5) & (xr[:, 0] < 0.5)).any(dim=(1, 2)).sum())
    hp = pos.flatten(1).any(1); hn = neg.flatten(1).any(1); ex = torch.as_tensor(zex[idx], device=dev)
    cnt["n"] += len(idx); cnt["z_excl"] += int(ex.sum()); cnt["no_fail"] += int((~(hp | hn) & ~ex).sum())
    u = (hp | hn) & ~ex; cnt["used"] += int(u.sum())
    cnt["only_pos"] += int((u & hp & ~hn).sum()); cnt["only_neg"] += int((u & hn & ~hp).sum()); cnt["both"] += int((u & hp & hn).sum())
    pos_px += int(pos[u].sum()); neg_px += int(neg[u].sum())
    for c in range(7):
        m = (ys == c) & u
        per_cls[c] += [int(pos[m].sum()), int(neg[m].sum())]
    # C5: 불량 픽셀 종류 (사용 웨이퍼만)
    x_rot, x_base, snapped = CAP["x_rot"][:, 0], CAP["x_base"][:, 0], CAP["snaps"][0]
    orig_f = x_rot > 1.5; noise_f = (x_base > 1.5) & ~orig_f
    shape_ov = snapped & (x_base > 1.5) & (ys > 0).view(-1, 1, 1)
    trace = snapped & (x_base > 0.5) & (x_base < 1.5) & (ys == 0).view(-1, 1, 1) & (xr[:, 0] > 1.5)
    newf = (xr[:, 0] > 1.5) & ~(x_base > 1.5)
    cats = dict(pos=pos, orig=neg & orig_f & ~shape_ov, noise=neg & noise_f & ~shape_ov, shape_overlap=neg & shape_ov,
                invisible_trace=neg & trace, hn=neg & newf & ~trace)
    valid = (x_rot > 0.5).flatten(1).sum(1).clamp_min(1)
    fr = (orig_f.flatten(1).sum(1) / valid).cpu().numpy(); fb = np.digitize(fr, [0.03, 0.08]); cb = (dies_all[idx] >= 1200).astype(int)
    uu = u.cpu().numpy()
    for k, m in cats.items():
        n = m.flatten(1).sum(1).cpu().numpy() * uu
        np.add.at(neg_cat[k], (cb, fb), n)
        neg_cat_scr[k] += int(n[(ys == 1).cpu().numpy()].sum())
    if keep_batch is None:
        keep_batch = (xr, ys, am, ex)
NEW.add_grain_matched_noise, NEW.snap_mask_to_grain = _agn, _snap
tot_neg = sum(neg_cat[k].sum() for k in neg_cat if k != "pos")
res["fail_pixel_categories"] = dict(
    note="used wafers only; rows chips<1200/>=1200, cols original fail rate <3%/3-8%/>=8%",
    share_of_negatives={k: float(neg_cat[k].sum() / max(tot_neg, 1)) for k in neg_cat if k != "pos"},
    pos_over_all=float(neg_cat["pos"].sum() / max(tot_neg + neg_cat["pos"].sum(), 1)),
    by_bin={k: neg_cat[k].tolist() for k in neg_cat},
    scratch_injected_wafers=neg_cat_scr)
res["targets"] = dict(violations=viol, ok=all(v == 0 for v in viol.values()))
zi = zf["idx"]; zv = zf["z"]; nf = zf["nfail"]
d_ = dies_all[zi].astype(float); frz = nf / np.maximum(d_, 1)
zc = np.where(np.isnan(zv), 2, (zv > 3).astype(int))  # 0 z<=3, 1 z>3, 2 NaN
tab = {}
for cbn, cm in (("chips<1200", d_ < 1200), ("chips>=1200", d_ >= 1200)):
    for fbn, fm in (("fr<3%", frz < 0.03), ("fr3-8%", (frz >= 0.03) & (frz < 0.08)), ("fr>=8%", frz >= 0.08)):
        m = cm & fm
        tab[f"{cbn},{fbn}"] = dict(n=int(m.sum()), z_le3=int((m & (zc == 0)).sum()), z_gt3=int((m & (zc == 1)).sum()), nan=int((m & (zc == 2)).sum()))
res["ssl_z_breakdown"] = dict(note="SSL 100k by chip count x original fail rate (grid nfail / dies); z>3 = die_sep loss excluded; NaN (h or w > 96) kept",
                              idx_order_equals_subset=bool(np.array_equal(zi, sub)), table=tab)
res["exclusion"] = dict(**cnt, z_excl_frac=cnt["z_excl"] / cnt["n"], no_fail_frac=cnt["no_fail"] / cnt["n"], used_frac=cnt["used"] / cnt["n"],
                        z_excl_frac_full_subset=float(zex[sub].mean()), pos_px_share=pos_px / max(pos_px + neg_px, 1),
                        per_synth_class_pos_neg_px={str(c): per_cls[c].tolist() for c in range(7)})

# 그림 8장: 입력 / 정답 (빨강 = 그려 넣은 결함, 파랑 = 우연 불량)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
xr, ys, am, ex = keep_batch
order = [int(i) for i in torch.nonzero(ys > 0)[:6, 0]] + [int(i) for i in torch.nonzero(ys == 0)[:2, 0]]
fig, ax = plt.subplots(2, 8, figsize=(16, 4.4))
names = ["Clean", "Scratch", "Loc", "Edge-Loc", "Center", "Donut", "Edge-Ring"]
for j, i in enumerate(order):
    xi = xr[i, 0].cpu().numpy(); a = am[i].cpu().numpy() > 0.5; f = xi > 1.5
    ax[0, j].imshow(xi, cmap="viridis", vmin=0, vmax=2); ax[0, j].set_title(f"{names[int(ys[i])]}{' (z>3 excl)' if bool(ex[i]) else ''}", fontsize=8)
    rgb = np.zeros((96, 96, 3)); rgb[xi > 0.5] = 0.85; rgb[f & ~a] = [0.2, 0.4, 1.0]; rgb[f & a] = [1.0, 0.1, 0.1]
    ax[1, j].imshow(rgb); ax[1, j].set_title(f"red {int((f & a).sum())} / blue {int((f & ~a).sum())}", fontsize=8)
for a_ in ax.ravel(): a_.axis("off")
fig.suptitle("y14 die_sep targets: row1 model input (after rotation/flip/noise/injection), row2 fail pixels: red = injected (1), blue = chance (0)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "y14_examples.png"), dpi=90); plt.close(fig)

# 3) 64장 외우기: 고정 배치 (z>3 아닌 웨이퍼 64장), 전체 손실 (cls + loc + 0.5 die_sep) 300 step
xr, ys, am, ex = keep_batch
sel = torch.nonzero(~ex)[:64, 0]
xi, yi, ai = xr[sel], ys[sel], am[sel]; exi = torch.zeros(len(sel), dtype=torch.bool, device=dev)
tgt_loc = F.max_pool2d(ai.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_die_sep=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
curve = []
for it in range(301):
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, dl = model(to_input(xi))
    l_ds, _, _ = NEW.die_sep_loss(dl, xi, ai, exi)
    loss = F.cross_entropy(cl.float(), yi) + F.binary_cross_entropy_with_logits(lo.float(), tgt_loc) + NEW._dice_loss_from_logits(lo.float(), tgt_loc) + 0.5 * l_ds
    if it % 50 == 0: curve.append([it, float(l_ds)])
    if it == 300: break
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
model.eval()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    _, _, dl = model(to_input(xi))
fail = xi[:, 0] > 1.5; pos = fail & (ai > 0.5); neg = fail & ~(ai > 0.5); pr = dl.float() > 0
bacc = 0.5 * (float((pr & pos).sum() / pos.sum().clamp_min(1)) + float((~pr & neg).sum() / neg.sum().clamp_min(1)))
res["memorize64"] = dict(curve_train_mode=curve, eval_balanced_acc=bacc, threshold_final_loss=0.2, ok=bool(curve[-1][1] <= 0.2))

# 3b) 새 웨이퍼에서 구별되는가 (C6, 진단): 400 step 일반 ON 학습 (배치 흐름) 뒤, 학습에 안 쓴 2,560장에서
#     Scratch 합성 웨이퍼의 결함 픽셀 재현율, Clean 웨이퍼의 방해꾼 (hn) / 원래 불량 / 노이즈 픽셀 특이도 (칩 수 구간별)
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_die_sep=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
perm = np.random.default_rng(3).permutation(sub)
for s_ in range(400):
    idx = np.sort(perm[s_ * 128:(s_ + 1) * 128]); x = ds.fetch(idx, dev)
    xr, ys, am = NEW.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
    tl = F.max_pool2d(am.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, dl = model(to_input(xr))
    l_ds, _, _ = NEW.die_sep_loss(dl, xr, am, torch.as_tensor(zex[idx], device=dev))
    loss = F.cross_entropy(cl.float(), ys) + F.binary_cross_entropy_with_logits(lo.float(), tl) + NEW._dice_loss_from_logits(lo.float(), tl) + 0.5 * l_ds
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
model.eval()
NEW.add_grain_matched_noise, NEW.snap_mask_to_grain = agn_cap, snap_cap
acc = {b: dict(scr_pos=[0, 0], hn=[0, 0], orig=[0, 0], noise=[0, 0]) for b in ("chips<1200", "chips>=1200")}
for s_ in range(400, 420):
    idx = np.sort(perm[s_ * 128:(s_ + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        xr, ys, am = NEW.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
        x_rot, x_base, snapped = CAP["x_rot"][:, 0], CAP["x_base"][:, 0], CAP["snaps"][0]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, _, dl = model(to_input(xr))
    pr = dl.float() > 0; fail = xr[:, 0] > 1.5; pos = fail & (am > 0.5); neg = fail & ~(am > 0.5)
    orig_f = x_rot > 1.5; noise_f = (x_base > 1.5) & ~orig_f; newf = fail & ~(x_base > 1.5)
    keepw = ~torch.as_tensor(zex[idx], device=dev)
    for b, cm in (("chips<1200", dies_all[idx] < 1200), ("chips>=1200", dies_all[idx] >= 1200)):
        w = torch.as_tensor(cm, device=dev) & keepw
        sc = (w & (ys == 1)).view(-1, 1, 1); cl0 = (w & (ys == 0)).view(-1, 1, 1); ww = w.view(-1, 1, 1)
        for k, m, good in (("scr_pos", pos & sc, pr), ("hn", neg & newf & cl0, ~pr), ("orig", neg & orig_f & ww, ~pr), ("noise", neg & noise_f & ww, ~pr)):
            acc[b][k][0] += int((m & good).sum()); acc[b][k][1] += int(m.sum())
NEW.add_grain_matched_noise, NEW.snap_mask_to_grain = _agn, _snap
res["heldout_separation_400step"] = dict(note="diagnostic: scr_pos = recall of injected Scratch pixels; hn/orig/noise = specificity on chance pixels; [correct, total]",
                                         **{b: {k: dict(rate=(v[0] / v[1] if v[1] else None), correct=v[0], total=v[1]) for k, v in d.items()} for b, d in acc.items()})

# 4) 시간: 실제 배치 25 step 중 뒤 20 step (ON 전체 학습 step)
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_die_sep=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
perm = np.random.default_rng(2).permutation(sub); torch.cuda.reset_peak_memory_stats()
for s in range(25):
    if s == 5: torch.cuda.synchronize(); t0 = time.time()
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    xr, ys, am = NEW.inject_synthetic_defects(x, coords, bg_noise_max=0.04, hard_neg_clean=True)
    tl = F.max_pool2d(am.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, dl = model(to_input(xr))
    l_ds, _, _ = NEW.die_sep_loss(dl, xr, am, torch.as_tensor(zex[idx], device=dev))
    loss = F.cross_entropy(cl.float(), ys) + F.binary_cross_entropy_with_logits(lo.float(), tl) + NEW._dice_loss_from_logits(lo.float(), tl) + 0.5 * l_ds
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize(); ms = (time.time() - t0) / 20 * 1000
res["speed"] = dict(ms_per_step=round(ms, 1), est_epoch_sec=round(ms * 781 / 1000, 1), est_ssl_min=round(ms * 781 * 50 / 60000, 1),
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

gs = [g for g in subprocess.run(["git", "-C", WT, "status", "--short"], capture_output=True, text=True).stdout.split("\n") if g.strip()]
res["worktree_status"] = dict(lines=gs, ok=gs == [" M scripts/run_k13_ssl.py"])
res["all_ok"] = all(res[k]["ok"] for k in ("off_equals_orig", "targets", "memorize64", "worktree_status"))
json.dump(res, open(os.path.join(OUT, "y14_precheck.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
sys.exit(0 if res["all_ok"] else 1)
