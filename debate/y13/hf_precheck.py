"""y13 (HF) 학습 전 검사. 실패하면 all_ok=false.

python -X utf8 debate/y13/hf_precheck.py   (umm_hf worktree 코드를 import)
출력: debate/y13/hf_precheck.json, hf_examples.png
"""
import json, os, sys, time, subprocess
import numpy as np
import torch

WT = "C:/Users/annan/umm_hf"
sys.path.insert(0, WT)
from scripts import hidden_fail as H  # noqa: E402
from wafer import augment as A  # noqa: E402
from wafer.data import WM811K  # noqa: E402
from wafer.engine import set_seed  # noqa: E402
from wafer.models import to_input  # noqa: E402

C = "C:/Users/annan/wafer_cache"
SUB = f"{C}/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy"
DIES = f"{C}/wm811k_shapes_dies.npy"
OUT = os.path.dirname(os.path.abspath(__file__))
dev = torch.device("cuda")
res = {}

ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB)
shapes = np.load(DIES)
chips = H.ChipIndex(shapes, dev)
res["n_sub"] = int(len(sub))
res["big_frac"] = float(chips.big[sub].mean())

# 1) 격자 왕복 (축별): n ≤ 96 인 축은 96 → 격자 → 96, n > 96 인 축은 그대로. 원본과 같은가 (SSL 10만 장)
hw = shapes[sub, :2]
bad = 0; n_rt = 0
keys = sorted({(int(a), int(b)) for a, b in hw})
for h, w in keys:
    pos = sub[(hw[:, 0] == h) & (hw[:, 1] == w)]
    for s0 in range(0, len(pos), 1024):
        x = ds.fetch(np.sort(pos[s0:s0 + 1024]), dev)[:, 0]
        x2 = x
        if h <= 96:
            g = x.index_select(1, torch.as_tensor(H.down_idx(h), device=dev))
            x2 = g.index_select(1, torch.as_tensor(H.up_idx(h), device=dev))
        if w <= 96:
            g = x2.index_select(2, torch.as_tensor(H.down_idx(w), device=dev))
            x2 = g.index_select(2, torch.as_tensor(H.up_idx(w), device=dev))
        bad += int((x2 != x).flatten(1).any(1).sum()); n_rt += len(x)
res["roundtrip"] = dict(n=n_rt, mismatched=bad, ok=bad == 0, note="n<=96 axis: 96->grid->96, n>96 axis: identity")

# 1b) 칩 번호가 원본 칩과 1:1 인가 (리사이즈 공식으로 독립 계산한 원본 칩 번호 orig = r*w + c 와 비교, SSL 10만 장)
def orig_id(idx):
    hh, ww = shapes[idx, 0], shapes[idx, 1]
    r = torch.as_tensor(np.stack([H.up_idx(int(n)) for n in hh]), device=dev)  # 모든 n 에 floor((i+.5)*n/96)
    c = torch.as_tensor(np.stack([H.up_idx(int(n)) for n in ww]), device=dev)
    return r.unsqueeze(2) * torch.as_tensor(ww, device=dev).view(-1, 1, 1) + c.unsqueeze(1)
OMAX = int((shapes[sub, 0] * shapes[sub, 1]).max())
bad_f = bad_i = 0
for s0 in range(0, len(sub), 256):
    idx = np.sort(sub[s0:s0 + 256]); cid = chips.cid(idx).flatten(1); oid = orig_id(idx).flatten(1)
    n = len(idx)
    # cid → oid 가 함수인가 (같은 cid 면 같은 oid)
    mx = torch.full((n, H.NCHIP), -1, device=dev, dtype=torch.long).scatter_reduce(1, cid, oid, "amax", include_self=False)
    mn = torch.full((n, H.NCHIP), 1 << 40, device=dev, dtype=torch.long).scatter_reduce(1, cid, oid, "amin", include_self=False)
    used = torch.zeros(n, H.NCHIP, dtype=torch.bool, device=dev).scatter_(1, cid, True)
    bad_f += int(((mx != mn) & used).any(1).sum())
    # oid → cid 가 함수인가 (같은 원본 칩이면 같은 cid) — 누출 방지의 핵심
    mx2 = torch.full((n, OMAX), -1, device=dev, dtype=torch.long).scatter_reduce(1, oid, cid, "amax", include_self=False)
    mn2 = torch.full((n, OMAX), 1 << 40, device=dev, dtype=torch.long).scatter_reduce(1, oid, cid, "amin", include_self=False)
    used2 = torch.zeros(n, OMAX, dtype=torch.bool, device=dev).scatter_(1, oid, True)
    bad_i += int(((mx2 != mn2) & used2).any(1).sum())
one_big = ((shapes[sub, 0] > 96) ^ (shapes[sub, 1] > 96))
res["chip_vs_orig"] = dict(cid_to_orig_not_function=bad_f, orig_to_cid_not_function=bad_i,
                           one_axis_big_wafers=int(one_big.sum()), ok=(bad_f == 0 and bad_i == 0))

# 2) 칩 번호 일관성 (전체 SSL): 같은 칩 번호의 픽셀 값이 모두 같은가
bad = 0
for s0 in range(0, len(sub), 1024):
    idx = np.sort(sub[s0:s0 + 1024]); x = ds.fetch(idx, dev)[:, 0].flatten(1); cid = chips.cid(idx).flatten(1)
    mx = torch.full((len(idx), H.NCHIP), -1.0, device=dev).scatter_reduce(1, cid, x, "amax", include_self=False)
    mn = torch.full((len(idx), H.NCHIP), 9.0, device=dev).scatter_reduce(1, cid, x, "amin", include_self=False)
    used = torch.zeros(len(idx), H.NCHIP, dtype=torch.bool, device=dev).scatter_(1, cid, True)
    bad += int(((mx != mn) & used).any(1).sum())
res["chip_uniform"] = dict(mismatched_wafers=bad, ok=bad == 0)

# 3) 숨김 불변식 (전체 SSL 1회, 배치 128)
set_seed(0)
viol = dict(orig_chip_partly_hidden=0, hidden_not_all3=0, three_not_fail=0, vis_fail_in_hidden_chip=0, bad_values=0, inp_has3=0,
            tgt_not1=0, cand_has_fail=0, tgt_not_in_cand=0, mhf_inp_has3=0, mhf_tgt_not_cand=0, mhf_cand_fail=0)
st = dict(n=0, kept=0, n_hid=[], ncand=[], ntgt=[], nhid_kept=[])
perm = np.random.default_rng(0).permutation(sub)
for s in range(len(sub) // 128):
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev); cid = chips.cid(idx)
    m, n_hid, hid_chip = H.hide_chips(x, cid)
    hp = hid_chip.gather(1, cid.flatten(1)).view(len(idx), 96, 96)  # 숨긴 칩에 속한 픽셀
    fail = x[:, 0] > 1.5
    oid = orig_id(idx).flatten(1); hpx = ((m[:, 0] == 3) & fail).flatten(1).long(); fl = fail.flatten(1)
    om = torch.full((len(idx), OMAX), -1, device=dev, dtype=torch.long).scatter_reduce(1, oid, torch.where(fl, hpx, torch.full_like(hpx, -1)), "amax", include_self=False)
    on = torch.full((len(idx), OMAX), 9, device=dev, dtype=torch.long).scatter_reduce(1, oid, torch.where(fl, hpx, torch.full_like(hpx, 9)), "amin", include_self=False)
    # 불량 원본 칩: om ∈ {0,1}, on ∈ {0,1}. 일부만 숨김 = om 1 이고 on 0
    viol["orig_chip_partly_hidden"] += int(((om == 1) & (on == 0)).any(1).sum())
    viol["hidden_not_all3"] += int((hp & (m[:, 0] != 3)).any(dim=(1, 2)).sum())
    viol["three_not_fail"] += int(((m[:, 0] == 3) & ~fail).any(dim=(1, 2)).sum())
    viol["vis_fail_in_hidden_chip"] += int((hp & (m[:, 0] == 2)).any(dim=(1, 2)).sum())
    ma = A.hflip(A.rotate(m))
    vals_ok = (ma == 0) | (ma == 1) | (ma == 2) | (ma == 3)
    viol["bad_values"] += int((~vals_ok).flatten(1).any(1).sum())
    tgt = ma[:, 0] == 3; inp = torch.where(ma == 3, torch.ones_like(ma), ma); cand = inp[:, 0] == 1
    viol["inp_has3"] += int((inp == 3).flatten(1).any(1).sum())
    viol["tgt_not1"] += int((tgt & (inp[:, 0] != 1)).flatten(1).any(1).sum())
    viol["cand_has_fail"] += int((cand & (inp[:, 0] == 2)).flatten(1).any(1).sum())
    viol["tgt_not_in_cand"] += int((tgt & ~cand).flatten(1).any(1).sum())
    # make_hf_batch 자체 출력 (별도 난수)
    i2, t2, c2, k2, nh2, _ = H.make_hf_batch(x, cid)
    viol["mhf_inp_has3"] += int((i2 == 3).flatten(1).any(1).sum())
    viol["mhf_tgt_not_cand"] += int((t2 & ~c2).flatten(1).any(1).sum())
    viol["mhf_cand_fail"] += int((c2 & (i2[:, 0] == 2)).flatten(1).any(1).sum())
    st["n"] += len(idx); st["kept"] += int(k2.sum())
    st["n_hid"].append(nh2.cpu().numpy()); st["ncand"].append(c2.flatten(1).sum(1)[k2].cpu().numpy())
    st["ntgt"].append(t2.flatten(1).sum(1)[k2].cpu().numpy()); st["nhid_kept"].append(nh2[k2].cpu().numpy())
nh = np.concatenate(st["n_hid"]); nc = np.concatenate(st["ncand"]); nt = np.concatenate(st["ntgt"]); nk = np.concatenate(st["nhid_kept"])
res["invariants"] = dict(n=st["n"], violations=viol, ok=all(v == 0 for v in viol.values()))
res["batch_stats"] = dict(keep_frac=st["kept"] / st["n"], hidden_chips_0=float((nh == 0).mean()), hidden_chips_1=float((nh == 1).mean()),
                          kept_hidden_chips_median=float(np.median(nk)), kept_hidden_chips_mean=float(nk.mean()),
                          kept_target_px_median=float(np.median(nt)), kept_cand_px_median=float(np.median(nc)),
                          kept_mean_log_ncand=float(np.log(nc).mean()))

# 4) 64장 외우기: 고정 배치 (숨김 고정) 300 step
set_seed(1)
pool = np.sort(np.random.default_rng(1).choice(sub, 512, replace=False))
x = ds.fetch(pool, dev); inp, tgt, cand, keep, _, _ = H.make_hf_batch(x, chips.cid(pool))
sel = torch.nonzero(keep)[:64, 0]
inp, tgt, cand = inp[sel], tgt[sel], cand[sel]
set_seed(0)
model = H.HFModel().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scaler = torch.amp.GradScaler()
curve = []
for it in range(301):
    model.train()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logit = model(to_input(inp))
    nll, rel = H.hf_nll(logit.float(), tgt, cand)
    if it % 50 == 0:
        curve.append([it, float(rel.mean())])
    if it == 300:
        break
    opt.zero_grad(set_to_none=True); scaler.scale(nll.mean()).backward(); scaler.step(opt); scaler.update()
model.eval()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
    logit_e = model(to_input(inp)).float()
_, rel_e = H.hf_nll(logit_e, tgt, cand)
res["memorize64"] = dict(curve_train_mode=curve, final_rel_eval_mode=float(rel_e.mean()), threshold=-1.0,
                         ok=bool(curve[-1][1] <= -1.0))

# 5) 예시 그림
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p = torch.softmax(logit_e.masked_fill(~cand, -1e9).flatten(1), 1).view_as(logit_e).cpu().numpy()
fig, ax = plt.subplots(3, 8, figsize=(16, 6.4))
for j in range(8):
    ax[0, j].imshow(inp[j, 0].cpu(), cmap="viridis", vmin=0, vmax=2); ax[0, j].set_title(f"input (rel {rel_e[j]:.2f})", fontsize=8)
    ax[1, j].imshow(tgt[j].cpu(), cmap="gray"); ax[1, j].set_title(f"hidden fail ({int(tgt[j].sum())} px)", fontsize=8)
    ax[2, j].imshow(p[j], cmap="magma"); ax[2, j].set_title("pred p (memorized)", fontsize=8)
for a in ax.ravel():
    a.axis("off")
fig.suptitle("y13 HF precheck: row1 input (hidden chips set to 1), row2 target, row3 softmax over candidates after 300-step memorization")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "hf_examples.png"), dpi=90); plt.close(fig)

# 6) 속도 (실제 배치 20 step, 새 모델)
set_seed(0)
model = H.HFModel().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
perm = np.random.default_rng(2).permutation(sub)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
for s in range(25):
    if s == 5:
        torch.cuda.synchronize(); t0 = time.time()
    idx = np.sort(perm[s * 128:(s + 1) * 128])
    inp, tgt, cand, keep, _, _ = H.make_hf_batch(ds.fetch(idx, dev), chips.cid(idx))
    with torch.amp.autocast("cuda", dtype=torch.float16):
        logit = model(to_input(inp))
    nll, _ = H.hf_nll(logit.float(), tgt, cand)
    loss = nll[keep].mean()
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
torch.cuda.synchronize()
ms = (time.time() - t0) / 20 * 1000
res["speed"] = dict(ms_per_step=round(ms, 1), est_epoch_sec=round(ms * 781 / 1000, 1), est_ssl_min=round(ms * 781 * 50 / 60000, 1),
                    peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))

# 6b) val Scratch 유지율 (02 C4): 고정 마스크 3개, die 수 3분위 구간별
from wafer.data import CLASSES
sc = np.sort(ds.val[ds.labels[ds.val] == CLASSES.index("Scratch")])
dies_sc = shapes[sc, 2]; q = np.quantile(dies_sc, [1 / 3, 2 / 3])
binid = np.digitize(dies_sc, q)
rows = {b: dict(keep=[], tgt=[], vis=[], nhid=[]) for b in range(3)}
for sd in (11, 12, 13):
    set_seed(sd)
    i2, t2, c2, k2, nh2, _ = H.make_hf_batch(ds.fetch(sc, dev), chips.cid(sc))
    for b in range(3):
        mk = torch.as_tensor(binid == b, device=dev)
        rows[b]["keep"].append(k2[mk].float().mean().item())
        rows[b]["tgt"] += t2.flatten(1).sum(1)[mk].tolist(); rows[b]["vis"] += (i2[:, 0] == 2).flatten(1).sum(1)[mk].tolist()
        rows[b]["nhid"] += nh2[mk].tolist()
res["val_scratch_keep"] = dict(n=int(len(sc)), die_cuts=[float(v) for v in q], bins={
    f"bin{b}": dict(n=int((binid == b).sum()), keep_rate=float(np.mean(rows[b]["keep"])), hidden_chips_median=float(np.median(rows[b]["nhid"])),
                    target_px_median=float(np.median(rows[b]["tgt"])), visible_fail_px_median=float(np.median(rows[b]["vis"])))
    for b in range(3)})

# 6c) 단순 기준의 val 상대 손실 (02 C3, 모델과 무관; y13 열은 학습 전 무작위 모델)
set_seed(0)
m0 = H.HFModel().to(dev)
res["val_baselines_untrained"] = H.diag_val(m0, ds, chips, dev)

# 7) 기존 코드 수정 없음
gs = subprocess.run(["git", "-C", WT, "status", "--short"], capture_output=True, text=True).stdout.split("\n")
gs = [g for g in gs if g.strip()]
res["worktree_status"] = dict(lines=gs, ok=gs == ["?? scripts/hidden_fail.py"])

res["all_ok"] = all(res[k]["ok"] for k in ("roundtrip", "chip_uniform", "chip_vs_orig", "invariants", "memorize64", "worktree_status"))
json.dump(res, open(os.path.join(OUT, "hf_precheck.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
