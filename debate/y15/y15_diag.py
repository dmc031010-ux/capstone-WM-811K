"""y15 학습 전 진단 (02 C2·C4 대응, 판정·학습에 쓰지 않음). GPU 사용.

python -X utf8 debate/y15/y15_diag.py → debate/y15/y15_diag.json
A) 합성 과제 변화 (C2): 숨긴 웨이퍼에서 숨기기 전후 die grain 추정이 바뀌는 비율, 불량 픽셀 감소율 (50 배치)
B) 공유 인코더 기울기 (C4): ON 학습 0 / 200 / 400 step 에서 ||∇L_synth||, ||0.2 ∇L_hf||, 코사인 (인코더 파라미터)
C) 일반화 (C4): 400 step 뒤 SSL 부분집합에 없는 비라벨 웨이퍼 2,560장에서 숨김 상대 NLL vs 균등 (0)·반경 R·거리 D(τ=2/4/8)
"""
import json, os, sys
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
dev = torch.device("cuda")
ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB)
coords = NEW._get_grid_coords(ds.size, dev)
chips = HF.ChipIndex(np.load(DIES), dev)
res = {}


def make_on(x, idx):
    m_hid, n_hid, _ = HF.hide_chips(x, chips.cid(idx))
    sel = torch.rand(len(idx), device=dev) < NEW.HF_WAFER_FRAC
    xh = torch.where(sel.view(-1, 1, 1, 1), m_hid, x)
    n_hid = torch.where(sel, n_hid, torch.zeros_like(n_hid))
    xr, ys, am, hid = NEW.inject_synthetic_defects(xh, coords, bg_noise_max=0.04, hard_neg_clean=True, hide_fail=True)
    cand = (xr[:, 0] > 0.5) & (xr[:, 0] < 1.5)
    tgt = hid & cand
    keep = (n_hid >= HF.MIN_HID) & (tgt.flatten(1).sum(1) >= 1)
    return xr, ys, am, hid, cand, tgt, keep, sel, n_hid, m_hid


# A) grain 변화 (회전 전 맵에서 비교: 숨기기 전 x vs 숨긴 뒤 3→1)
set_seed(0); perm = np.random.default_rng(11).permutation(sub)
g_same = g_n = 0; f_before = f_after = 0; g_diff_by = {"chips<1200": [0, 0], "chips>=1200": [0, 0]}
dies_all = np.load(DIES)[:, 2]
for s in range(50):
    idx = np.sort(perm[s * 128:(s + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        m_hid, n_hid, _ = HF.hide_chips(x, chips.cid(idx))
        xh = torch.where(m_hid > 2.5, torch.ones_like(m_hid), m_hid)
        g0 = NEW.estimate_die_grain(x); g1 = NEW.estimate_die_grain(xh)
    w = (n_hid >= 1).cpu().numpy()
    d = (g0 != g1).cpu().numpy()
    g_n += int(w.sum()); g_same += int((~d & w).sum())
    for b, cm in (("chips<1200", dies_all[idx] < 1200), ("chips>=1200", dies_all[idx] >= 1200)):
        g_diff_by[b][0] += int((d & w & cm).sum()); g_diff_by[b][1] += int((w & cm).sum())
    f_before += int((x[:, 0] > 1.5)[torch.as_tensor(w, device=dev)].sum()); f_after += int((xh[:, 0] > 1.5)[torch.as_tensor(w, device=dev)].sum())
res["task_shift"] = dict(note="hidden wafers (>=1 hidden chip) only; grain via estimate_die_grain before/after hiding (pre-rotation)",
                         n=g_n, grain_changed_frac=1 - g_same / max(g_n, 1),
                         grain_changed_by_chips={b: dict(changed=v[0], n=v[1], frac=v[0] / max(v[1], 1)) for b, v in g_diff_by.items()},
                         fail_px_remaining_frac=f_after / max(f_before, 1))

# B) 기울기, C) 일반화
set_seed(0)
model = NEW.SynthSSLModel("resnet18", use_hf_dec=True).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4); scaler = torch.amp.GradScaler()
enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
perm = np.random.default_rng(3).permutation(sub)
grads = []


def losses(xr, ys, am, cand, tgt, keep):
    tl = F.max_pool2d(am.unsqueeze(1), kernel_size=16, stride=16).squeeze(1)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        cl, lo, hl = model(to_input(xr))
    l_syn = F.cross_entropy(cl.float(), ys) + F.binary_cross_entropy_with_logits(lo.float(), tl) + NEW._dice_loss_from_logits(lo.float(), tl)
    nll, _ = HF.hf_nll(hl.float(), tgt, cand)
    return l_syn, nll[keep].mean()


for s_ in range(401):
    idx = np.sort(perm[s_ * 128:(s_ + 1) * 128]); x = ds.fetch(idx, dev)
    with torch.no_grad():
        xr, ys, am, hid, cand, tgt, keep, sel, n_hid, _ = make_on(x, idx)
    if s_ in (0, 200, 400):
        model.train()
        l_syn, l_hf = losses(xr, ys, am, cand, tgt, keep)
        g1 = torch.autograd.grad(l_syn, enc_params, retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(NEW.HF_WEIGHT * l_hf, enc_params, allow_unused=True)
        v1 = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(g1, enc_params)])
        v2 = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for g, p in zip(g2, enc_params)])
        grads.append(dict(step=s_, l_synth=float(l_syn), l_hf=float(l_hf), norm_synth=float(v1.norm()), norm_0p2_hf=float(v2.norm()),
                          ratio_hf_over_synth=float(v2.norm() / v1.norm().clamp_min(1e-12)), cosine=float(F.cosine_similarity(v1, v2, dim=0))))
        if s_ == 400:
            break
    model.train()
    l_syn, l_hf = losses(xr, ys, am, cand, tgt, keep)
    loss = l_syn + NEW.HF_WEIGHT * l_hf
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
res["grad_encoder"] = dict(note="unscaled fp32-cast losses under autocast; encoder params only; step = optimizer steps done", rows=grads)

model.eval()
insub = np.zeros(len(ds.labels), bool); insub[sub] = True
unl = ds.unlabeled  # labels < 0 (라벨 없는 웨이퍼만)
pool = np.sort(np.random.default_rng(7).choice(unl[~insub[unl]], 2560, replace=False))
names = ["model", "R_radial", "D_tau2", "D_tau4", "D_tau8"]
rel_all = {k: [] for k in names}
set_seed(20261226)
for s0 in range(0, len(pool), 128):
    idx = pool[s0:s0 + 128]; x = ds.fetch(idx, dev)
    with torch.no_grad():
        xr, ys, am, hid, cand, tgt, keep, sel, n_hid, _ = make_on(x, idx)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, _, hl = model(to_input(xr))
        lg = {"model": hl.float(), "R_radial": HF._radial_logit(xr)}
        for t in (2, 4, 8):
            lg[f"D_tau{t}"] = HF._dist_logit(xr, float(t))
        for k in names:
            _, rel = HF.hf_nll(lg[k], tgt, cand)
            rel_all[k].append(rel[keep].cpu().numpy())
res["heldout_unlabeled_400step"] = dict(note="SSL-subset-excluded unlabeled wafers (labels<0); relative NLL (0 = uniform over candidates), kept wafers only",
                                        n_pool=int(len(pool)), n_kept=int(sum(len(v) for v in rel_all["model"])),
                                        rel_mean={k: float(np.concatenate(v).mean()) for k, v in rel_all.items()})
json.dump(res, open(os.path.join(OUT, "y15_diag.json"), "w", encoding="utf8"), indent=2, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
