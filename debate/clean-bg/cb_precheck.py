"""clean-bg 학습 전 검사 (학습 없음). 실패하면 exit 1.

1. 격자 왕복: from_grid(to_grid(x96)) == x96  (h,w<=96 인 SSL 웨이퍼 전부)
2. 섞기 전후 격자의 불량 개수·유효 칩 영역 동일, 값 {0,1,2}, 96 해상도의 웨이퍼 영역 (x>0) 동일 (eligible 전부, 1회)
3. --clean_bg 끔: 수정 전 (b5fe8ef + label_seed 패치) 과 첫 3 step 의 입력 배치·합성 결과가 같음 (같은 seed)
   --clean_bg 켬: 합성 클래스·마스크가 끔과 같고 (섞기 난수 분리), 바뀐 웨이퍼는 eligible 뿐
4. z>3 비율 기록, 섞기 전후 예시 그림 저장
"""
import json, os, sys, types
W = "C:/Users/annan/umm_cleanbg"
sys.path.insert(0, W)
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wafer.data import WM811K
from scripts import clean_bg as CB

C = "C:/Users/annan/wafer_cache"
SUB = f"{C}/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy"
ZP = f"{C}/ver3/clean_bg/z_seed0_subset.npz"
OUTD = os.path.dirname(os.path.abspath(__file__))
SCR = sys.argv[1]  # scratch dir for dummy ckpt
dev = torch.device("cuda")
ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB); shapes = np.load(f"{C}/wm811k_shapes_dies.npy"); Z = np.load(ZP)
rep = {}; ok = True

# 1. round trip
hw = shapes[sub, :2]; big = (hw[:, 0] > 96) | (hw[:, 1] > 96); bad = 0; n = 0
for h, w in sorted({(int(a), int(b)) for a, b in hw[~big]}):
    pos = np.nonzero((hw[:, 0] == h) & (hw[:, 1] == w))[0]
    for s0 in range(0, len(pos), 512):
        x = ds.fetch(sub[pos[s0:s0 + 512]], dev)[:, 0]
        bad += int((CB.from_grid(CB.to_grid(x, h, w), h, w) != x).flatten(1).any(1).sum()); n += len(x)
rep["roundtrip"] = dict(n=n, mismatched=bad); ok &= bad == 0

# 2. shuffle invariants (eligible all, once)
cbg = CB.CleanBG(ZP, sub, shapes, seed=0)
el = Z["idx"][Z["eligible"]]; bad2 = 0; changed = 0; zr = []
for s0 in range(0, len(el), 128):
    idx = np.sort(el[s0:s0 + 128]); x = ds.fetch(idx, dev); y = cbg(x, idx)
    for b, i in enumerate(idx):
        h, w = (int(v) for v in shapes[i, :2])
        g0, g1 = CB.to_grid(x[b, 0], h, w), CB.to_grid(y[b, 0], h, w)
        same = int((g0 > 1.5).sum()) == int((g1 > 1.5).sum()) and torch.equal(g0 > 0.5, g1 > 0.5) \
            and torch.equal(x[b, 0] > 0.5, y[b, 0] > 0.5) and set(torch.unique(y[b, 0]).tolist()) <= {0.0, 1.0, 2.0}
        bad2 += not same; changed += not torch.equal(g0, g1)
rep["shuffle"] = dict(n=len(el), invariant_fail=bad2, changed=changed); ok &= bad2 == 0
# z after one shuffle (sample 2000, same z procedure)
rs = np.random.default_rng(1).choice(el, 2000, replace=False)
zz = CB.compute_z(types.SimpleNamespace(fetch=lambda i, d: cbg(ds.fetch(np.sort(i), d), np.sort(i))), np.sort(rs), shapes, dev, seed=5)
rep["z_after_shuffle_sample2000"] = dict(mean=float(np.nanmean(zz["z"])), frac_gt3=float((zz["z"] > 3).mean()))

# 3. off == pre-modification; on keeps synthetic classes
import scripts.run_k13_ssl as NEW
import scripts._orig_k13_tmp as OLD
def capture(mod, clean):
    cap = []
    real = mod.inject_synthetic_defects
    def hook(x, *a, **k):
        out = real(x, *a, **k); cap.append((x.clone(), [o.clone() for o in out]))
        if len(cap) == 3: raise StopIteration
        return out
    mod.inject_synthetic_defects = hook
    args = types.SimpleNamespace(seed=0, batch_size=128, ssl_epochs=50, ssl_lr=1e-3, arch="resnet18", no_resume=True,
                                 bg_noise_max=0.04, loc_weight=1.0, sym_weight=1.0, con_weight=0.25, mask_ratio=0.35,
                                 clean_bg=clean, clean_bg_z=ZP, dies=f"{C}/wm811k_shapes_dies.npy")
    try:
        mod.pretrain_k13("synth_hn", ds, sub, args, dev, os.path.join(SCR, f"dummy_{mod.__name__}_{clean}.pt"))
    except StopIteration:
        pass
    mod.inject_synthetic_defects = real
    return cap
o, nf, nt = capture(OLD, False), capture(NEW, False), capture(NEW, True)
eq_off = all(torch.equal(a[0], b[0]) and all(torch.equal(u, v) for u, v in zip(a[1], b[1])) for a, b in zip(o, nf))
same_y = all(torch.equal(a[1][1], b[1][1]) for a, b in zip(nf, nt))
rng = np.random.default_rng(0); perm = rng.permutation(sub)
elig = dict(zip(Z["idx"].tolist(), Z["eligible"].tolist())); only_elig = True; nchg = 0
for s, (a, b) in enumerate(zip(nf, nt)):
    idx = np.sort(perm[s * 128:(s + 1) * 128])
    diff = (a[0] != b[0]).flatten(1).any(1).cpu().numpy()
    nchg += int(diff.sum()); only_elig &= all(elig[i] for i in idx[diff])
rep["batch_check_3steps"] = dict(off_equals_original=eq_off, on_same_synth_class=same_y, on_changed_only_eligible=bool(only_elig), on_changed_wafers=nchg)
ok &= eq_off and same_y and only_elig

# 4. rates + figures
okv = ~Z["big"]
rep["rates"] = dict(n=int(len(sub)), big_hw_gt96=float(Z["big"].mean()), nfail_lt4=float((okv & (Z["nfail"] < 4)).mean()),
                    eligible_z_gt3=float(Z["eligible"].mean()), z_gt3_among_valid_nfail4=float(Z["eligible"].sum() / (okv & (Z["nfail"] >= 4)).sum()))
ex = np.random.default_rng(3).choice(el, 8, replace=False); ex = np.sort(ex)
x = ds.fetch(ex, dev); y = CB.CleanBG(ZP, sub, shapes, seed=11)(x, ex)
zmap = dict(zip(Z["idx"].tolist(), Z["z"].tolist()))
fig, ax = plt.subplots(2, 8, figsize=(20, 5.4))
for j in range(8):
    for r, t in enumerate((x, y)):
        ax[r, j].imshow(t[j, 0].cpu().numpy(), cmap="viridis", vmin=0, vmax=2, interpolation="nearest"); ax[r, j].axis("off")
    ax[0, j].set_title(f"z={zmap[int(ex[j])]:.1f} {shapes[ex[j],0]}x{shapes[ex[j],1]}", fontsize=9)
ax[0, 0].text(-20, 48, "before", rotation=90, va="center"); ax[1, 0].text(-20, 48, "after", rotation=90, va="center")
plt.tight_layout(); plt.savefig(os.path.join(OUTD, "cb_examples.png"), dpi=80); plt.close()
plt.figure(figsize=(6, 3.5)); zv = Z["z"][okv & (Z["nfail"] >= 4)]
plt.hist(np.clip(zv, -5, 40), bins=90); plt.axvline(3, color="r"); plt.xlabel("z (clipped to [-5,40])"); plt.ylabel("wafers")
plt.title(f"SSL subset z (valid, nfail>=4, n={len(zv)}); z>3 = {rep['rates']['eligible_z_gt3']:.3f} of all")
plt.tight_layout(); plt.savefig(os.path.join(OUTD, "cb_z_hist.png"), dpi=80); plt.close()
rep["all_ok"] = bool(ok)
json.dump(rep, open(os.path.join(OUTD, "cb_precheck.json"), "w", encoding="utf-8"), indent=2)
print(json.dumps(rep, indent=1)); sys.exit(0 if ok else 1)
