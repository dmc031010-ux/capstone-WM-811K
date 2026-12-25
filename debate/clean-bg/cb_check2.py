"""clean-bg 추가 검사 (02 C1, C4). 역전파 없음.

C1: 같은 seed·배치 순서로 1 epoch (781 step) 동안 KB OFF / ON 의 합성 출력 비교.
    두 경로의 torch RNG 상태를 따로 유지하며 step 마다 같은 배치로 inject 를 호출.
    - RNG 동기 여부 (step 시작 시 두 상태가 같은지) — estimate_die_grain / snap_mask_to_grain 의 조건부 난수 때문에 어긋날 수 있음
    - grain 이 다른 웨이퍼 비율 (eligible / 나머지), 최종 클래스 차, Clean 비율, 클래스별 합성 마스크 크기
    - 동기 구간에서는 최초 클래스가 같으므로 최종 클래스 차 = <8 재라벨링 차
C4: 라벨 있는 train 웨이퍼 전체에 같은 z 를 계산해 클래스별 z>3 (eligible 규칙) 비율, 불량 수 구간별 none 의 비율.
"""
import json, os, sys, types
W = "C:/Users/annan/umm_cleanbg"; sys.path.insert(0, W)
import numpy as np, torch
from wafer.data import WM811K, CLASSES
from wafer.engine import set_seed
from scripts import clean_bg as CB
import scripts.run_k13_ssl as K

C = "C:/Users/annan/wafer_cache"; OUTD = os.path.dirname(os.path.abspath(__file__))
SUB = f"{C}/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy"; ZP = f"{C}/ver3/clean_bg/z_seed0_subset.npz"
dev = torch.device("cuda"); ds = WM811K(C, size=96, split_seed=0)
sub = np.load(SUB); shapes = np.load(f"{C}/wm811k_shapes_dies.npy"); Z = np.load(ZP)
elig = dict(zip(Z["idx"].tolist(), Z["eligible"].tolist()))
rep = {}

# ---- C1 ----
set_seed(0); coords = K._get_grid_coords(ds.size, dev); rng = np.random.default_rng(0); perm = rng.permutation(sub)
cbg = CB.CleanBG(ZP, sub, shapes, seed=0)
st = {k: (torch.get_rng_state(), torch.cuda.get_rng_state()) for k in ("off", "on")}
grains = {}
real_g = K.estimate_die_grain
def g_hook(x):
    g = real_g(x); grains["last"] = g.clone(); return g
K.estimate_die_grain = g_hook
B = 128; steps = len(sub) // B
acc = dict(sync_steps=0, first_desync=None, n=0, n_el=0, gdiff_el=0, gdiff_other=0, ydiff=0, ydiff_sync=0, n_sync=0,
           clean_off=0, clean_on=0, clean_off_el=0, clean_on_el=0)
msize = {k: np.zeros((7, 2)) for k in ("off", "on")}
for s in range(steps):
    idx = np.sort(perm[s * B:(s + 1) * B]); x = ds.fetch(idx, dev)
    e = torch.as_tensor([elig[i] for i in idx], device=dev)
    sync = all(torch.equal(a, b) for a, b in zip(st["off"], st["on"]))
    out = {}
    for k, xin in (("off", x), ("on", cbg(x, idx))):
        torch.set_rng_state(st[k][0]); torch.cuda.set_rng_state(st[k][1])
        _, y, m = K.inject_synthetic_defects(xin, coords, bg_noise_max=0.04, hard_neg_clean=True)
        out[k] = (y, m, grains["last"]); st[k] = (torch.get_rng_state(), torch.cuda.get_rng_state())
        for c in range(7):
            sel = y == c
            msize[k][c] += [float(m[sel].flatten(1).sum(1).sum()) if sel.any() else 0.0, int(sel.sum())]
    (y0, m0, g0), (y1, m1, g1) = out["off"], out["on"]
    acc["n"] += B; acc["n_el"] += int(e.sum())
    acc["gdiff_el"] += int(((g0 != g1) & e).sum()); acc["gdiff_other"] += int(((g0 != g1) & ~e).sum())
    yd = int((y0 != y1).sum()); acc["ydiff"] += yd
    if sync:
        acc["sync_steps"] += 1; acc["n_sync"] += B; acc["ydiff_sync"] += yd
    elif acc["first_desync"] is None:
        acc["first_desync"] = s
    acc["clean_off"] += int((y0 == 0).sum()); acc["clean_on"] += int((y1 == 0).sum())
    acc["clean_off_el"] += int(((y0 == 0) & e).sum()); acc["clean_on_el"] += int(((y1 == 0) & e).sum())
K.estimate_die_grain = real_g
rep["C1_one_epoch"] = dict(
    steps=steps, sync_steps=acc["sync_steps"], first_desync_step=acc["first_desync"],
    eligible_frac=acc["n_el"] / acc["n"],
    grain_changed_among_eligible=acc["gdiff_el"] / max(1, acc["n_el"]),
    grain_changed_among_other=acc["gdiff_other"] / max(1, acc["n"] - acc["n_el"]),
    final_class_diff_all=acc["ydiff"] / acc["n"],
    final_class_diff_in_synced_steps=acc["ydiff_sync"] / max(1, acc["n_sync"]),
    clean_rate_off=acc["clean_off"] / acc["n"], clean_rate_on=acc["clean_on"] / acc["n"],
    clean_rate_eligible_off=acc["clean_off_el"] / max(1, acc["n_el"]), clean_rate_eligible_on=acc["clean_on_el"] / max(1, acc["n_el"]),
    class_counts_off=msize["off"][:, 1].astype(int).tolist(), class_counts_on=msize["on"][:, 1].astype(int).tolist(),
    mean_mask_px_off=[round(a / b, 1) if b else None for a, b in msize["off"]],
    mean_mask_px_on=[round(a / b, 1) if b else None for a, b in msize["on"]],
)
print(json.dumps(rep["C1_one_epoch"], indent=1))

# ---- C4 ----
tr = ds.train
r = CB.compute_z(ds, tr, shapes, dev, seed=0)
lab = ds.labels[tr]; okv = ~r["big"]
by = {}
for c, name in enumerate(CLASSES):
    sel = lab == c
    by[name] = dict(n=int(sel.sum()), eligible=float(r["eligible"][sel].mean()), big=float(r["big"][sel].mean()),
                    nfail_lt4=float((okv & (r["nfail"] < 4))[sel].mean()))
nb = {}
none = lab == CLASSES.index("none")
for lo, hi in ((4, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)):
    sel = none & okv & (r["nfail"] >= lo) & (r["nfail"] < hi)
    nb[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = dict(n=int(sel.sum()), eligible=float(r["eligible"][sel].mean()) if sel.any() else None)
rep["C4_train_labels"] = dict(by_class=by, none_by_nfail=nb, ssl_subset_eligible=float(Z["eligible"].mean()))
print(json.dumps(rep["C4_train_labels"], indent=1))
json.dump(rep, open(os.path.join(OUTD, "cb_check2.json"), "w", encoding="utf-8"), indent=2)
