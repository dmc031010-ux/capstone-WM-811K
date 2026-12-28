import os, sys, time
sys.path.insert(0, r"F:\umm_export\capstone-WM-811K")
import numpy as np
import torch
from scipy import ndimage
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"DEVICE={dev}", flush=True)

ds = WM811K(r"F:\umm_export\umm_models\wafer_cache", size=96, split_seed=0)
fr = np.load(r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
sh = np.load(r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")  # (N, 3): h, w, dies
dies = sh[:, 2]

def load_model(path):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev, weights_only=True))
    m.eval()
    return m

r0_paths = [rf"F:\umm_export\umm_models\wafer_cache\dual_metric_ft\p0.05\seed{s}\dm_b0_best.pt" for s in (0, 1, 2)]
r1_paths = [rf"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid\seed{s}\wmr131k_rzp_diegrid_best.pt" for s in (0, 1, 2)]

# ============================================================================
# PART 1: EMPTY-WAFER COLLAPSE AUTOPSY (R0 vs R1, seeds 0,1,2)
# ============================================================================
print("\n" + "=" * 78)
print("PART 1: EMPTY-WAFER COLLAPSE AUTOPSY (R0 No-SSL vs R1 diegrid SymTwin)")
print("=" * 78, flush=True)

rng = np.random.default_rng(0)
u_idx = ds.unlabeled
u_zero = u_idx[fr[u_idx] == 0.0]
sub_zero = rng.choice(u_zero, size=min(2000, len(u_zero)), replace=False)

# Also sample 2000 labeled train 'none' wafers (fr > 0.02) and their zeroed-fail twins!
tr_none = ds.train[(ds.labels[ds.train] == 8) & (fr[ds.train] > 0.02)]
sub_none = rng.choice(tr_none, size=min(2000, len(tr_none)), replace=False)

@torch.no_grad()
def inspect_empty(model, idx, force_zero_fail=False):
    logits_l, feats_l, f6_std_l, f6_mean_l = [], [], [], []
    # Also decompose zpool into glob (0:18), in (18:24), mid (24:30), out (30:36)
    zraw_l = []
    for i in range(0, len(idx), 256):
        raw = ds.fetch(idx[i:i+256], dev)  # {0, 1, 2}
        if force_zero_fail:
            raw = torch.where(raw == 2, torch.ones_like(raw), raw)
        x = wm.to_input(raw)
        f6, _, _ , _ = model.body(x)
        zraw = model.zpool(f6, x)
        feat = model.norm(zraw)
        log = model.fc(feat)
        logits_l.append(log.cpu().numpy())
        feats_l.append(feat.cpu().numpy())
        zraw_l.append(zraw.cpu().numpy())
        f6_mean_l.append(f6.mean(dim=(1,2,3)).cpu().numpy())
        f6_std_l.append(f6.std(dim=(1,2,3)).cpu().numpy())
    return (
        np.concatenate(logits_l),
        np.concatenate(feats_l),
        np.concatenate(zraw_l),
        np.concatenate(f6_mean_l),
        np.concatenate(f6_std_l),
    )

for tag, paths in [("R0 nossl  ", r0_paths), ("R1 diegrid", r1_paths)]:
    print(f"\n--- {tag} ---", flush=True)
    for s in (0, 1, 2):
        m = load_model(paths[s])
        log_z, feat_z, zraw_z, f6m_z, f6s_z = inspect_empty(m, sub_zero, force_zero_fail=False)
        log_nz, feat_nz, _, _, _ = inspect_empty(m, sub_none, force_zero_fail=True)
        log_n, feat_n, zraw_n, _, _ = inspect_empty(m, sub_none, force_zero_fail=False)

        pz = log_z.argmax(1)
        pnz = log_nz.argmax(1)
        pn = log_n.argmax(1)
        top_c_z = [(CLASSES[c], int((pz == c).sum())) for c in range(9) if (pz == c).sum() >= 20]
        top_c_nz = [(CLASSES[c], int((pnz == c).sum())) for c in range(9) if (pnz == c).sum() >= 20]

        # Breakdown by die_count (<1200 vs >=1200) on true fr==0
        sm = dies[sub_zero] < 1200
        lg = ~sm
        sm_def = (pz[sm] != 8).mean() * 100
        lg_def = (pz[lg] != 8).mean() * 100

        # Logit breakdown: bias vs W@feat (glob 0:18 vs zones 18:36) for top hallucinated class vs none
        W = m.fc.weight.detach().cpu().numpy()  # (9, 36)
        b = m.fc.bias.detach().cpu().numpy()    # (9,)
        # Compare Scratch (6) - none (8) on fr==0
        dw = W[6] - W[8]
        db = b[6] - b[8]
        c_glob = (feat_z[:, :18] @ dw[:18]).mean()
        c_zone = (feat_z[:, 18:] @ dw[18:]).mean()
        # Same on normal none
        cn_glob = (feat_n[:, :18] @ dw[:18]).mean()
        cn_zone = (feat_n[:, 18:] @ dw[18:]).mean()

        # Check f6 channel activation variance & LayerNorm scale on fr==0 vs normal none
        zraw_std_z = zraw_z.std(axis=1).mean()
        zraw_std_n = zraw_n.std(axis=1).mean()

        print(
            f"  s{s} | true_fr0 defect%={(pz!=8).mean()*100:5.1f}% (Sm={sm_def:5.1f}% Lg={lg_def:5.1f}%) {top_c_z}\n"
            f"     | none_zeroed defect%={(pnz!=8).mean()*100:5.1f}% {top_c_nz} | real_none defect%={(pn!=8).mean()*100:4.1f}%\n"
            f"     | z_S-z_N on fr0: total={(log_z[:,6]-log_z[:,8]).mean():+.2f} = bias({db:+.2f}) + glob({c_glob:+.2f}) + zone({c_zone:+.2f}) "
            f"[on real_none: {(log_n[:,6]-log_n[:,8]).mean():+.2f} = {db:+.2f} + {cn_glob:+.2f} + {cn_zone:+.2f}]\n"
            f"     | zraw_std(before LN): fr0={zraw_std_z:.3f} vs real_none={zraw_std_n:.3f} | f6_std(fr0)={f6s_z.mean():.3f}",
            flush=True,
        )

# ============================================================================
# PART 2: R1 HIDDEN-TRAIN ERROR AUTOPSY (ZERO VAL/TEST LEAKAGE)
# ============================================================================
print("\n" + "=" * 78)
print("PART 2: R1 HIDDEN-TRAIN ERROR AUTOPSY (common unseen labeled train)")
print("=" * 78, flush=True)

# Find labeled train indices excluded from ALL 3 seeds' 5% train splits
lab_union = set()
for s in (0, 1, 2):
    lab_s = ds.labeled_subset(0.05, seed=s)
    lab_union.update(lab_s.tolist())
hid_idx = np.array([i for i in ds.train if i not in lab_union], dtype=np.int64)
hid_y = ds.labels[hid_idx]
print(f"Common hidden labeled train: N={len(hid_idx)} (none={(hid_y==8).sum()}, Scratch={(hid_y==6).sum()}, Loc={(hid_y==4).sum()}, Edge-Loc={(hid_y==2).sum()})", flush=True)

@torch.no_grad()
def infer_probs(model, idx, bs=512):
    ps = []
    for i in range(0, len(idx), bs):
        x = wm.to_input(ds.fetch(idx[i:i+bs], dev))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            p = torch.softmax(model(x).float(), dim=1)
        ps.append(p.cpu().numpy())
    return np.concatenate(ps)

probs_r1 = []
for s in (0, 1, 2):
    m = load_model(r1_paths[s])
    probs_r1.append(infer_probs(m, hid_idx))
probs_r1 = np.stack(probs_r1, axis=0)  # (3, N, 9)
preds_r1 = probs_r1.argmax(2)          # (3, N)
confs_r1 = probs_r1.max(2)             # (3, N)

# Check 3-seed agreement on major error types!
def analyze_pair(true_c, pred_c, name):
    m_true = (hid_y == true_c)
    hits = (preds_r1[:, m_true] == pred_c)  # (3, n_true)
    cnt = hits.sum(axis=0)  # 0, 1, 2, 3
    n1 = int((cnt == 1).sum())
    n2 = int((cnt == 2).sum())
    n3 = int((cnt == 3).sum())
    mean_per_seed = hits.sum(axis=1).mean()
    # Confidence of 3/3 agreed errors
    idx_3 = hid_idx[m_true][cnt == 3]
    conf_3 = confs_r1[:, m_true][:, cnt == 3].mean() if n3 > 0 else 0.0
    hi90_3 = (confs_r1[:, m_true][:, cnt == 3].mean(0) >= 0.90).mean() * 100 if n3 > 0 else 0.0
    print(f"  {name:18s} | mean/seed={mean_per_seed:6.1f} | agree 1/3={n1:4d}, 2/3={n2:4d}, 3/3={n3:4d} (3/3 share of errors={n3/max(1,mean_per_seed)*100:4.1f}%) | 3/3 conf={conf_3:.3f} (>=.90: {hi90_3:4.1f}%)", flush=True)
    return idx_3

print("\n--- 3-Seed Agreement on R1 Errors (Hidden Train) ---", flush=True)
fp_n_s  = analyze_pair(8, 6, "none -> Scratch")
fn_s_n  = analyze_pair(6, 8, "Scratch -> none")
fp_n_el = analyze_pair(8, 2, "none -> Edge-Loc")
fn_el_n = analyze_pair(2, 8, "Edge-Loc -> none")
fp_n_l  = analyze_pair(8, 4, "none -> Loc")
fn_l_n  = analyze_pair(4, 8, "Loc -> none")
tp_s    = analyze_pair(6, 6, "Scratch -> Scratch")
tp_el   = analyze_pair(2, 2, "Edge-Loc -> Edge-Loc")
tp_l    = analyze_pair(4, 4, "Loc -> Loc")
tn_n    = hid_idx[(hid_y == 8) & (preds_r1 == 8).all(0)]

# Physical geometry profiling on up to 400 wafers per group
def geom_profile(idx_arr, label):
    if len(idx_arr) == 0:
        print(f"  {label:20s} | N=0")
        return
    sub = rng.choice(idx_arr, size=min(400, len(idx_arr)), replace=False)
    maps = ds.fetch(sub, torch.device("cpu")).numpy()[:, 0]  # (n, 96, 96) in {0,1,2}
    frs = fr[sub]
    ds_cnt = dies[sub]
    n_fail, n_comp, max_comp, iso_frac, elong, r_mean, r_std = [], [], [], [], [], [], []
    yy_g, xx_g = np.meshgrid(np.linspace(-1, 1, 96), np.linspace(-1, 1, 96), indexing="ij")
    rr_g = np.sqrt(xx_g**2 + yy_g**2)
    struct = np.ones((3, 3), dtype=int)
    for mp in maps:
        fm = (mp == 2)
        nf = int(fm.sum())
        n_fail.append(nf)
        if nf == 0:
            n_comp.append(0); max_comp.append(0); iso_frac.append(0.0); elong.append(1.0); r_mean.append(0.0); r_std.append(0.0)
            continue
        lbl, nc = ndimage.label(fm, structure=struct)
        sizes = np.bincount(lbl.ravel())[1:]
        n_comp.append(nc)
        mc = int(sizes.max())
        max_comp.append(mc)
        iso_frac.append(float((sizes == 1).sum()) / max(1, nf))
        # Elongation of largest component
        if mc >= 3:
            ys, xs = np.where(lbl == (np.argmax(sizes) + 1))
            pts = np.stack([ys - ys.mean(), xs - xs.mean()], axis=1)
            ev = np.linalg.eigvalsh(pts.T @ pts / len(pts))
            elong.append(float(np.sqrt((ev[1] + 1e-3) / (ev[0] + 1e-3))))
        else:
            elong.append(1.0)
        rs = rr_g[fm]
        r_mean.append(float(rs.mean()))
        r_std.append(float(rs.std()))
    print(
        f"  {label:20s} (N={len(idx_arr):5d}) | fr={np.median(frs):.4f} | Sm<1200={(ds_cnt<1200).mean()*100:4.1f}% | "
        f"fail_px={np.median(n_fail):5.0f} | maxCC={np.median(max_comp):4.0f} | nCC={np.median(n_comp):4.0f} | "
        f"iso%={np.median(iso_frac)*100:4.1f}% | elong={np.median(elong):4.2f} | r={np.median(r_mean):.2f}±{np.median(r_std):.2f}",
        flush=True,
    )

print("\n--- Physical Geometry Profile (3/3 Agreed Groups on Hidden Train) ---", flush=True)
geom_profile(tn_n,    "TN none->none")
geom_profile(fp_n_s,  "FP none->Scratch")
geom_profile(tp_s,    "TP Scratch->Scratch")
geom_profile(fn_s_n,  "FN Scratch->none")
geom_profile(fp_n_el, "FP none->Edge-Loc")
geom_profile(tp_el,   "TP Edge-Loc->EL")
geom_profile(fn_el_n, "FN Edge-Loc->none")
geom_profile(fp_n_l,  "FP none->Loc")
geom_profile(tp_l,    "TP Loc->Loc")
geom_profile(fn_l_n,  "FN Loc->none")

# Also check: how many 3/3 agreed FP none->Scratch have EXACTLY SAME fail_ratio / shape as TP Scratch, or are in specific wafer layouts (h,w)?
print("\n--- Top Wafer Shapes (h,w) in 3/3 FP none->Scratch vs TN none ---", flush=True)
for tag, arr in [("FP none->Scratch", fp_n_s), ("FN Scratch->none", fn_s_n), ("TP Scratch", tp_s), ("TN none", tn_n)]:
    if len(arr) == 0:
        continue
    hw = [tuple(x) for x in sh[arr, :2]]
    vals, cnts = np.unique(hw, axis=0, return_counts=True)
    order = np.argsort(-cnts)[:5]
    top5 = [(f"{int(vals[i][0])}x{int(vals[i][1])}", f"{cnts[i]/len(arr)*100:.1f}%") for i in order]
    print(f"  {tag:18s}: {top5}", flush=True)

print(f"\nAutopsy complete in {time.time() - t0:.1f}s", flush=True)
