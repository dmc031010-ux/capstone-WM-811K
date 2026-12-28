import glob, os, sys, time
sys.path.insert(0, r"F:\umm_export\capstone-WM-811K")
import numpy as np
import torch
import torch.nn as nn
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"DEVICE={dev}", flush=True)

ds = WM811K(r"F:\umm_export\umm_models\wafer_cache", size=96, split_seed=0)
fr = np.load(r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
sh = np.load(r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
dies = sh[:, 2]
rng = np.random.default_rng(0)

# ============================================================================
# TRACK 1: LayerNorm Low-Signal Singularity across Architectures + Damped-LN Check
# ============================================================================
print("\n" + "=" * 78)
print("TRACK 1: LayerNorm Singularity across Architectures & Damped-LN Counterfactual")
print("=" * 78, flush=True)

u_zero = ds.unlabeled[fr[ds.unlabeled] == 0.0]
sub_zero = rng.choice(u_zero, size=500, replace=False)
tr_none = ds.train[(ds.labels[ds.train] == 8) & (fr[ds.train] > 0.02)]
sub_none = rng.choice(tr_none, size=500, replace=False)

def check_arch_models(label, arch, paths):
    has_ln = any(isinstance(mod, nn.LayerNorm) for mod in wm.build_model(arch, NUM_CLASSES).modules())
    rates = []
    for p in paths:
        if not os.path.exists(p):
            continue
        m = wm.build_model(arch, NUM_CLASSES).to(dev)
        m.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
        m.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(sub_zero), 256):
                x = wm.to_input(ds.fetch(sub_zero[i:i+256], dev))
                preds.append(m(x).argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        rates.append((preds != 8).mean() * 100)
    print(f"  {label:24s} | has_LN={str(has_ln):5s} | fr0 defect% per seed = {[round(r,1) for r in rates]}", flush=True)

check_arch_models("wmr131k_rzp No-SSL", "wmr131k_rzp", [rf"F:\umm_export\umm_models\wafer_cache\dual_metric_ft\p0.05\seed{s}\dm_b0_best.pt" for s in (0,1,2)])
check_arch_models("wmr131k_rzp diegrid", "wmr131k_rzp", [rf"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid\seed{s}\wmr131k_rzp_diegrid_best.pt" for s in (0,1,2)])
check_arch_models("resnet18_l3 No-SSL", "resnet18_l3", [rf"F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18_l3\p0.05\seed{s}\resnet18_l3_nossl_best.pt" for s in (0,1,2)])
check_arch_models("resnet18_l3 SymTwin", "resnet18_l3", [rf"F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18_l3\p0.05\seed{s}\resnet18_l3_symtwin_best.pt" for s in (0,1,2)])
check_arch_models("resnet18 No-SSL", "resnet18", [rf"F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18\p0.05\seed{s}\resnet18_nossl_best.pt" for s in (0,1,2)])
check_arch_models("resnet18 SymTwin", "resnet18", [rf"F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18\p0.05\seed{s}\resnet18_symtwin_best.pt" for s in (0,1,2)])

# Zero-cost counterfactual: what if LayerNorm denominator uses sqrt(var + tau^2) on R0 s1/s2 and R1 s1?
print("\n--- Track 1 Counterfactual: Damped LayerNorm (eps -> tau^2) at inference ONLY ---", flush=True)
for tag, p in [
    ("R0 s1 (collapsed 100%)", r"F:\umm_export\umm_models\wafer_cache\dual_metric_ft\p0.05\seed1\dm_b0_best.pt"),
    ("R0 s2 (collapsed 99.9%)", r"F:\umm_export\umm_models\wafer_cache\dual_metric_ft\p0.05\seed2\dm_b0_best.pt"),
    ("R1 s1 (Lg 29.7% col.)", r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid\seed1\wmr131k_rzp_diegrid_best.pt"),
]:
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(dev)
    m.load_state_dict(torch.load(p, map_location=dev, weights_only=True))
    m.eval()
    orig_eps = m.norm.eps
    res = []
    for tau in (0.0, 0.25, 0.5, 1.0):
        m.norm.eps = orig_eps if tau == 0.0 else tau * tau
        with torch.no_grad():
            pz = np.concatenate([m(wm.to_input(ds.fetch(sub_zero[i:i+256], dev))).argmax(1).cpu().numpy() for i in range(0, len(sub_zero), 256)])
            pn = np.concatenate([m(wm.to_input(ds.fetch(sub_none[i:i+256], dev))).argmax(1).cpu().numpy() for i in range(0, len(sub_none), 256)])
        res.append(f"tau={tau}: fr0={(pz!=8).mean()*100:.1f}%/none={(pn!=8).mean()*100:.1f}%")
    print(f"  {tag:24s} | " + " | ".join(res), flush=True)

# ============================================================================
# TRACK 2 & 3: Hidden-Train Headroom, Small-Wafer Size Bias, & Variance Analysis
# ============================================================================
print("\n" + "=" * 78)
print("TRACK 2 & 3: Size-Bias Cause & Seed-Variance Headroom on 118K Hidden Train")
print("=" * 78, flush=True)

# 2A. Check class x Small<1200 distribution in 5% labeled train (seed 0)
lab0 = ds.labeled_subset(0.05, seed=0)
print("\n--- 5% Train (seed 0) Small<1200% by Class ---", flush=True)
for c in range(NUM_CLASSES):
    ix = lab0[ds.labels[lab0] == c]
    sm_pct = (dies[ix] < 1200).mean() * 100
    print(f"  {CLASSES[c]:10s}: N={len(ix):4d} | Small<1200={sm_pct:5.1f}% | median_dies={np.median(dies[ix]):6.0f}", flush=True)

# Common hidden train
lab_union = set()
for s in (0, 1, 2):
    lab_union.update(ds.labeled_subset(0.05, seed=s).tolist())
hid_idx = np.array([i for i in ds.train if i not in lab_union], dtype=np.int64)
hid_y = ds.labels[hid_idx]
hid_sm = dies[hid_idx] < 1200

@torch.no_grad()
def infer_probs(model, idx, bs=512):
    ps = []
    for i in range(0, len(idx), bs):
        x = wm.to_input(ds.fetch(idx[i:i+bs], dev))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            p = torch.softmax(model(x).float(), dim=1)
        ps.append(p.cpu().numpy())
    return np.concatenate(ps)

def macro_and_s(y_true, y_pred):
    f1s = []
    for c in range(NUM_CLASSES):
        tp = ((y_true == c) & (y_pred == c)).sum()
        fp = ((y_true != c) & (y_pred == c)).sum()
        fn = ((y_true == c) & (y_pred != c)).sum()
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s)), f1s

r1_paths = [rf"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid\seed{s}\wmr131k_rzp_diegrid_best.pt" for s in (0, 1, 2)]
probs = []
for s in (0, 1, 2):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(dev)
    m.load_state_dict(torch.load(r1_paths[s], map_location=dev, weights_only=True))
    m.eval()
    probs.append(infer_probs(m, hid_idx))
probs = np.stack(probs, 0)  # (3, N, 9)
preds = probs.argmax(2)

# Track 2B: R1 Small vs Large per-class F1 on hidden train
print("\n--- Track 2: R1 Hidden-Train F1 Stratified by Small<1200 vs Large>=1200 (3-seed mean) ---", flush=True)
sm_f1_all, lg_f1_all, all_f1_all = [], [], []
for s in (0, 1, 2):
    _, f_all = macro_and_s(hid_y, preds[s])
    _, f_sm  = macro_and_s(hid_y[hid_sm], preds[s][hid_sm])
    _, f_lg  = macro_and_s(hid_y[~hid_sm], preds[s][~hid_sm])
    all_f1_all.append(f_all); sm_f1_all.append(f_sm); lg_f1_all.append(f_lg)
all_f1_m = np.mean(all_f1_all, 0); sm_f1_m = np.mean(sm_f1_all, 0); lg_f1_m = np.mean(lg_f1_all, 0)
for c in range(NUM_CLASSES):
    print(f"  {CLASSES[c]:10s} | All={all_f1_m[c]:.4f} | Small={sm_f1_m[c]:.4f} | Large={lg_f1_m[c]:.4f} | Gap(Lg-Sm)={(lg_f1_m[c]-sm_f1_m[c])*100:+6.2f}pp", flush=True)
print(f"  {'MACRO':10s} | All={all_f1_m.mean():.4f} | Small={sm_f1_m.mean():.4f} | Large={lg_f1_m.mean():.4f}", flush=True)

# Track 3A: Single-seed mean vs 3-seed average (variance headroom ceiling!)
single_macros = [macro_and_s(hid_y, preds[s])[0] for s in (0, 1, 2)]
single_s = [macro_and_s(hid_y, preds[s])[1][6] for s in (0, 1, 2)]
ens_pred = probs.mean(0).argmax(1)
ens_macro, ens_f1s = macro_and_s(hid_y, ens_pred)
print(f"\n--- Track 3: Variance Headroom Ceiling on 118K Hidden Train ---", flush=True)
print(f"  Single-seed R1 mean : Macro={np.mean(single_macros):.4f} {[round(x,4) for x in single_macros]} | Scratch={np.mean(single_s):.4f}", flush=True)
print(f"  3-seed prob average : Macro={ens_macro:.4f} (Variance Headroom = +{(ens_macro-np.mean(single_macros))*100:.2f}pp) | Scratch={ens_f1s[6]:.4f} (+{(ens_f1s[6]-np.mean(single_s))*100:.2f}pp)", flush=True)
for c in range(NUM_CLASSES):
    print(f"    {CLASSES[c]:10s}: single={all_f1_m[c]:.4f} -> 3-seed={ens_f1s[c]:.4f} ({(ens_f1s[c]-all_f1_m[c])*100:+.2f}pp)", flush=True)

# Track 3B: Can single-model D4 rotation disagreement on R1 seed 0 separate 1/3 disagreement FPs from 3/3 TPs?
print("\n--- Track 3B: Single-Model (R1 seed 0) D4 Agreement on 1/3 FP vs 3/3 TP ---", flush=True)
m0 = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(dev)
m0.load_state_dict(torch.load(r1_paths[0], map_location=dev, weights_only=True))
m0.eval()

@torch.no_grad()
def d4_stats(model, idx):
    if len(idx) == 0:
        return 0.0, 0.0, 0.0
    sub = idx[:500]
    x = wm.to_input(ds.fetch(sub, dev))
    ps = []
    for fl in (False, True):
        xf = x.flip(-1) if fl else x
        for k in range(4):
            xk = torch.rot90(xf, k, (2, 3)) if k > 0 else xf
            ps.append(torch.softmax(model(xk).float(), dim=1))
    ps = torch.stack(ps, 0)  # (8, n, 9)
    pm = ps.mean(0)
    ag = (ps.argmax(2) == pm.argmax(1).unsqueeze(0)).float().mean(0)
    # Also prob std across 8 D4 views on predicted class
    pstd = ps.std(0).max(1).values
    return float(ag.mean()), float((ag >= 0.999).float().mean() * 100), float(pm.max(1).values.mean())

# Groups defined using seed 0's predictions
fp_s_1of3 = hid_idx[(hid_y == 8) & (preds[0] == 6) & ((preds == 6).sum(0) == 1)]
fp_s_3of3 = hid_idx[(hid_y == 8) & (preds == 6).all(0)]
tp_s_3of3 = hid_idx[(hid_y == 6) & (preds == 6).all(0)]
fp_el_1of3 = hid_idx[(hid_y == 8) & (preds[0] == 2) & ((preds == 2).sum(0) == 1)]
tp_el_3of3 = hid_idx[(hid_y == 2) & (preds == 2).all(0)]

for name, grp in [
    ("FP none->S (s0 ONLY 1/3)", fp_s_1of3),
    ("FP none->S (3/3 agreed) ", fp_s_3of3),
    ("TP S->S    (3/3 agreed) ", tp_s_3of3),
    ("FP none->EL(s0 ONLY 1/3)", fp_el_1of3),
    ("TP EL->EL  (3/3 agreed) ", tp_el_3of3),
]:
    ag, ag8, cf = d4_stats(m0, grp)
    print(f"  {name} (N={len(grp):4d}) | D4_agree={ag:.3f} | 8/8%={ag8:5.1f}% | D4_conf={cf:.3f}", flush=True)

# Also check: how much does single-model R1 s0 improve on 118K hidden train just by D4 TTA?
print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
