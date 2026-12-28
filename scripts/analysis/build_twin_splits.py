import os, sys, time
sys.path.insert(0, r"F:\umm_export\capstone-WM-811K")
import numpy as np
from wafer.data import CLASSES, NUM_CLASSES, WM811K

t0 = time.time()
ds = WM811K(r"F:\umm_export\umm_models\wafer_cache", size=96, split_seed=0)
P = np.load(r"F:\umm_export\umm_models\wafer_cache\wm811k_96_packed.npy", mmap_mode="r")
sh = np.load(r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
lot = np.load(r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\f42998fa33b0a255106a199141395654\lot.npy")
pairs = np.load(r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\r2_claude_lot\pairs.npy")

n = len(ds.labels)
sp = np.full(n, 3, dtype=np.int8)
sp[ds.train] = 0
sp[ds.val] = 1
sp[ds.test] = 2

# 1. Exact duplicate map hash on 96x96 packed + shape
print("Computing exact-map hashes on labeled wafers...", flush=True)
lab_all = np.concatenate([ds.train, ds.val, ds.test])
exact_hash = {}
# Use bytes hash of packed 96x24 + (h,w)
lab_hashes = {}
for idx in lab_all:
    h = hash((P[idx].tobytes(), int(sh[idx, 0]), int(sh[idx, 1])))
    lab_hashes[int(idx)] = h

eval_set = set(ds.val.tolist()) | set(ds.test.tolist())
test_set = set(ds.test.tolist())
val_set = set(ds.val.tolist())

eval_lots = set(lot[list(eval_set)].tolist())
test_lots = set(lot[ds.test].tolist())
eval_exact = set(lab_hashes[i] for i in eval_set)
test_exact = set(lab_hashes[i] for i in test_set)

# 2. Filter pairs touching (train <-> val/test) and verify native IoU > 0.8
def fail_nat(u):
    p = np.asarray(P[u])
    m = np.stack([(p >> k) & 3 for k in (0, 2, 4, 6)], -1).reshape(96, 96)
    ri = (np.arange(sh[u, 0]) * 96 + 48) // sh[u, 0]
    ci = (np.arange(sh[u, 1]) * 96 + 48) // sh[u, 1]
    return m[np.ix_(ri, ci)] == 2

# Build union-find or direct adjacency on IoU > 0.8 pairs touching labeled wafers
touch_lab = (sp[pairs[:, 0]] < 3) & (sp[pairs[:, 1]] < 3)
plab = pairs[touch_lab]
print(f"Total pairs={len(pairs)}, pairs with both labeled={len(plab)}", flush=True)

# Check IoU on pairs where one side is train and other side is val/test
cross_sp = ((sp[plab[:, 0]] == 0) & (sp[plab[:, 1]] >= 1)) | ((sp[plab[:, 1]] == 0) & (sp[plab[:, 0]] >= 1))
pcross = plab[cross_sp]
print(f"Pairs crossing train <-> val/test: {len(pcross)}", flush=True)

ious = np.zeros(len(pcross))
for k, (u, v) in enumerate(pcross):
    a, b = fail_nat(u), fail_nat(v)
    if a.shape != b.shape:
        ious[k] = 0.0
    else:
        ious[k] = (a & b).sum() / max((a | b).sum(), 1)

good = pcross[ious > 0.8]
print(f"Verified IoU>0.8 train <-> val/test pairs: {len(good)} (share={len(good)/max(1,len(pcross)):.3f})", flush=True)

# Also check how many of these verified twins are DIFFERENT LOT & NOT EXACT DUPLICATE!
tr_drop_lot = np.array([lot[i] in test_lots for i in ds.train])
tr_drop_exact = np.array([lab_hashes[int(i)] in test_exact for i in ds.train])
tr_drop_lot_exact = tr_drop_lot | tr_drop_exact

# Map train idx -> position in ds.train
tr_pos = {int(idx): pos for pos, idx in enumerate(ds.train)}
te_pos = {int(idx): pos for pos, idx in enumerate(ds.test)}

tr_twin_to_test = np.zeros(len(ds.train), dtype=bool)
te_has_twin_in_full = np.zeros(len(ds.test), dtype=bool)
te_has_twin_in_nolotexact = np.zeros(len(ds.test), dtype=bool)
tr_twin_surviving_nolotexact = np.zeros(len(ds.train), dtype=bool)

for u, v in good:
    u, v = int(u), int(v)
    if u in tr_pos and v in te_pos:
        tu, tv = u, v
    elif v in tr_pos and u in te_pos:
        tu, tv = v, u
    else:
        continue
    p_tr = tr_pos[tu]
    p_te = te_pos[tv]
    tr_twin_to_test[p_tr] = True
    te_has_twin_in_full[p_te] = True
    if not tr_drop_lot_exact[p_tr]:
        te_has_twin_in_nolotexact[p_te] = True
        tr_twin_surviving_nolotexact[p_tr] = True

# Also check pairs touching Val (so we don't leak into Val either if needed)
print(f"\n=== TRAIN REMOVAL COUNTS (out of {len(ds.train)} train wafers, w.r.t. Test) ===")
print(f"  Drop by same lot as Test       : {tr_drop_lot.sum():6d} ({tr_drop_lot.mean()*100:.2f}%)")
print(f"  Drop by exact dup of Test      : {tr_drop_exact.sum():6d} ({tr_drop_exact.mean()*100:.2f}%)")
print(f"  Drop by lot OR exact           : {tr_drop_lot_exact.sum():6d} ({tr_drop_lot_exact.mean()*100:.2f}%)")
print(f"  Additional drop by cross-lot twin: {tr_twin_surviving_nolotexact.sum():6d} ({tr_twin_surviving_nolotexact.mean()*100:.2f}%)")

print(f"\n=== PER-CLASS TEST EXPOSURE (out of {len(ds.test)} Test wafers) ===")
print(f"{'Class':10s} | {'Test N':>6s} | {'InFullTwin':>10s} | {'AfterLot+Ex':>11s} | {'TrainTwinDrop':>13s}")
tr_y = ds.labels[ds.train]
te_y = ds.labels[ds.test]
for c in range(NUM_CLASSES):
    mc_te = (te_y == c)
    mc_tr = (tr_y == c)
    n_te = int(mc_te.sum())
    n_full = int((mc_te & te_has_twin_in_full).sum())
    n_rem = int((mc_te & te_has_twin_in_nolotexact).sum())
    n_tr_drop = int((mc_tr & tr_twin_surviving_nolotexact).sum())
    print(f"{CLASSES[c]:10s} | {n_te:6d} | {n_full:4d} ({n_full/n_te*100:4.1f}%) | {n_rem:4d} ({n_rem/n_te*100:4.1f}%) | {n_tr_drop:6d}")

# Save split masks for the GPU decision experiment!
out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin_leak_splits.npz")
np.savez(
    out_npz,
    tr_drop_lot_exact=tr_drop_lot_exact,
    tr_twin_surviving_nolotexact=tr_twin_surviving_nolotexact,
    te_has_twin_in_full=te_has_twin_in_full,
    te_has_twin_in_nolotexact=te_has_twin_in_nolotexact,
)
print(f"\nSaved {out_npz} in {time.time()-t0:.1f}s", flush=True)
