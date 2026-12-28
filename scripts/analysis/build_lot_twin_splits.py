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

lab_all = np.concatenate([ds.train, ds.val, ds.test])
lab_y = ds.labels[lab_all]
lab_lot = lot[lab_all]

# 1. Build a proper 80/10/10 Lot-Disjoint split (stratified greedily by rare classes per lot, seed=0)
uniq_lots = np.unique(lab_lot)
rng = np.random.default_rng(0)
rng.shuffle(uniq_lots)

# Map lot -> indices in lab_all
lot_to_idx = {}
for idx, l in zip(lab_all, lab_lot):
    lot_to_idx.setdefault(int(l), []).append(int(idx))

# Simple random 80/10/10 over lots (standard lot-disjoint split)
n_lots = len(uniq_lots)
n_tr_l = int(round(0.8 * n_lots))
n_va_l = int(round(0.1 * n_lots))
tr_lots = set(uniq_lots[:n_tr_l].tolist())
va_lots = set(uniq_lots[n_tr_l:n_tr_l + n_va_l].tolist())
te_lots = set(uniq_lots[n_tr_l + n_va_l:].tolist())

tr_idx = np.array([i for l in tr_lots for i in lot_to_idx[l]], dtype=np.int64)
va_idx = np.array([i for l in va_lots for i in lot_to_idx[l]], dtype=np.int64)
te_idx = np.array([i for l in te_lots for i in lot_to_idx[l]], dtype=np.int64)

# 2. Remove exact-duplicate maps from train if they appear in val/test
te_va_hashes = set(hash((P[i].tobytes(), int(sh[i, 0]), int(sh[i, 1]))) for i in np.concatenate([va_idx, te_idx]))
tr_keep_ex = np.array([hash((P[i].tobytes(), int(sh[i, 0]), int(sh[i, 1]))) not in te_va_hashes for i in tr_idx])
print(f"Lot-disjoint 80/10/10: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)} | exact-dup removed from train={(~tr_keep_ex).sum()}", flush=True)
tr_clean = tr_idx[tr_keep_ex]

# 3. Check verified IoU > 0.8 cross-lot twins between tr_clean and te_idx (and va_idx)
n = len(ds.labels)
sp = np.full(n, 3, dtype=np.int8)
sp[tr_clean] = 0
sp[va_idx] = 1
sp[te_idx] = 2

def fail_nat(u):
    p = np.asarray(P[u])
    m = np.stack([(p >> k) & 3 for k in (0, 2, 4, 6)], -1).reshape(96, 96)
    ri = (np.arange(sh[u, 0]) * 96 + 48) // sh[u, 0]
    ci = (np.arange(sh[u, 1]) * 96 + 48) // sh[u, 1]
    return m[np.ix_(ri, ci)] == 2

cross = ((sp[pairs[:, 0]] == 0) & (sp[pairs[:, 1]] == 2)) | ((sp[pairs[:, 1]] == 0) & (sp[pairs[:, 0]] == 2))
pc = pairs[cross]
ious = np.zeros(len(pc))
for k, (u, v) in enumerate(pc):
    a, b = fail_nat(u), fail_nat(v)
    ious[k] = (a & b).sum() / max((a | b).sum(), 1) if a.shape == b.shape else 0.0
good = pc[ious > 0.8]

tr_pos = {int(i): p for p, i in enumerate(tr_clean)}
te_pos = {int(i): p for p, i in enumerate(te_idx)}
tr_twin = np.zeros(len(tr_clean), dtype=bool)
te_twin = np.zeros(len(te_idx), dtype=bool)
for u, v in good:
    u, v = int(u), int(v)
    if u in tr_pos and v in te_pos:
        tr_twin[tr_pos[u]] = True
        te_twin[te_pos[v]] = True
    elif v in tr_pos and u in te_pos:
        tr_twin[tr_pos[v]] = True
        te_twin[te_pos[u]] = True

print(f"Cross-lot IoU>0.8 pairs (tr_clean <-> te_idx): {len(good)} | tr_twin_drop={tr_twin.sum()} | te_exposed={te_twin.sum()}/{len(te_idx)}", flush=True)
print(f"\n{'Class':10s} | {'Train N':>7s} | {'Test N':>6s} | {'TestExposed':>12s} | {'TrainDrop':>9s}")
tr_y = ds.labels[tr_clean]
te_y = ds.labels[te_idx]
for c in range(NUM_CLASSES):
    n_tr = int((tr_y == c).sum())
    n_te = int((te_y == c).sum())
    n_ex = int(((te_y == c) & te_twin).sum())
    n_dr = int(((tr_y == c) & tr_twin).sum())
    print(f"{CLASSES[c]:10s} | {n_tr:7d} | {n_te:6d} | {n_ex:4d} ({n_ex/max(1,n_te)*100:5.1f}%) | {n_dr:9d}")

out_npz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lot_twin_splits.npz")
np.savez(out_npz, tr_clean=tr_clean, va_idx=va_idx, te_idx=te_idx, tr_twin=tr_twin, te_twin=te_twin)
print(f"\nSaved {out_npz} in {time.time()-t0:.1f}s", flush=True)
