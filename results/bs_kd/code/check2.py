import sys
sys.path.insert(0, "code")
import numpy as np
from wafer.data import WM811K, unpack2bit
import torch
C = "/content/wafer_cache"
ds = WM811K(C, size=96); sd = np.load(C + "/wm811k_shapes_dies.npy"); fr = np.load(C + "/fail_ratio.npy")
prod = sd[:, 0].astype(np.int64) * 10**9 + sd[:, 1].astype(np.int64) * 10**6 + sd[:, 2]
keep = np.zeros(len(ds.labels), bool); keep[np.load("data/keep_idx.npy")] = True
L = lambda n: np.load(f"splits/{n}.npy")
r = "unseen_product_"
tr, va, te, u = L(r + "tr"), L(r + "va"), L(r + "te"), L(r + "unlab60k")
held = np.unique(prod[np.r_[va, te]])
assert not np.isin(prod[tr], held).any() and not np.isin(prod[u], held).any() and (ds.labels[u] < 0).all()
assert not np.intersect1d(prod[va], prod[te]).size
for s in range(3):
    l = L(f"{r}lab_s{s}"); assert np.isin(l, tr).all() and keep[l].all()
assert keep[va].all() and keep[te].all() and keep[u].all()
rl = L("random_unlab60k"); cand = ds.unlabeled[fr[ds.unlabeled] > 0.02]
assert np.array_equal(rl, np.sort(np.random.default_rng(0).choice(cand, 60000, replace=False)))
x = unpack2bit(torch.from_numpy(ds.packed[u]))
f = ((x == 2).sum((1, 2, 3)) / (x > 0).sum((1, 2, 3))).numpy()
for s in range(3):  # Near-full teacher calls must sit on nearly full wafers if rows are aligned
    p = np.load(f"/content/dpkd_root/unseen_product/teacher_cache/p_bsv2_s{s}_n60000.npy").argmax(1)
    print(s, "fail rate where teacher says Near-full", f[p == 7].mean().round(3), "none", f[p == 8].mean().round(3))
print("CHECK2 OK", len(tr), len(va), len(te))
