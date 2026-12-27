import sys, json, numpy as np, torch
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from scipy.ndimage import label
from wafer.data import WM811K
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
C = "C:/Users/annan/wafer_cache"; ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); rng = np.random.default_rng(21)
di = lambda h: ((np.arange(h) + .5) * 96 / h).astype(int)
def grid(i):
    h, w = sh[i, :2]
    return None if max(h, w) > 96 else ds.fetch([i], "cpu")[0, 0].numpy()[di(h)][:, di(w)]
def ok(i):
    g = grid(i)
    if g is None: return False
    lb, n = label(g == 2, np.ones((3, 3)))
    if not n: return False
    p = np.argwhere(lb == np.bincount(lb.ravel())[1:].argmax() + 1)
    if len(p) < 6: return False
    e = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p.T.astype(float))), 0)); return e[1] >= 3 * max(e[0], 1e-6)
fp = []
for s in range(3):
    z = np.load(f"runs/y16/ver3ft_resnet18_K4_wc_lab0_s{s}_valprobs.npz"); v = z["val_idx"]; fp.append(v[(z["last"].argmax(1) == 6) & (ds.labels[v] == 8)])
fp = [i for i in np.unique(np.concatenate(fp)) if ok(i)]; sc = [i for i in ds.val[ds.labels[ds.val] == 6] if ok(i)]; sc = list(rng.choice(sc, 50, replace=False))
a = np.array(fp + sc); y = np.r_[np.zeros(len(fp), int), np.ones(50, int)]; o = rng.permutation(len(a)); a, y = a[o], y[o]
json.dump(dict(idx=a.tolist(), y=y.tolist()), open("debate/y21/blind_key.json", "w"))
for k in range(0, len(a), 20):
    f, ax = plt.subplots(4, 5, figsize=(15, 12.4))
    for j, x in enumerate(ax.ravel()):
        x.axis("off")
        if k + j < len(a): x.imshow(grid(a[k + j]), cmap=ListedColormap(["white", "#d5dbe3", "#c00000"]), vmin=0, vmax=2, interpolation="nearest", aspect="auto"); x.set_title(str(k + j), fontsize=13)
    f.tight_layout(); f.savefig(f"debate/y21/blind_{k//20}.png", dpi=75); plt.close(f)
print(len(a))
