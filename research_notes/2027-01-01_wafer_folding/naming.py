"""What does the present best nine-class model (5 % labels, three seeds) say about wafers with a repeat?
(a) real wafers of the 204 lots whose two halves named the same lattice; (b) wafers labelled none, before and after a planted repeat (one position, every die on it dead)."""
import os
import sys

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
from cap import cap

J = cap(1.6)
import numpy as np
import torch

ROOT = "F:/umm_export/capstone-WM-811K"
sys.path.insert(0, ROOT)
import maps as M
from fold import AB
from peak import peak
from wafer import models as wm

torch.set_num_threads(4)
NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
nets = []
for s in range(3):
    m = wm.build_model("wmr131k_rzp", 9)
    m.load_state_dict(torch.load(f"{ROOT}/results/name_moves/seed{s}_k0/base_best.pt", map_location="cpu", weights_only=True))
    nets.append(m.eval())


@torch.inference_mode()
def ask(x):
    """x (n,96,96) uint8 -> (3 seeds, n, 9) probabilities"""
    return torch.stack([torch.cat([m(wm.to_input(torch.from_numpy(x[i:i + 100])[:, None].float())).softmax(1) for i in range(0, len(x), 100)]) for m in nets]).numpy()


def show(title, p):
    top = p.argmax(-1)
    print(f"{title:46} n={p.shape[1]:5}  " + " ".join(f"{n}:{100 * (top == k).mean():.0f}%" for k, n in enumerate(NAMES) if (top == k).mean() >= 0.005) + f"   mean confidence {p.max(-1).mean():.2f}")


z = np.load("lots.npz")
T, A, gid, meta, beg, end = z["T"][0], z["ARG"][0], z["gid"], z["meta"], z["beg"], z["end"]
lo = np.minimum(T[0::2], T[1::2])
c = np.nonzero((A[0::2] == A[1::2]).all(1) & (lo >= 4))[0]
rng = np.random.default_rng(0)
X, E = [], []
for l in c:
    g = meta[2 * l, 0]
    q = np.arange(beg[g], end[g]); q = q[gid[q] == l]
    q = np.sort(rng.permutation(q)[:8])
    X.append(M.read(beg[g], end[g] - beg[g])[q - beg[g]]); E.append(np.full(len(q), lo[l]))
X, E = np.concatenate(X), np.concatenate(E)
p = ask(X)
show("(a) real repeating lots, all", p)
show("(a) real repeating lots, strongest (6.95+)", p[:, E >= 6.95])
none = rng.permutation(np.nonzero((M.LABELS == 8) & (M.SHAPES[:, 2] >= 400) & (M.SHAPES[:, :2] <= 64).all(1))[0])[:400]
B = np.stack([M.read(i, 1)[0] for i in none])
show("(b) none wafers as they are", ask(B))
for per in ((6, 1), (4, 3), (1, 3), (2, 2)):
    Y = B.copy()
    for n, i in enumerate(none):
        h, w = M.SHAPES[i, :2]
        r, k = (np.arange(96) * h // 96) % per[0], (np.arange(96) * w // 96) % per[1]           # die index of each of the 96 pixels
        on = (r == rng.integers(per[0]))[:, None] & (k == rng.integers(per[1]))[None]
        Y[n][on & (Y[n] == 1)] = 2
    show(f"(b) the same + repeat {per[0]}x{per[1]}", ask(Y))
print(f"peak {peak():.2f} GB")
