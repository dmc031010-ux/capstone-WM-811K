"""How big is the REAL cost of never having seen a product? Same wafers, two models:
  seen   : 5 % labels drawn from all products (results/name_moves base, seeds 0-2)
  unseen : 5 % labels, none from these products (results/blindspot_ood_bench/unseen_product baseline, seeds 0-2)
Scored on the unseen-product Val wafers that neither model was trained on. Test stays closed.
Gate (from the idea audit): all 3 seeds drop, mean >= 2 %p, 95 % interval from resampling products excludes 0."""
import sys

import blindspot as B
import numpy as np
import torch

src = open(B.ROOT + "/scripts/run_blindspot_ood_bench.py", encoding="utf-8").read()
a = src.index("def make_unseen_product_split"); b = src.index("@torch.no_grad()", a)
exec(src[a:b])
ds = B.Lite()
rand_lab = [ds.labeled_subset(0.05, s) for s in range(3)]
rand_val = ds.val
_, va, _ = make_unseen_product_split(ds.labels, ds.shapes, seed=0)  # noqa: F821
va = np.setdiff1d(va, np.concatenate(rand_lab))
ds.keep(va)
y = torch.from_numpy(ds.labels[va]).long()
prod = np.unique(ds.shapes[va], axis=0, return_inverse=True)[1].ravel()
OUT = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/1778a738747776d7363b8a78c9a8e230/shift_probs.pt"


@torch.inference_mode()
def probs(path):
    m = B.wm.build_model("wmr131k_rzp", B.NUM_CLASSES)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    return torch.cat([m(B.wm.to_input(ds.fetch(va[i:i + 125], "cpu").float())).softmax(1) for i in range(0, len(va), 125)])


P = {}
for s in range(3):
    P["seen", s] = probs(f"{B.ROOT}/results/name_moves/seed{s}_k0/base_best.pt")
    P["unseen", s] = probs(f"{B.ROOT}/results/blindspot_ood_bench/unseen_product/p0.05/seed{s}/unseen_product_baseline_best.pt")
    B.say("seed", s)
torch.save(dict(P=P, idx=va), OUT)
one = torch.ones(len(y))
F1 = {k: B.score(p, y, one) for k, p in P.items()}
print(f"wafers {len(va)}, products {prod.max() + 1}, per class {torch.bincount(y).tolist()}")
print(f"{'':10}Macro  " + " ".join(f"{c[:9]:>9}" for c in B.CLASSES))
for k in ("seen", "unseen"):
    for s in range(3):
        print(f"{k:7}{s}  {F1[k, s][0]:5.2f}  " + " ".join(f"{v:9.1f}" for v in F1[k, s][1]))
d = [F1["unseen", s][0] - F1["seen", s][0] for s in range(3)]
print("drop per seed", np.round(d, 2), "mean %.2f" % np.mean(d))
print("drop per class", " ".join(f"{c}:{np.mean([(F1['unseen', s][1][i] - F1['seen', s][1][i]).item() for s in range(3)]):+.1f}" for i, c in enumerate(B.CLASSES)))
n = prod.max() + 1
C = {k: torch.zeros(n, 81).index_put_((torch.from_numpy(prod), y * 9 + p.argmax(1)), one, accumulate=True) for k, p in P.items()}
rng, bs = np.random.default_rng(0), []
for _ in range(1000):
    w = torch.from_numpy(np.bincount(rng.integers(0, n, n), minlength=n)).float()
    f = {k: (lambda c: (2 * c.diag() / (c.sum(0) + c.sum(1)).clamp(min=1)).mean().item())((w @ v).view(9, 9)) for k, v in C.items()}
    bs.append(100 * np.mean([f["unseen", s] - f["seen", s] for s in range(3)]))
print("95 %% interval over products: %.2f .. %.2f" % tuple(np.percentile(bs, [2.5, 97.5])))
B.say("done")
