"""Step 0 name check (no training): do the existing 5 %-label models call the made wafers by the intended name?

Gate, fixed before the first run: averaged over seeds 0-2, the share of made wafers named as intended must be
>= 0.8 x the same model's recall on REAL hidden wafers of that class, for each of the 4 rare classes.
`copy` is shown for reference only. Test and Val are not touched.

v1 (name_check_v1.log) FAILED on Scratch (0.66): made arcs had a median of 16.5 dies, real Scratches 30; at equal
size (>= 18 dies) both were named Scratch equally often (85-94 % vs 86-87 %).
v2, the only revision allowed: arc length follows the labeled Scratches instead of U(7, 36). Same gate.
"""
import time

import numpy as np
import torch

from data import CLASSES, DS, NUM_CLASSES, RARE, ROOT, Maker, peak_gb
from wafer import models as wm

t0, dev = time.time(), torch.device("cuda" if torch.cuda.is_available() else "cpu")
ds = DS()
print(f"loaded {time.time() - t0:.0f}s", flush=True)
R = {k: np.zeros((3, len(RARE), NUM_CLASSES)) for k in ("real", "copy", "move")}


@torch.no_grad()
def names(m, x):
    p = torch.cat([m(wm.to_input(b[:, None])).argmax(1) for b in x.split(512)])
    return (torch.bincount(p, minlength=NUM_CLASSES).float() / len(p)).cpu().numpy()


for s in range(3):
    m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
    m.load_state_dict(torch.load(f"{ROOT}/results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt", map_location="cpu", weights_only=True), strict=True)
    m.to(dev).eval()
    torch.manual_seed(100 + s)
    mk, hid = Maker(ds, ds.labeled_subset(0.05, s), dev), ds.hidden(s)
    for j, c in enumerate(RARE):
        R["real"][s, j] = names(m, ds.fetch(hid[ds.labels[hid] == c], dev)[:, 0])
        for k in ("copy", "move"):
            R[k][s, j] = names(m, mk(k, c, 1000))
print("share of wafers given each name, mean of 3 seeds (%)\n" + " " * 16 + " ".join(f"{c[:9]:>9}" for c in CLASSES))
ok = []
for j, c in enumerate(RARE):
    for k in R:
        print(f"{CLASSES[c]:>10} {k:5}" + " ".join(f"{100 * v:9.1f}" for v in R[k][:, j].mean(0)))
    a, b = R["move"][:, j, c].mean(), R["real"][:, j, c].mean()
    ok.append(a >= 0.8 * b)
    print(f"{'':>10} move/real = {a / b:.2f} {'pass' if ok[-1] else 'FAIL'}  per seed " + " ".join(f"{v:.2f}" for v in R['move'][:, j, c]))
print("GATE", "PASS" if all(ok) else "FAIL", f"| {time.time() - t0:.0f}s, peak working set {peak_gb()[0]:.2f} GB, peak commit {peak_gb()[1]:.2f} GB")
