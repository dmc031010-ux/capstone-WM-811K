"""Why are painted Scratches called none? Split by painted dies, canvas noise and grid change (seed 0, labeled data + hidden real)."""
import numpy as np, torch
from data import *
from wafer import models as wm
dev = torch.device("cuda"); ds = DS(); S = CLASSES.index("Scratch"); lab = ds.labeled_subset(0.05, 0)
m = wm.build_model("wmr131k_rzp", 9); m.load_state_dict(torch.load(f"{ROOT}/results/tourney_ft_wmr131k_rzp_diegrid/seed0/wmr131k_rzp_diegrid_best.pt", map_location="cpu", weights_only=True)); m.to(dev).eval()
torch.manual_seed(1); mk = Maker(ds, lab, dev)
def dies(x, hw): return ((x == 2).float().sum((1, 2)) * hw[:, 0].clamp(max=96) * hw[:, 1].clamp(max=96) / 9216).cpu().numpy()
def named(x):
    with torch.no_grad(): return (m(wm.to_input(x[:, None])).argmax(1) == S).cpu().numpy()
def table(t, v, hit, edges):
    q = np.digitize(v, edges); print(t, " ".join(f"{lo}: {hit[q==i].mean()*100:.0f}% (n{(q==i).sum()})" for i, lo in enumerate(["<%g" % edges[0]] + [">=%g" % e for e in edges]) if (q == i).any()))
# real: size of the largest failing group, hidden wafers
hid = ds.hidden(0); hid = hid[ds.labels[hid] == S]; X = ds.fetch(hid, "cpu")[:, 0].numpy(); H = ds.shapes[hid, :2]
D = np.stack([defect_only(x, h) for x, h in zip(X, H)]); dd = dies(torch.from_numpy(D), torch.from_numpy(H)); hit = named(torch.from_numpy(X).to(dev))
rate = (X == 2).sum((1, 2)) / (X > 0).sum((1, 2)); print("real hidden Scratch: defect dies quantiles", np.quantile(dd, [.05, .1, .25, .5, .75, .9]).round(1), "fail rate median", rate.mean().round(3), "die count median", np.median(H.prod(1)))
table(" named Scratch by defect dies", dd, hit, [8, 12, 18, 30]); table(" by wafer fail rate", rate, hit, [.05, .1, .15, .2])
for kind in ("copy", "move"):
    st = torch.get_rng_state(); cs = torch.cuda.get_rng_state(); x = mk(kind, S, 2000); torch.cuda.set_rng_state(cs)
    k = torch.randint(len(mk.by[NONE]), (2000,), device=dev); i = mk.by[NONE][k]; c, hw = mk.x[i].float(), mk.hw[i]
    new = dies(x, hw) - dies(c, hw); r = ((c == 2).sum((1, 2)) / (c > 0).sum((1, 2))).cpu().numpy(); h = named(x)
    print(kind, "painted dies quantiles", np.quantile(new, [.05, .1, .25, .5, .75, .9]).round(1), "canvas fail rate", np.median(r).round(3), "canvas die count median", hw.prod(1).float().median().item())
    table("  named Scratch by painted dies", new, h, [8, 12, 18, 30]); table("  by canvas fail rate", r, h, [.05, .1, .15, .2])
print(f"peak {peak_gb()[0]:.2f}/{peak_gb()[1]:.2f} GB")
