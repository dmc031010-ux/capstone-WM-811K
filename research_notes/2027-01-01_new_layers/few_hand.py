"""How far do hand-computed measurements alone go with 5 % labels (no network, no pretraining)? Reference for blindspot_few.py."""
import blindspot_few as Q
import numpy as np
import torch

D = Q.load()
y, w = D["y"], D["w"].float()
q = 6919 / w.sum().item()
fam = ["objects", "paths", "angles", "radius", "texture3x3"]
for name, a in {"all five": fam, **{"without " + k: [f for f in fam if f != k] for k in fam}}.items():
    X = torch.cat([D[k] for k in a], 1)
    r, f = [], 0
    for s in range(4):
        pick = torch.rand(len(y), generator=torch.Generator().manual_seed(100 + s)) < q * w
        tr, te = pick.nonzero()[:, 0], (~pick).nonzero()[:, 0]
        m, f1, _ = Q.score(Q.run(X, y, torch.ones_like(w), tr, te, s), y[te], w[te])
        r.append(m); f = f + f1 / 4
    print(f"{name:20} {np.mean(r):5.2f}  " + " ".join(f"{v:5.1f}" for v in f), flush=True)
