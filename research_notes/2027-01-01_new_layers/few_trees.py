"""If names are thresholds on a few measurable quantities, threshold learners (trees) should need fewer labels than an MLP.
Same 4 label draws as few_hand.py: 6,919 wafers at the natural mix, scored on the rest (hidden wafers, none re-weighted)."""
import time

import blindspot_few as Q
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

D = Q.load()
y, w = D["y"], D["w"].float()
q = 6919 / w.sum().item()
fam = ["objects", "paths", "angles", "radius", "texture3x3"]
H = torch.cat([D[k] for k in fam], 1)
P = torch.cat([D["L0"], D["F0"]], 1)
D.clear()
sets = {"hand": lambda: H.float().numpy(), "network": lambda: P.float().numpy(), "network+hand": lambda: torch.cat([P, H], 1).float().numpy()}


def models(s):
    yield "extra trees", ExtraTreesClassifier(600, max_features=0.3, min_samples_leaf=1, class_weight=None, n_jobs=4, random_state=s)
    yield "boosting", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, max_features=0.3, random_state=s, early_stopping=False)


R = {}
for name, make in sets.items():
    X = make()
    for s in range(4):
        pick = (torch.rand(len(y), generator=torch.Generator().manual_seed(100 + s)) < q * w)
        tr, te = pick.nonzero()[:, 0].numpy(), (~pick).nonzero()[:, 0].numpy()
        n = np.bincount(y[tr], minlength=9)
        for mn, m in models(s):
            if name != "hand" and mn == "boosting":
                continue
            t = time.time()
            m.fit(X[tr], y[tr].numpy(), sample_weight=n[y[tr]] ** -0.35)
            p = np.zeros((len(te), 9)); p[:, m.classes_] = np.concatenate([m.predict_proba(X[a]) for a in np.array_split(te, 12)])
            a, f1, _ = Q.score(torch.from_numpy(p), y[te], w[te])
            R.setdefault((name, mn), []).append(a)
            print(f"draw {s} {name:13} {mn:12} {a:5.2f}  " + " ".join(f"{v:5.1f}" for v in f1) + f"  [{time.time() - t:.0f}s]", flush=True)
    del X
for k, v in R.items():
    print(k, round(float(np.mean(v)), 2))
print("commit %.2f GB" % Q.B.peak_gb()[1])
