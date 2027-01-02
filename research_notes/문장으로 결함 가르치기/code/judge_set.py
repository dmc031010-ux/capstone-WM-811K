"""직접 판정 대조에 쓸 웨이퍼 360장과 free 모델 3개의 답을 저장한다. 사용: judge_set.py DATA MODEL_DIR"""
import os
import sys

import numpy as np
import torch

import gate2 as g
from run_spwnet_bench import predict_probs
from scripts.run_case_control_ft import Data
from wafer import models as wm
from wafer.data import CLASSES

data, out = sys.argv[1:3]
dev = torch.device("cpu")
ds = Data(data, "random", dev)
name, rng = np.array(["Edge" if c.startswith("Edge") else c for c in CLASSES]), np.random.default_rng(123)
pick = rng.permutation(np.concatenate([rng.choice(np.nonzero((ds.labels >= 0) & (name[ds.labels] == c))[0], 60, replace=False)
                                       for c in g.PAPER]))
prob = []
for s in range(3):
    m = wm.build_model("wmr131k_rzp", 9)
    m.load_state_dict(torch.load(os.path.join(out, f"free_s{s}.pt"), map_location="cpu", weights_only=True))
    prob.append(predict_probs(m, ds, pick, dev))
    print(s, {k: v if k == "per_class" else round(v, 4) for k, v in g.paper_score(prob[-1], ds.labels[pick]).items() if k != "confusion"})
x = ds.fetch(pick, dev).numpy().astype(np.uint8).reshape(-1, 96, 96)
print(x.shape, np.unique(x), np.bincount(ds.labels[pick], minlength=9))
np.savez_compressed(os.path.join(out, "judge_set.npz"), pick=pick, y=ds.labels[pick], x=x, prob=np.stack(prob))
