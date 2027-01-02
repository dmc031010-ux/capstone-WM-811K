"""Extra check: Donut / Random / Near-full are learned with ZERO labels (prereg: 사전등록.md, 추가 확인).
move0: made from Center and none wafers by the name moves | draw0: LLM-written drawing code gen8_{seed}.py"""
import importlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import train as R
from train import CLASSES, DS, ROOT, USE, A, BalancedSampler, Maker, T, build, peak_gb, predict_probs, set_seed, wm
from wafer import die_grid as G

sys.path.insert(0, ROOT + "/research_notes/문장으로 결함 가르치기/code")
KIND = {"Donut": 5, "Random": 7, "Near-full": 8}  # pattern numbers in prompt8.txt
SHOTS, EPOCHS, STEPS = 20, 60, 28


class Drawer:
    """Wafers drawn by the LLM code, painted on labeled none wafers."""

    def __init__(self, mk, seed, n=1500):
        draw, rng = importlib.import_module(f"gen8_{seed}").draw, np.random.default_rng(1000 + seed)
        self.i = mk.by[8][torch.randperm(len(mk.by[8]), device=mk.dev)[:n]]
        self.mk, hw = mk, mk.hw[self.i].clamp(max=96)
        fl = np.zeros((n, len(USE), 2, 96, 96), np.uint8)
        for a, (r, c) in enumerate(hw.tolist()):
            for b, cls in enumerate(USE):
                for v in range(2):
                    fl[a, b, v, :r, :c] = np.round(draw(KIND[CLASSES[cls]], r, c, rng).clip(0, 1) * 255)
        self.fl, self.hw = torch.from_numpy(fl).to(mk.dev), hw

    def __call__(self, _, c, n):
        a = torch.randint(len(self.i), (n,), device=self.mk.dev)
        q = self.fl[a, USE.index(c), torch.randint(2, (n,), device=self.mk.dev)].float() / 255
        x = self.mk.x[self.i[a]].float()
        return torch.where(G.to_pixels(torch.rand_like(q) < q, self.hw[a]) & (x == 1), 2.0, x)


def run(ds, arm, seed, dev, epochs):
    out = f"{R.OUT}/zero_seed{seed}"
    os.makedirs(out, exist_ok=True)
    mj, t0 = f"{out}/{arm}_metrics.json", time.time()
    if os.path.exists(mj):
        return print("[skip]", mj, flush=True)
    lab = ds.labeled_subset(0.05, seed)
    lab = lab[~np.isin(ds.labels[lab], USE)]  # no Donut / Random / Near-full label is ever read
    y_all = np.concatenate([ds.labels[lab], np.repeat(USE, SHOTS)])
    set_seed(seed)
    model, mk = build(seed, dev), Maker(ds, lab, dev)
    make = mk if arm == "move0" else Drawer(mk, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched, scaler = T._make_scheduler(opt, epochs * STEPS, 5 * STEPS), torch.amp.GradScaler(enabled=dev.type == "cuda")
    sampler = BalancedSampler(y_all, seed, power=0.35)
    model.train()
    for step in range(epochs * STEPS):
        i = sampler(256)
        y = torch.from_numpy(y_all[i]).to(dev).long()
        with torch.no_grad():
            x = ds.fetch(lab[np.minimum(i, len(lab) - 1)], dev)
            for c in USE:
                j = torch.nonzero(y == c)[:, 0]
                if len(j):
                    x[j, 0] = make("move", c, len(j))
            x = wm.to_input(A.hflip(A.rotate(x)))
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            loss = nn.functional.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            sched.step()
    torch.save(model.state_dict(), f"{out}/{arm}_last.pt")
    res = dict(arm=arm, seed=seed, loss=loss.item())
    for name, idx in (("val", ds.val), ("hidden", ds.hidden(seed))):
        res[name] = T._stratify(ds.labels[idx], predict_probs(model, ds, idx, dev), ds.shapes[idx, 2])
    res["sec"], res["peak_gb"] = round(time.time() - t0, 1), peak_gb()
    json.dump(res, open(mj, "w", encoding="utf-8"), indent=1)
    h = res["hidden"]["all"]
    print(f"[{arm} s{seed}] val={res['val']['all']['macro_f1']:.4f} hidden={h['macro_f1']:.4f} rare3={np.mean([h['per_class_f1'][CLASSES[c]] for c in USE]):.4f} "
          + " ".join(f"{CLASSES[c]}={h['per_class_f1'][CLASSES[c]]:.3f}" for c in USE) + f" {res['sec']}s peak {res['peak_gb'][0]:.2f} GB", flush=True)


if __name__ == "__main__":
    ds, dev = DS(), torch.device("cuda")
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else EPOCHS
    if ep != EPOCHS:
        R.OUT = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/1778a738747776d7363b8a78c9a8e230/move/timing"
    for s in range(3 if ep == EPOCHS else 1):
        for arm in ("move0", "draw0"):
            run(ds, arm, s, dev, ep)
