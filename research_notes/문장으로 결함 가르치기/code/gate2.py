"""결함 라벨 0장 시험. 사용: gate2.py DATA OUT SEED  (사전 등록: ../사전_등록_라벨0장.md)

free: 배경 = 비라벨 / norm: 배경 = 라벨 정상 / ft: free 모델을 라벨 5%로 이어 학습
DATA 는 run_case_control_ft.py 와 같은 묶음, 그리기 코드는 gen8_{SEED}.py
"""
import importlib
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

import run_spwnet_v2_tournament as T
from run_spwnet_bench import compute_metrics, predict_probs
from scripts.run_case_control_ft import Data
from wafer import augment as A
from wafer import die_grid as G
from wafer import models as wm
from wafer.data import CLASSES, unpack2bit
from wafer.engine import BalancedSampler, set_seed

S, K, V = 96, 8, 2                                    # 그림 크기, 결함 종류 수, 배경마다 종류별 그림 수
TARGET = [8, 6, 4, 2, 0, 1, 3, 5, 7]                  # 0 none, P1 Scratch, P2 Loc, P3 Edge-Loc, P4 Center, P5 Donut, P6 Edge-Ring, P7 Random, P8 Near-full
PAPER = dict(Center=1747, Donut=502, Edge=3430, Loc=1830, Random=555, Scratch=936)   # arXiv 2610.35080 의 시험 장수
NONE = 8


def draw_chunk(job):
    seed, part, hw = job
    draw, rng = importlib.import_module(f"gen8_{seed}").draw, np.random.default_rng([1000 + seed, part])
    out = np.zeros((len(hw), K, V, S, S), np.uint8)
    for n, (R, C) in enumerate(hw):
        for k in range(K):
            for v in range(V):
                p = draw(k + 1, int(R), int(C), rng)
                assert p.shape == (R, C) and np.isfinite(p).all(), (k + 1, R, C)
                out[n, k, v, :R, :C] = np.round(p.clip(0, 1) * 255)
    return out


def fields(seed, hw):
    with Pool(2) as pool:
        return torch.from_numpy(np.concatenate(pool.map(draw_chunk, [(seed, i, h) for i, h in enumerate(np.array_split(hw, 2))])))


def train(seed, Xb, hb, fl, dev, steps=1000, bs=256):
    """gate0.py 의 llm 조건과 같은 학습. 종류만 8개로 늘렸다."""
    torch.manual_seed(seed)
    m, tgt = wm.build_model("wmr131k_rzp", 9).to(dev), torch.tensor(TARGET, device=dev)
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps)
    for _ in range(steps):
        with torch.no_grad():
            i = torch.randint(len(Xb), (bs,), device=dev)
            x, hw = unpack2bit(Xb[i]), hb[i]
            k, v = torch.randint(K, (bs,), device=dev), torch.randint(V, (bs,), device=dev)
            q = fl[i, k, v].float() / 255
            kind = torch.where(torch.rand(bs, device=dev) < .25, 0, k + 1)
            c = G.to_pixels(torch.rand_like(q) < q, hw) & (x[:, 0] == 1) & (kind > 0)[:, None, None]
            kind = torch.where(c.sum((1, 2)) > 0, kind, 0)
            x = A.hflip(A.rotate(torch.where(c[:, None], 2., x)))
        loss = F.cross_entropy(m(wm.to_input(x)), tgt[kind])
        o.zero_grad()
        loss.backward()
        o.step()
        sch.step()
    return m.eval(), loss.item()


def paper_score(prob, y):
    """상대 논문과 같은 6종 채점: none, Near-full 은 답에서 빼고 Edge-Loc + Edge-Ring = Edge."""
    p = prob.copy()
    p[:, [NONE, CLASSES.index("Near-full")]] = -1
    name = np.array(["Edge" if c.startswith("Edge") else c for c in CLASSES])
    t, h = name[y], name[p.argmax(1)]
    acc = {c: float((h[t == c] == c).mean()) for c in PAPER}
    return dict(per_class=acc, macro=float(np.mean(list(acc.values()))),
                overall=sum(acc[c] * n for c, n in PAPER.items()) / sum(PAPER.values()),
                confusion={a: {b: int(((t == a) & (h == b)).sum()) for b in PAPER} for a in PAPER})


def with_threshold(prob, thr):
    """log p(결함) - log p(none) 이 thr 를 넘을 때만 결함으로 부른다."""
    lp = np.log(np.maximum(prob, 1e-12))
    out = lp.copy()
    out[:, NONE] += thr
    return np.exp(out - out.max(1, keepdims=True))


def finetune(m, ds, lab, seed, dev, epochs=60, steps=28):
    set_seed(seed)
    va, te = ds.split["va"], ds.split["te"]
    o = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sch, scaler = T._make_scheduler(o, epochs * steps, 5 * steps), torch.amp.GradScaler(enabled=dev.type == "cuda")
    sampler, best, keep = BalancedSampler(ds.labels[lab], seed, power=0.35), -1.0, None
    for ep in range(1, epochs + 1):
        m.train()
        for _ in range(steps):
            idx = lab[sampler(256)]
            with torch.no_grad():
                x = wm.to_input(A.hflip(A.rotate(ds.fetch(idx, dev))))
            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = F.cross_entropy(m(x), torch.from_numpy(ds.labels[idx]).to(dev))
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(o)
            scaler.update()
            if scaler.get_scale() >= before:
                sch.step()
        v = compute_metrics(ds.labels[va], predict_probs(m, ds, va, dev))["macro_f1"]
        if v > best:
            best, best_ep, keep = v, ep, {k: t.detach().clone() for k, t in m.state_dict().items()}
    m.load_state_dict(keep)
    return dict(best_ep=best_ep, **{n: T._stratify(ds.labels[i], predict_probs(m, ds, i, dev), ds.shapes[i, 2])
                                    for n, i in (("val", va), ("test", te))}), keep


def main():
    data, out, seed, t0 = sys.argv[1], sys.argv[2], int(sys.argv[3]), time.time()
    steps, epochs = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1000, 60)   # 점검용으로만 줄인다
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out, exist_ok=True)
    ds = Data(data, "random", dev)
    lab, va, te = ds.split[f"lab_s{seed}"], ds.split["va"], ds.split["te"]
    none = np.random.default_rng(7).permutation(lab[ds.labels[lab] == NONE])
    rest = none[3000:]                                 # 문턱을 정할 때만 쓰는 정상
    u_all = np.load(os.path.join(data, "unlab_index.npz"))["all"]
    rows = np.random.default_rng(70 + seed).choice(ds.any_rows, 3000, replace=False)
    D = np.nonzero((ds.labels >= 0) & (ds.labels != NONE) & (ds.labels != CLASSES.index("Near-full")))[0]
    res = dict(seed=seed, n_defects=len(D), n_threshold_none=len(rest))
    for cond, bg, X in (("free", u_all[rows], ds.u_packed[torch.from_numpy(rows).to(dev)]),
                        ("norm", none[:3000], ds.packed[torch.from_numpy(ds.pos[none[:3000]]).to(dev)])):
        hw = ds.shapes[bg, :2].clip(max=S)
        fl = fields(seed, hw).to(dev)
        t_draw = time.time() - t0
        m, loss = train(seed, X, torch.from_numpy(hw).to(dev), fl, dev, steps)
        del fl
        r = dict(loss=loss, paper6=paper_score(predict_probs(m, ds, D, dev), ds.labels[D]))
        pr = {n: predict_probs(m, ds, i, dev) for n, i in (("rest", rest), ("val", va), ("test", te))}
        lp = np.log(np.maximum(pr["rest"], 1e-12))
        thr = float(np.quantile(lp[:, :NONE].max(1) - lp[:, NONE], .99))
        for n, i in (("val", va), ("test", te)):
            r[n] = T._stratify(ds.labels[i], pr[n], ds.shapes[i, 2])
            r[n + "_none99"] = T._stratify(ds.labels[i], with_threshold(pr[n], thr), ds.shapes[i, 2])
        res[cond] = dict(r, thr=thr)
        torch.save(m.state_dict(), os.path.join(out, f"{cond}_s{seed}.pt"))
        p6 = r["paper6"]
        print(f"[{cond} s{seed}] paper6 macro={p6['macro']*100:.1f} overall={p6['overall']*100:.1f}",
              {c: round(a * 100, 1) for c, a in p6["per_class"].items()},
              f"| 9cls macroF1 val/test argmax={r['val']['all']['macro_f1']:.4f}/{r['test']['all']['macro_f1']:.4f}"
              f" none99={r['val_none99']['all']['macro_f1']:.4f}/{r['test_none99']['all']['macro_f1']:.4f}"
              f" loss={loss:.3f} draw={t_draw:.0f}s {time.time()-t0:.0f}s", flush=True)
        if cond == "free":
            zero = m
    res["ft"], sd = finetune(zero, ds, lab, seed, dev, epochs)
    torch.save(sd, os.path.join(out, f"ft_s{seed}.pt"))
    with open(os.path.join(out, f"gate2_s{seed}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    v, t = res["ft"]["val"]["all"], res["ft"]["test"]["all"]
    print(f"[ft s{seed}] val={v['macro_f1']:.4f}@{res['ft']['best_ep']} test={t['macro_f1']:.4f} "
          f"S={v['per_class_f1']['Scratch']:.4f}/{t['per_class_f1']['Scratch']:.4f} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
