"""한 장을 여러 번 다시 잰 것처럼 읽기 (사전 등록: 사전등록.md). 학습 없음, GPU 약 12분.

사용: python -u retest.py --data D --views8 views8.npy --out O [--smoke]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research_notes", "문장으로 결함 가르치기", "code")]
import pick as P
from wafer import augment as A
from wafer import models as wm
from wafer.die_grid import _index_maps, _scatter_random

SHAPES = "F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"
CK = os.path.join(ROOT, "results")
FAM = ("회전", "재측정 약", "재측정 강", "외톨이", "격자", "D4x강", "D4x외톨이", "D4x격자")


def cells(x, hw):
    """96x96 지도 -> die 칸 값 (왼쪽 위 h x w)."""
    i = torch.arange(96, device=x.device) * 2 + 1
    r, c = (i * 96) // (2 * hw[:, :1]), (i * 96) // (2 * hw[:, 1:])
    b = torch.arange(len(x), device=x.device)[:, None, None]
    ok = (r < 96)[:, :, None] & (c < 96)[:, None, :]
    return x[b, 0, r.clamp(max=95)[:, :, None], c.clamp(max=95)[:, None, :]] * ok


def render(c, hw):
    r, k = _index_maps(hw)
    return c[torch.arange(len(c), device=c.device)[:, None, None], r[:, :, None], k[:, None, :]][:, None]


def retest(c, drop, add):
    f, g = c == 2, c == 1
    n = f.sum((1, 2), keepdim=True).float() * add / g.sum((1, 2), keepdim=True).clamp(min=1)
    c = torch.where(f & (torch.rand_like(c) < drop), 1.0, c)
    return torch.where(g & (torch.rand_like(c) < n), 2.0, c)


def lonely(c):
    f = (c == 2).float()[:, None]
    iso = ((F.max_pool2d(f, 3, 1, 1) * 0 + F.avg_pool2d(f, 3, 1, 1) * 9).round() == 1)[:, 0] & (c == 2)
    new = _scatter_random(iso.sum((1, 2)), c == 1)
    return torch.where(new, 2.0, torch.where(iso, 1.0, c))


def regrid(c, hw):
    s = torch.exp(torch.empty(len(c), 1, device=c.device).uniform_(np.log(.75), np.log(4 / 3)))
    h2 = (hw * s).round().long().clamp(8, 96)
    i = torch.arange(96, device=c.device) * 2 + 1
    r, k = (i * hw[:, :1]) // (2 * h2[:, :1]), (i * hw[:, 1:]) // (2 * h2[:, 1:])
    b = torch.arange(len(c), device=c.device)[:, None, None]
    ok = (torch.arange(96, device=c.device) < h2[:, :1])[:, :, None] & (torch.arange(96, device=c.device) < h2[:, 1:])[:, None, :]
    return c[b, r.clamp(max=95)[:, :, None], k.clamp(max=95)[:, None, :]] * ok, h2


def d4(x, v):
    x = torch.rot90(x, v % 4, (-2, -1))
    return x.flip(-1) if v >= 4 else x


def view(name, x, c, hw, v):
    if name == "회전":
        return A.hflip(A.rotate(x))
    if name == "재측정 약":
        return render(retest(c, 0.0, .026), hw)
    if name == "재측정 강":
        return render(retest(c, .10, .10), hw)
    if name == "외톨이":
        return render(lonely(c), hw)
    if name == "격자":
        return render(*regrid(c, hw))
    return d4(view({"D4x강": "재측정 강", "D4x외톨이": "외톨이", "D4x격자": "격자"}[name], x, c, hw, v), v)


def macro(y, p):
    c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9)
    return (2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)).mean()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--views8", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.smoke else "cuda"); torch.manual_seed(0); os.makedirs(a.out, exist_ok=True)
    ds = P.Pool(a.data, dev)
    used = np.zeros(len(ds.tr), bool)
    for s in range(3):
        used[np.searchsorted(ds.tr, np.load(f"{a.data}/splits/random_lab_s{s}.npy"))] = True
    idx = ds.tr[~used]; y = ds.labels[idx].astype(np.int64); V = np.load(a.views8, mmap_mode="r")
    assert V.shape[2] == len(idx)
    act = np.nonzero(np.asarray(V[..., 8]).min((0, 1)) < .99)[0]
    if a.smoke:
        act = act[::len(act) // 200][:200]
    hw = torch.from_numpy(np.load(SHAPES)[idx[act], :2].astype(np.int64)).clamp(max=96).to(dev)
    net = lambda f: P.load_net(os.path.join(CK, f), dev).eval()
    nets = [net(f"tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt") for s in range(3)]
    amp = lambda m, x: m(wm.to_input(x)).float().softmax(1)
    S = torch.zeros(len(FAM), 3, len(act), 9, device=dev); t0 = time.time(); B, bad = 200 if a.smoke else 2048, 0
    for i in range(0, len(act), B):
        j = act[i:i + B]; x = ds.fetch(idx[j], dev).float(); h = hw[i:i + B]; c = cells(x, h)
        bad += int((render(c, h) != x).flatten(1).any(1).sum())
        with torch.amp.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for k, name in enumerate(FAM):
                for v in range(1, 8):
                    z = view(name, x, c, h, v)
                    assert z.shape == x.shape
                    for s in range(3):
                        S[k, s, i:i + B] += amp(nets[s], z) / 8
    print(f"칸으로 바꿨다가 되돌렸을 때 달라진 웨이퍼 {bad}/{len(act)}장, {time.time()-t0:.0f}초", flush=True)
    base = np.asarray(V[:, 0][:, act]).astype(np.float32); D4 = np.asarray(V[:, :, act]).astype(np.float32).mean(1)
    S = S.cpu().numpy() + base[None] / 8
    np.save(os.path.join(a.out, "fam_probs.npy"), S.astype(np.float16)); np.save(os.path.join(a.out, "act.npy"), act)
    if a.smoke:
        print({n: round(float(np.abs(S[k] - base).mean()), 4) for k, n in enumerate(FAM)}); return print("점검 끝")
    half = np.random.default_rng(0).random(len(idx)) < .5
    def score(p, s, m):
        q = np.full(len(idx), 8); q[act] = p[s].argmax(1); return macro(y[m], q[m])
    T = {"한 번": base, "D4": D4, **{n: S[k] for k, n in enumerate(FAM)}}
    print("| 변환 | 절반 A 평균 | 절반 B (모델 0, 1, 2) | B 평균 |"); R = {}
    for n, p in T.items():
        R[n] = np.array([[score(p, s, m) for s in range(3)] for m in (half, ~half)]); print(f"| {n} | {R[n][0].mean():.4f} | {R[n][1].round(4).tolist()} | {R[n][1].mean():.4f} |")
    w = max(FAM[1:], key=lambda n: R[n][0].mean()); d = [(R[w][1] - R[o][1]) * 100 for o in ("D4", "회전", "한 번")]
    ok = [d[0].mean() >= .5 and (d[0] > 0).all(), d[1].mean() >= .5 and (d[1] > 0).all(), d[2].mean() >= 1.3]
    print(f"절반 A에서 고른 변환: {w}\n1. D4보다 {d[0].round(2)} 평균 {d[0].mean():+.2f}\n2. 회전보다 {d[1].round(2)} 평균 {d[1].mean():+.2f}\n3. 한 번보다 {d[2].round(2)} 평균 {d[2].mean():+.2f}\n=> {ok} {'통과' if all(ok) else '탈락'}", flush=True)
    # 진단 (판정에 쓰지 않음)
    def full(f):
        m, o = net(f), []
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(idx), 2048):
                o.append(amp(m, ds.fetch(idx[i:i + 2048], dev)).cpu().numpy())
        return np.concatenate(o)
    f1 = lambda p: macro(y, p.argmax(1)); dg = np.asarray(V[:, 0]).astype(np.float32); vote = []
    for s in range(3):
        q = [dg[s]] + [full(f"tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_{t}_best.pt") for t in ("none", "pixel")]
        vote.append([f1(z) for z in q] + [f1(sum(q))])
    print("같은 라벨, 다른 사전학습 [diegrid, none, pixel, 셋 투표]:", np.round(vote, 4).tolist(), "평균", np.round(np.mean(vote, 0), 4))
    for n, f in (("사전학습 없음", "tourney_ft_wmr131k_rzp/seed{}/wmr131k_rzp_nossl_best.pt"), *((k, "dp_kd/random/p0.05/seed{}/random_" + k + "_ssl_best.pt") for k in ("raw_kd", "raw2_kd", "dp_kd")), ("rawB 교사", "dp_kd/random/teacher_cache/rawB_s{}_best.pt")):
        try:
            r = [f1(full(f.format(s))) for s in range(3)]; print(n, np.round(r, 4).tolist(), "평균", round(float(np.mean(r)), 4), flush=True)
        except Exception as e:
            print(n, "건너뜀:", type(e).__name__, str(e)[:120], flush=True)
    print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 2))


if __name__ == "__main__":
    main()
