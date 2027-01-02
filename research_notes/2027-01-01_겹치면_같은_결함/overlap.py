"""변형해서 겹치면 같은 결함인가 (사전등록.md). 사용: overlap.py --data D --pick P --out O --half dev|judge [--free F --top N]"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "문장으로 결함 가르치기", "code"))
import pick as P

NAMES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
DEF7 = [0, 1, 2, 3, 4, 5, 6]
G, R, S = 48, 12, 48                                            # 직교 격자, 반지름 칸, 각도 칸
FREE, TOPS = ("F0", "F1", "F2", "F3"), (1, 5)
TF = [(a, b, t) for t in (0., -.2, .2) for a in (1., .7, 1.4) for b in (1., .7, 1.4)]   # 0번은 그대로
SUB = {"F1": [0], "F2": list(range(9)), "F3": list(range(27))}


def native(x, h, w):
    """96x96 그림에서 원래 die 지도를 되찾는다(그림보다 큰 격자는 96까지)."""
    h, w = min(h, 96), min(w, 96)
    r, c = ((np.arange(h) + .5) * 96 / h).astype(int), ((np.arange(w) + .5) * 96 / w).astype(int)
    return x[np.ix_(r, c)]


def splat(y, x, v):
    m = np.zeros((G, G), np.float32)
    np.add.at(m, (np.clip(((y + 1) / 2 * G).astype(int), 0, G - 1), np.clip(((x + 1) / 2 * G).astype(int), 0, G - 1)), v)
    return m


def maps(ds, idx, dims, rng):
    """웨이퍼마다 절반 A, 절반 B, 전체의 초과 불량 지도 (N,3,G,G)."""
    out = np.zeros((len(idx), 3, 2, G, G), np.float32)
    X = ds.fetch(idx, torch.device("cpu")).numpy().reshape(-1, 96, 96)
    for i, (x, (h, w)) in enumerate(zip(X, dims)):
        d = native(x, h, w)
        r, c = np.nonzero(d > 0)
        y, xx, f = (r + .5) / d.shape[0] * 2 - 1, (c + .5) / d.shape[1] * 2 - 1, (d[r, c] == 2).astype(np.float32)
        a = np.zeros(len(r), bool)
        a[rng.permutation(len(r))[:len(r) // 2]] = True
        for j, m in enumerate((a, ~a, a | ~a)):
            out[i, j, 0], out[i, j, 1] = splat(y[m], xx[m], f[m] - f[m].mean()), splat(y[m], xx[m], 1.)
    t = torch.from_numpy(out).flatten(0, 2)[:, None]
    g = torch.exp(-torch.arange(-4, 5.) ** 2 / (2 * 1.3 ** 2))
    k = (g[:, None] * g[None] / g.sum() ** 2)[None, None]
    t = F.conv2d(t, k, padding=4).view(len(idx), 3, 2, G, G)
    dens = t[:, :, 1]
    return t[:, :, 0] / (dens + .5 * dens.amax((2, 3), keepdim=True))


def polar_pts():
    r, th = (torch.arange(R) + .5) / R, torch.arange(S) * 2 * np.pi / S
    r, th = torch.meshgrid(r, th, indexing="ij")
    return torch.stack([r * th.cos(), r * th.sin()], -1), r.sqrt()


def unit(p):
    return p / p.flatten(-2).norm(dim=-1)[..., None, None].clamp(min=1e-6)


def cand_polar(m):
    pts, w = polar_pts()
    p = F.grid_sample(m, pts[None].expand(len(m), -1, -1, -1), align_corners=False)
    return unit(p * w)


def bank_polar(m):
    """본보기마다 27가지로 늘리고 옮긴 극좌표 지도 (T,27,R,S)."""
    pts, w = polar_pts()
    yy, xx = torch.meshgrid((torch.arange(G) + .5) / G * 2 - 1, (torch.arange(G) + .5) / G * 2 - 1, indexing="ij")
    res = []
    for e in m:
        q = e.clamp(min=0) ** 2
        q = q / q.sum().clamp(min=1e-9)
        c = torch.stack([(q * xx).sum(), (q * yy).sum()])
        dx, dy = xx - c[0], yy - c[1]
        U = torch.linalg.eigh(torch.tensor([[(q * dx * dx).sum(), (q * dx * dy).sum()], [(q * dx * dy).sum(), (q * dy * dy).sum()]]))[1]
        u = c / c.norm().clamp(min=1e-3) * min(1., float(c.norm()) / .1)
        g = []
        for a, b, t in TF:
            z = (pts - c - t * u) @ U / torch.tensor([a, b]) @ U.T + c
            g.append(z)
        p = F.grid_sample(e[None, None].expand(len(TF), 1, G, G), torch.stack(g), align_corners=False)[:, 0]
        res.append(unit(p * w))
    return torch.stack(res)


def match(C, B, cls, chunk=32):
    """반환: 숨긴 절반 점수 s[free][top] (N,9), 맞춘 절반과 숨긴 절반의 겹침 평균."""
    T, K = B.shape[:2]
    fb = torch.fft.rfft(B.reshape(T * K, R, S)).permute(2, 1, 0)                 # (freq,R,TK)
    fb = torch.cat([fb.conj(), fb], 2)                                          # 그대로 / 뒤집기
    N, out, gap = len(C), {}, []
    for f in FREE:
        for n in TOPS:
            out[f, n] = torch.zeros(N, 9)
    for i in range(0, N, chunk):
        fc = torch.fft.rfft(C[i:i + chunk, :2]).permute(3, 1, 0, 2)              # (freq,2,b,R)
        cc = torch.fft.irfft((fc.flatten(1, 2) @ fb).permute(1, 2, 0), n=S)      # (2b,2TK,S)
        b = cc.shape[0] // 2
        cc = cc.view(2, b, 2, T, K, S)
        for a in range(2):
            A, H = cc[a], cc[1 - a]
            m, arg = A.max(-1)                                                  # (b,2,T,K)
            h = H.gather(-1, arg[..., None])[..., 0]
            for f in FREE:
                if f == "F0":
                    ma, hh = A[:, 0, :, 0, 0], H[:, 0, :, 0, 0]
                else:
                    s = SUB[f]
                    ma, j = m[..., s].permute(0, 2, 1, 3).flatten(2).max(-1)
                    hh = h[..., s].permute(0, 2, 1, 3).flatten(2).gather(-1, j[..., None])[..., 0]
                for k in range(9):
                    t = (cls == k).nonzero()[:, 0]
                    for n in TOPS:
                        v, o = ma[:, t].topk(min(n, len(t)), 1)
                        out[f, n][i:i + b, k] += hh[:, t].gather(1, o).mean(1) / 2
                if f == "F3":
                    gap.append((ma.max(1)[0].mean().item(), hh.gather(1, ma.argmax(1, True)).mean().item()))
    return out, np.mean(gap, 0)


def rank(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "pick", "out", "half"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--free"); ap.add_argument("--top", type=int)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    torch.set_num_threads(6); torch.set_grad_enabled(False)
    ds = P.Pool(a.data, torch.device("cpu"))
    shp = np.load(os.path.join(a.data, "wm811k_shapes_dies.npy"))
    Y, D = ds.labels[ds.tr], shp[ds.tr, :2].astype(int)
    # 되찾은 die 지도가 맞는지: 기록된 die 수와 비교
    chk = np.random.default_rng(9).choice(len(Y), 300, replace=False)
    X = ds.fetch(ds.tr[chk], torch.device("cpu")).numpy().reshape(-1, 96, 96)
    ok = [abs((native(x, *D[i]) > 0).sum() / shp[ds.tr[i], 2] - 1) < .02 for x, i in zip(X, chk) if max(D[i]) <= 96]
    print(f"die 수가 2% 안에서 맞는 비율 {np.mean(ok):.3f} ({len(ok)}장)", flush=True)
    half = np.random.default_rng(77).random(len(Y)) < .5
    half = half if a.half == "dev" else ~half
    rows = []
    for s in a.seeds:
        t0, rng = time.time(), np.random.default_rng(100 + s)
        M = np.load(os.path.join(a.pick, f"m5_s{s}.npy"))
        lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
        un = half.copy(); un[lab] = False
        tpl = np.concatenate([rng.permutation(lab[Y[lab] == k])[:20] for k in range(9)])
        B = bank_polar(maps(ds, ds.tr[tpl], D[tpl], rng)[:, 2])
        m1 = M.argmax(1)
        cand = [rng.permutation(np.nonzero(un & (m1 == k))[0])[:a.n] for k in DEF7]
        bal = [rng.permutation(np.nonzero(un & (Y == k))[0])[:100] for k in range(9)]
        idx = np.concatenate(cand + bal)
        C = torch.cat([cand_polar(maps(ds, ds.tr[z], D[z], rng)) for z in np.array_split(idx, 8)])
        sc, gap = match(C, B, torch.from_numpy(Y[tpl]))
        sizes = np.cumsum([0] + [len(z) for z in cand + bal])
        res = {"seed": s, "gap_fit": gap[0], "gap_hidden": gap[1], "n": [len(z) for z in cand]}
        for (f, n), v in sc.items():
            v = v.numpy(); e = np.zeros((3, 7))
            for j, k in enumerate(DEF7):
                z, q = cand[j], v[sizes[j]:sizes[j + 1]]
                o = q[:, k] - np.delete(q, k, 1).max(1)
                half_n, bad, conf = len(z) // 2, Y[z] != k, rank(M[z, k])
                for r, key in enumerate((conf, rank(o), conf + rank(o))):
                    e[r, j] = bad[np.argsort(-key, kind="stable")[:half_n]].mean()
            pb, yb = v[sizes[7]:].argmax(1), np.repeat(np.arange(9), [len(z) for z in bal])
            res[f"{f}_{n}"] = {"conf": e[0].tolist(), "overlap": e[1].tolist(), "both": e[2].tolist(),
                               "name_recall": [float((pb[yb == k] == k).mean()) for k in range(9)]}
        rows.append(res)
        print(f"[s{s}] {time.time()-t0:.0f}s 대상 {res['n']} | 겹침: 맞춘 절반 {gap[0]:.3f}, 숨긴 절반 {gap[1]:.3f}", flush=True)
    show = [(f, n) for f in FREE for n in TOPS]
    print(f"\n{'설정':6s} 틀린 비율(%) 확신도 / 겹침 / 함께 | 시드별 함께 | 겹침만으로 이름 맞힘(%)")
    for f, n in show:
        q = [r[f"{f}_{n}"] for r in rows]
        m = lambda key: np.array([np.mean(x[key]) for x in q]) * 100
        print(f"{f}_{n}: {m('conf').mean():.2f} / {m('overlap').mean():.2f} / {m('both').mean():.2f} | {m('both').round(2).tolist()} 대 {m('conf').round(2).tolist()} | {m('name_recall').mean():.1f}")
    f, n = (a.free, a.top) if a.free else min(show[2:], key=lambda z: np.mean([r[f"{z[0]}_{z[1]}"]["both"] for r in rows]))
    q = lambda key, ff=f: np.array([r[f"{ff}_{n}"][key] for r in rows]) * 100
    print(f"\n고른 설정 {f}_{n}, 종류별(%)")
    for j, k in enumerate(DEF7):
        print(f"  {NAMES[k]:10s} 확신도 {q('conf')[:, j].mean():5.1f} 겹침 {q('overlap')[:, j].mean():5.1f} 함께 {q('both')[:, j].mean():5.1f} | 겹침만으로 이름 맞힘 {q('name_recall')[:, k].mean():.0f}")
    print(f"  none       겹침만으로 이름 맞힘 {q('name_recall')[:, 8].mean():.0f}")
    c, b, z = q("conf").mean(1), q("both").mean(1), q("both", "F0").mean(1)
    g1, g2 = b.mean() <= .8 * c.mean() and (b < c).all(), (b < z).all()
    print(f"기준 1: {c.mean():.2f} -> {b.mean():.2f} (상대 {100*(b.mean()/c.mean()-1):+.1f}%) {'통과' if g1 else '실패'} | 기준 2: F0 {z.round(2).tolist()} 대 {b.round(2).tolist()} {'통과' if g2 else '실패'}")
    json.dump(rows, open(os.path.join(a.out, a.half + ".json"), "w"))
    import ctypes
    from ctypes import wintypes as W
    class M_(ctypes.Structure):
        _fields_ = [("cb", W.DWORD), ("pf", W.DWORD)] + [(x, ctypes.c_size_t) for x in ("peak", "ws", "a", "b", "c", "d", "e", "f")]
    k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = W.HANDLE
    pm = M_(); pm.cb = ctypes.sizeof(pm)
    ctypes.windll.psapi.GetProcessMemoryInfo(W.HANDLE(k32.GetCurrentProcess()), ctypes.byref(pm), pm.cb)
    print(f"최대 RAM {pm.peak/2**30:.2f} GB")


if __name__ == "__main__":
    main()
