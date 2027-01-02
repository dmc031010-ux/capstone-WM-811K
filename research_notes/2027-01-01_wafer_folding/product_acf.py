"""Stage 1: does the average fail map of a product repeat with a fixed period (exposure shot or probe card)?
High-pass the product mean map, take its autocorrelation, score every period (a, b); surrogate = same map with dies shuffled inside 3x3 blocks."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(1.6)
import numpy as np
from scipy.ndimage import uniform_filter

import maps as M

t0 = time.time()
rate = np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
want = (rate > 0.002) & (rate < 0.5)
code = M.SHAPES[:, 0].astype(np.int64) * 10 ** 9 + M.SHAPES[:, 1] * 10 ** 6 + M.SHAPES[:, 2]
u, inv, cnt = np.unique(code, return_inverse=True, return_counts=True)
print(f"wafers {M.N}, used {want.sum()}, products (h,w,dies) {len(u)}, with >=300 wafers {(cnt >= 300).sum()}", flush=True)
F, V, n = {}, {}, {}
for idx, h, w, x in M.stream(want):
    for p in np.unique(inv[idx]):
        if cnt[p] < 300:
            continue
        y = x[inv[idx] == p]
        F[p] = F.get(p, 0) + (y == 2).sum(0, dtype=np.int64)
        V[p] = V.get(p, 0) + (y > 0).sum(0, dtype=np.int64)
        n[p] = n.get(p, 0) + len(y)
print(f"maps read [{time.time() - t0:.0f}s], products kept {len(F)}", flush=True)
np.savez("product_means.npz", **{f"F{p}": F[p] for p in F}, **{f"V{p}": V[p] for p in F}, prods=np.array(list(F)), n=np.array([n[p] for p in F]), code=u[list(F)])
L = 12


def score(m, on):
    """m: mean fail map, on: interior mask -> table of period scores"""
    num, den = uniform_filter(np.where(on, m, 0.0), 5, mode="constant"), uniform_filter(on.astype(float), 5, mode="constant")
    z = np.where(on, m - num / np.maximum(den, 1e-9), 0.0)
    z = np.where(on, (z - z[on].mean()) / (z[on].std() + 1e-12), 0.0)
    z = np.clip(z, -4, 4)
    h, w = z.shape
    pad = lambda a: np.pad(a.astype(float), ((0, L + 1), (0, L + 1)))
    f, g = np.fft.rfft2(pad(z), (h + L + 1, w + L + 1)), np.fft.rfft2(pad(on), (h + L + 1, w + L + 1))
    ac, nn = (np.fft.irfft2(np.abs(q) ** 2, (h + L + 1, w + L + 1)) for q in (f, g))
    lag = [(i, j) for i in range(0, min(L, h - 4) + 1) for j in range(-min(L, w - 4), min(L, w - 4) + 1) if (i > 0 or j > 0) and max(abs(i), abs(j)) >= 2]
    r = np.array([ac[i, j] / max(nn[i, j], 1) if nn[i, j] > 60 else np.nan for i, j in lag])
    lag = np.array(lag)
    ok = ~np.isnan(r)
    lag, r = lag[ok], r[ok]
    out = {}
    for a in range(1, 11):
        for b in range(1, 11):
            if a * b == 1:
                continue
            hit = (lag[:, 0] % a == 0) & (lag[:, 1] % b == 0)
            if hit.sum() < 6 or (~hit).sum() < 6:
                continue
            out[a, b] = (r[hit].mean() - r[~hit].mean()) * np.sqrt(hit.sum()) / (r[~hit].std() + 1e-9), r[hit].mean()
    return out


rng, rows = np.random.default_rng(0), []
for p in F:
    v = V[p] > 0.5 * n[p]
    h, w = v.shape
    y, x = np.meshgrid((2 * np.arange(h) + 1) / h - 1, (2 * np.arange(w) + 1) / w - 1, indexing="ij")
    on = v & (np.hypot(y, x) < 0.85)
    if on.sum() < 150:
        continue
    m = F[p] / np.maximum(V[p], 1)
    s = score(m, on)
    k = max(s, key=lambda q: s[q][0])
    m2 = m.copy()                                                # surrogate: shuffle inside 3x3 blocks
    for i in range(0, h, 3):
        for j in range(0, w, 3):
            q = m2[i:i + 3, j:j + 3]
            t = q[on[i:i + 3, j:j + 3]]
            q[on[i:i + 3, j:j + 3]] = rng.permutation(t)
    s2 = score(m2, on)
    k2 = max(s2, key=lambda q: s2[q][0])
    rows.append((s[k][0], s[k][1], k, s2[k2][0], s2[k2][1], k2, h, w, int(on.sum()), n[p], int(u[p] % 10 ** 6)))
rows.sort(key=lambda r: -r[1])
print(f"scored products {len(rows)} [{time.time() - t0:.0f}s]")
real, fake = np.array([r[1] for r in rows]), np.array([r[4] for r in rows])
for th in (0.1, 0.2, 0.3, 0.4, 0.5):
    print(f"mean autocorrelation at the best period > {th}: real {np.sum(real > th)}, shuffled {np.sum(fake > th)}")
print("score  acf   (a,b)   | shuffled score acf (a,b) | grid h w interior wafers dies")
for r in rows[:40]:
    print(f"{r[0]:6.1f} {r[1]:5.2f}  {str(r[2]):8} | {r[3]:6.1f} {r[4]:5.2f} {str(r[5]):8} | {r[6]:3d} {r[7]:3d} {r[8]:5d} {r[9]:6d} {r[10]}")
