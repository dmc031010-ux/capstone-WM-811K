"""Stage 2: single wafers that repeat. For every period (a,b) fold the wafer; a position counts only if it fails too often in ALL FOUR quadrants
(so a scratch, blob, ring arc or cluster cannot pass). Control: the same wafers with every failing die moved by a random step of -1..1 dies.
Gates (written before running)
  A  wafers above the line: at least 500, and at least 5 times the control rate
  B  same product, lots split in two halves: the period found most often agrees in >= 70 % of products with >= 5 such wafers in each half"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "4"
import sys
import time

from cap import cap

J = cap(1.6)
import numpy as np

import maps as M

t0, AB = time.time(), [(a, b) for a in range(1, 9) for b in range(1, 9) if a * b > 1]
rate = np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
want = (rate > 0.01) & (rate < 0.5) & (M.SHAPES[:, 2] >= 200)
rng = np.random.default_rng(0)


def box(x, k=2):
    """sum over a (2k+1)^2 window"""
    for ax in (1, 2):
        c = np.cumsum(np.pad(x, [(0, 0)] + [(k + 1, k) if i == ax else (0, 0) for i in (1, 2)]), axis=ax, dtype=np.float32)
        x = np.take(c, np.arange(2 * k + 1, c.shape[ax]), ax) - np.take(c, np.arange(0, c.shape[ax] - 2 * k - 1), ax)
    return x


COS = {}


def cosets(n, a):
    """(2a, n) indicator: half of the wafer x position modulo a"""
    if (n, a) not in COS:
        r = np.arange(n)
        m = np.zeros((2 * a, n), np.float32)
        m[(r >= n / 2) * a + r % a, r] = 1
        COS[n, a] = m
    return COS[n, a]


def fold(f, v):
    """f, v: (n,h,w) float32 fail and valid -> best statistic, its period index and its position"""
    n, h, w = f.shape
    m = np.clip(box(f * v) / np.maximum(box(v), 1), 0, 1)
    res, var = (f - m) * v, np.maximum(m * (1 - m), 0.02) * v
    best, arg = np.full(n, -9, np.float32), np.zeros((n, 3), np.int16)
    for k, (a, b) in enumerate(AB):
        A, B = cosets(h, a), cosets(w, b)
        z = (A @ res @ B.T) / np.sqrt(np.maximum(A @ var @ B.T, 0.5))
        z = z.reshape(n, 2, a, 2, b).min((1, 3)).reshape(n, -1)
        i = z.argmax(1)
        t = z[np.arange(n), i]
        up = t > best
        best[up] = t[up]
        arg[up] = np.stack([np.full(up.sum(), k), i[up] // b, i[up] % b], 1)
    return best, arg


def jitter(x):
    n, h, w = x.shape
    out = np.minimum(x, 1)
    q, r, c = np.nonzero(x == 2)
    r2, c2 = r + rng.integers(-1, 2, len(r)), c + rng.integers(-1, 2, len(r))
    ok = (r2 >= 0) & (r2 < h) & (c2 >= 0) & (c2 < w)
    ok[ok] = x[q[ok], r2[ok], c2[ok]] > 0
    r2, c2 = np.where(ok, r2, r), np.where(ok, c2, c)
    out[q, r2, c2] = 2
    return out


T = np.full((2, M.N), np.nan, np.float32)
ARG = np.zeros((2, M.N, 3), np.int16)
done = 0
for idx, h, w, x in M.stream(want):
    for s in range(0, len(idx), 512):
        i, y = idx[s:s + 512], x[s:s + 512]
        v = (y > 0).astype(np.float32)
        T[0, i], ARG[0, i] = fold((y == 2).astype(np.float32), v)
        T[1, i], ARG[1, i] = fold((jitter(y) == 2).astype(np.float32), v)
    done += len(idx)
    if done // 100000 > (done - len(idx)) // 100000:
        print(done, f"[{time.time() - t0:.0f}s]", flush=True)
np.savez("wafer_scan.npz", T=T, ARG=ARG, AB=np.array(AB))
print("scanned", done, f"[{time.time() - t0:.0f}s]")
