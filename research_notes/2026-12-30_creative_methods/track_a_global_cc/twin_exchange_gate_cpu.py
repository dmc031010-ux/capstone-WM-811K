"""Frame-matched block exchange: a wafer twin with IDENTICAL k x k window counts. Train split only.

Move: take two b x b blocks whose surrounding frames of width k-1 are equal, swap the blocks.
Every k x k window touching a block lies inside block + frame, and the two block + frame boxes
trade contents, so the multiset of all k x k windows (hence fail count, perimeter, Euler number
for k >= 2) is exactly unchanged. Blocks swap only within the same radius bin (0.1 of the radius).

GATES fixed before the first run, for at least one k in {2, 3}:
  G1 exact: window counts equal on every wafer (asserted)
  G2 moves enough: median share of fails relocated >= 30% in Scratch, Loc, Edge-Loc
  G3 only shape is lost: some global statistic ranks real > twin in >= 80% of Scratch, Loc and
     Edge-Loc wafers, while the same statistic stays within 40-60% on `none`
"""
import os
import sys
import time

import numpy as np
from scipy import ndimage

from audit_isocut_pool_cpu import CACHE_DIR, CLASSES, DIES_PATH, STRUCT8, peak_gb, unpack2bit_np

SW = np.lib.stride_tricks.sliding_window_view
HASH = np.random.default_rng(7).integers(-2**62, 2**62, size=(16, 16), dtype=np.int64)


def codes(x, k):
    """Sorted base-3 codes of all k x k windows (x padded with 0 = outside)."""
    w = SW(np.pad(x, k - 1), (k, k)).reshape(-1, k * k).astype(np.int64)
    return np.sort(w @ (3 ** np.arange(k * k)))


def twin(x, k, rng, sweeps=120):
    f = k - 1
    x = np.pad(x, f).astype(np.int64)
    H, W = x.shape
    yy, xx = np.mgrid[:H, :W]
    for _ in range(sweeps):
        b = int(rng.integers(1, 7))
        B = b + 2 * f
        if B > min(H, W):
            continue
        win = SW(x, (B, B))
        inner = win[:, :, f:f + b, f:f + b]
        hin = np.tensordot(inner, HASH[f:f + b, f:f + b], ((2, 3), (0, 1)))
        hfr = np.tensordot(win, HASH[:B, :B], ((2, 3), (0, 1))) - hin
        cy = (yy[:win.shape[0], :win.shape[1]] + (B - 1) / 2 - (H - 1) / 2) / ((H - 2 * f) / 2)
        cx = (xx[:win.shape[0], :win.shape[1]] + (B - 1) / 2 - (W - 1) / 2) / ((W - 2 * f) / 2)
        key = hfr * 31 + np.floor(np.hypot(cy, cx) / 0.1).astype(np.int64)
        pos = np.flatnonzero((inner.min((2, 3)) > 0).ravel())
        if len(pos) < 2:
            continue
        key, hin = key.ravel()[pos], hin.ravel()[pos]
        o = np.lexsort((rng.random(len(pos)), key))
        a, c = o[:-1], o[1:]
        ok = np.flatnonzero((key[a] == key[c]) & (hin[a] != hin[c]))
        dirty = np.zeros((H, W), bool)
        nw = win.shape[1]
        for j in rng.permutation(ok)[:60]:
            y1, x1 = divmod(int(pos[a[j]]), nw)
            y2, x2 = divmod(int(pos[c[j]]), nw)
            if abs(y1 - y2) < b + f and abs(x1 - x2) < b + f:
                continue  # one block would sit inside the other's frame
            if dirty[y1:y1 + B, x1:x1 + B].any() or dirty[y2:y2 + B, x2:x2 + B].any():
                continue
            s1 = np.s_[y1 + f:y1 + f + b, x1 + f:x1 + f + b]
            s2 = np.s_[y2 + f:y2 + f + b, x2 + f:x2 + f + b]
            t = x[s1].copy()
            x[s1] = x[s2]
            x[s2] = t
            dirty[s1] = dirty[s2] = True
    return x[f:-f, f:-f]


def stats(x):
    """line = strongest straight band (z), dens = 7x7 peak share, comp = largest 8-component."""
    fail, on = x == 2, x > 0
    H, W = x.shape
    y, c = np.nonzero(on)
    v = fail[on].astype(float)
    y, c = y - (H - 1) / 2, c - (W - 1) / 2
    rate, best = v.mean(), 0.0
    for t in np.arange(24) * np.pi / 24:
        q = np.round((y * np.cos(t) + c * np.sin(t)) / 1.5).astype(int)
        q -= q.min()
        n, s = np.bincount(q), np.bincount(q, v)
        m = n >= 8
        best = max(best, ((s[m] - n[m] * rate) / np.sqrt(n[m] * rate * (1 - rate) + 1e-9)).max())
    num = ndimage.uniform_filter(fail.astype(float), 7, mode="constant")
    lab, n = ndimage.label(fail, structure=STRUCT8)
    return best, num.max(), np.bincount(lab.ravel())[1:].max() if n else 0


def main(per_class):
    t0 = time.time()
    packed = np.load(os.path.join(CACHE_DIR, "wm811k_96_packed.npy"), mmap_mode="r")
    labels = np.load(os.path.join(CACHE_DIR, "wm811k_labels.npy"))
    shapes = np.load(DIES_PATH, mmap_mode="r")
    rng = np.random.default_rng(0)  # same train split as wafer/data.py
    train = {}
    for c in range(9):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        train[c] = idx[:int(round(0.8 * len(idx)))]
    r = np.random.default_rng(42)
    print("k class      |   n | moved% | real>twin %: line dens comp | ring-rate shift")
    data = {}
    for c in (8, 6, 4, 2, 0, 1, 3):
        out = []
        for i in r.permutation(train[c]):
            h, w = int(shapes[i, 0]), int(shapes[i, 1])
            if h > 96 or w > 96:
                continue
            x = unpack2bit_np(packed[i])[((np.arange(h) + 0.5) * 96 / h).astype(int)][
                :, ((np.arange(w) + 0.5) * 96 / w).astype(int)]
            if 5 <= (x == 2).sum() < 0.9 * (x > 0).sum():
                out.append(x)
            if len(out) == per_class:
                break
        data[c] = out
    for k in (2, 3):
        for c, xs in data.items():
            moved, win, shift = [], [], []
            for x in xs:
                t = twin(x, k, r)
                assert np.array_equal(codes(x, k), codes(t, k)) and np.array_equal(x > 0, t > 0)
                fx, ft = x == 2, t == 2
                moved.append((fx & ~ft).sum() / fx.sum())
                a, b = np.array(stats(x)), np.array(stats(t))
                win.append((a > b + 1e-9) + 0.5 * (abs(a - b) <= 1e-9))
                yy, xx = np.mgrid[:x.shape[0], :x.shape[1]]
                rad = np.hypot((yy + .5) / x.shape[0] * 2 - 1, (xx + .5) / x.shape[1] * 2 - 1)
                rim = (rad > .8) & (x > 0)
                shift.append(fx[rim].mean() - ft[rim].mean())
            w = np.mean(win, 0) * 100
            print(f"{k} {CLASSES[c]:10s} | {len(xs):3d} | {np.median(moved) * 100:5.1f}  | "
                  f"{w[0]:17.1f} {w[1]:5.1f} {w[2]:5.1f} | {np.mean(shift):+.4f}", flush=True)
    print(f"elapsed {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
