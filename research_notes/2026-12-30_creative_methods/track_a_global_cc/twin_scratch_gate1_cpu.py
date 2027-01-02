"""Scratch-only retest of the k=2 twin (frame-matched exchange). Train split only, wafers unused so far.

GATE fixed before the run (2027-01-01), both must hold on fresh Scratch wafers:
  A. still separable : largest 8-component ranks real > twin in >= 85% of wafers
  B. not a shortcut  : NO local rule solves it. A linear model on 3x3 window counts (all 102
                       patterns up to rotation/reflection, 5-fold by wafer) and the single count
                       "three fails in a row" must each stay <= 65%.
If B fails, the twin teaches 3x3 patterns the CNN already sees -> the operator is dropped for good.
"""
import os
import sys
import time

import numpy as np

from audit_isocut_pool_cpu import CACHE_DIR, DIES_PATH, peak_gb, unpack2bit_np
from twin_exchange_gate_cpu import SW, codes, stats, twin

BITS = 1 << np.arange(9)


def canon():
    """512 binary 3x3 patterns -> index of their rotation/reflection class (102 classes)."""
    out = np.zeros(512, int)
    for c in range(512):
        p = ((c >> np.arange(9)) & 1).reshape(3, 3)
        out[c] = min(int(q.ravel() @ BITS) for r in range(4) for q in (np.rot90(p, r), np.rot90(p, r).T))
    return np.unique(out, return_inverse=True)[1]


CANON = canon()


def local33(x):
    w = SW(x, (3, 3)).reshape(-1, 9)
    w = w[w.min(1) > 0] == 2
    return np.sqrt(np.bincount(CANON[w @ BITS], minlength=CANON.max() + 1))


def triples(x):
    f = (x == 2).astype(int)
    return ((f[2:] * f[1:-1] * f[:-2]).sum() + (f[:, 2:] * f[:, 1:-1] * f[:, :-2]).sum()
            + (f[2:, 2:] * f[1:-1, 1:-1] * f[:-2, :-2]).sum() + (f[2:, :-2] * f[1:-1, 1:-1] * f[:-2, 2:]).sum())


def paired_acc(d, rng):
    """d = feature(real) - feature(twin). Held-out share of pairs with w.d > 0 (logistic, L2)."""
    s = d.std(0)
    d = d[:, s > 0] / s[s > 0]
    fold, hit = rng.permutation(len(d)) % 5, np.zeros(len(d))
    for k in range(5):
        a, w = d[fold != k], np.zeros(d.shape[1])
        for _ in range(500):
            w -= 0.5 * (-(a * (1 / (1 + np.exp(np.clip(a @ w, -30, 30))))[:, None]).mean(0) + 0.05 * w)
        z = d[fold == k] @ w
        hit[fold == k] = (z > 0) + 0.5 * (z == 0)
    return hit.mean() * 100


def main(n):
    t0 = time.time()
    packed = np.load(os.path.join(CACHE_DIR, "wm811k_96_packed.npy"), mmap_mode="r")
    labels = np.load(os.path.join(CACHE_DIR, "wm811k_labels.npy"))
    shapes = np.load(DIES_PATH, mmap_mode="r")
    rng = np.random.default_rng(0)  # same train split as wafer/data.py
    train = {}
    for c in range(9):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        train[c] = idx[:int(round(0.8 * len(idx)))]
    order, r = {}, np.random.default_rng(42)  # same wafer order as the first gate
    for c in (8, 6):
        order[c] = r.permutation(train[c])
    r = np.random.default_rng(1)
    for c, name in ((6, "Scratch"), (8, "none")):
        xs = []
        for i in order[c]:
            h, w = int(shapes[i, 0]), int(shapes[i, 1])
            if h > 96 or w > 96:
                continue
            x = unpack2bit_np(packed[i])[((np.arange(h) + 0.5) * 96 / h).astype(int)][
                :, ((np.arange(w) + 0.5) * 96 / w).astype(int)]
            if 5 <= (x == 2).sum() < 0.9 * (x > 0).sum():
                xs.append(x)
            if len(xs) == 100 + n:
                break
        xs = xs[100:]  # the first 100 were used by the first gate
        d, comp, tri = [], [], []
        for x in xs:
            t = twin(x, 2, r)
            assert np.array_equal(codes(x, 2), codes(t, 2))
            d.append(local33(x) - local33(t))
            a, b = stats(x)[2], stats(t)[2]
            comp.append((a > b) + 0.5 * (a == b))
            a, b = triples(x), triples(t)
            tri.append((a > b) + 0.5 * (a == b))
        print(f"{name:8s} n={len(xs):3d} | largest component {np.mean(comp) * 100:5.1f}% | "
              f"3x3 linear {paired_acc(np.array(d), r):5.1f}% | three in a row {np.mean(tri) * 100:5.1f}%", flush=True)
    print(f"elapsed {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
