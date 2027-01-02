"""Can the IsoCut pair (x+, x-) be told apart by a purely local statistic? Train split only.

Fixed before the run: if the 3x3 statistic ranks x+ above x- in >= 95% of iso-valid defect
pairs, the claim "x+ vs x- can only be solved by global connectivity" is false.
Second check: after cutting C1, does x- still look like a defect? (largest remaining
component above the 95th percentile of `none`) -> x- would then be a wrong negative.
"""
import os

import numpy as np
from scipy import ndimage

from audit_isocut_pool_cpu import CACHE_DIR, CLASSES, DIES_PATH, STRUCT8, peak_gb, unpack2bit_np


def views(f, rng):
    lab, n = ndimage.label(f, structure=STRUCT8)
    if n < 2:
        return None
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    big = int(sizes.argmax())
    k = int(sizes[big])
    if k < 4 or f.sum() - k < k:
        return None
    neg = f & (lab != big)
    # delete k dies, smallest components first, random order inside a component
    pos_idx = np.flatnonzero(neg)
    comp = lab.ravel()[pos_idx]
    order = np.lexsort((rng.random(len(comp)), comp, sizes[comp]))
    pos = f.copy()
    pos.ravel()[pos_idx[order[:k]]] = False
    assert pos.sum() == neg.sum() == f.sum() - k
    return pos, neg, k


def local_pairs(f):
    """Number of fail-fail neighbour pairs seen by a 3x3 window (no global information)."""
    f = f.astype(np.int32)
    return int((f[1:] * f[:-1]).sum() + (f[:, 1:] * f[:, :-1]).sum()
               + (f[1:, 1:] * f[:-1, :-1]).sum() + (f[1:, :-1] * f[:-1, 1:]).sum())


def largest(f):
    lab, n = ndimage.label(f, structure=STRUCT8)
    return int(np.bincount(lab.ravel())[1:].max()) if n else 0


def main():
    packed = np.load(os.path.join(CACHE_DIR, "wm811k_96_packed.npy"), mmap_mode="r")
    labels = np.load(os.path.join(CACHE_DIR, "wm811k_labels.npy"))
    shapes = np.load(DIES_PATH, mmap_mode="r")
    rng = np.random.default_rng(0)  # same train split as wafer/data.py
    train = {}
    for c in range(9):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        train[c] = idx[:int(round(0.8 * len(idx)))]
    r = np.random.default_rng(42)

    def native(i):
        f = unpack2bit_np(packed[i]) == 2
        h, w = int(shapes[i, 0]), int(shapes[i, 1])
        if h > 96 or w > 96:
            return f
        return f[((np.arange(h) + 0.5) * 96 / h).astype(int)][:, ((np.arange(w) + 0.5) * 96 / w).astype(int)]

    sel = {c: r.choice(train[c], min(len(train[c]), 3000 if c == 8 else 500), replace=False) for c in range(9)}
    thr = np.percentile([largest(native(i)) for i in sel[8]], 95)
    print(f"none largest-component P95 = {thr:.0f} dies")
    print("class      | pairs | local 3x3 ranks x+ > x- | tie   | x- still above none P95")
    for c, name in enumerate(CLASSES):
        win = tie = still = n = 0
        for i in sel[c]:
            v = views(native(i), r)
            if v is None:
                continue
            a, b = local_pairs(v[0]), local_pairs(v[1])
            n += 1
            win += a > b
            tie += a == b
            still += largest(v[1]) > thr
        if n:
            print(f"{name:10s} | {n:5d} | {win / n * 100:22.1f}% | {tie / n * 100:4.1f}% | {still / n * 100:5.1f}%")
    print(f"Peak working set: {peak_gb():.2f} GB")


if __name__ == "__main__":
    main()
