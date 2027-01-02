"""Streams all 811,457 wafer maps as native die grids, grouped by product grid (h, w), in low memory."""
import numpy as np

CACHE = "F:/umm_export/umm_models/wafer_cache/"
SHAPES = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
LABELS = np.load(CACHE + "wm811k_labels.npy")
LOT = np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy")
S = 96
_LUT = np.array([[(b >> s) & 3 for s in (0, 2, 4, 6)] for b in range(256)], np.uint8)


def _order():
    """Bit order used by the cache, checked against the project's own decoder (once; the answer is kept in order.npz so later scripts need no torch)."""
    import os
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "order.npz")
    if os.path.exists(f):
        z = np.load(f)
        return z["lut"], int(z["off"]), int(z["n"])
    lut, off, n = _check()
    np.savez(f, lut=lut, off=off, n=n)
    return lut, off, n


def _check():
    import sys
    sys.path.insert(0, "F:/umm_export/capstone-WM-811K")
    import torch
    from wafer.data import unpack2bit
    src = np.load(CACHE + "wm811k_96_packed.npy", mmap_mode="r")
    p = np.array(src[1000:1002])
    ref = unpack2bit(torch.from_numpy(p))[:, 0].numpy().astype(np.uint8)
    for lut in (_LUT, _LUT[:, ::-1]):
        if (lut[p].reshape(2, S, S) == ref).all():
            return lut, src.offset, len(src)
    raise RuntimeError("unknown packing")


LUT, OFF, N = _order()


def stream(want, chunk=8192):
    """want: bool mask over all wafers. Yields (indices, h, w, maps uint8 (n,h,w)) for grids up to 96x96."""
    with open(CACHE + "wm811k_96_packed.npy", "rb") as fh:
        fh.seek(OFF)
        for i in range(0, N, chunk):
            b = np.fromfile(fh, np.uint8, min(chunk, N - i) * S * S // 4).reshape(-1, S, S // 4)
            j = np.nonzero(want[i:i + len(b)])[0]
            if not len(j):
                continue
            hw = SHAPES[i + j, :2]
            for h, w in np.unique(hw, axis=0):
                if h > S or w > S:
                    continue
                k = j[(hw[:, 0] == h) & (hw[:, 1] == w)]
                r, c = (((np.arange(n) + 0.5) * S / n).astype(int) for n in (h, w))
                yield i + k, int(h), int(w), LUT[b[k][:, r]].reshape(len(k), h, S)[:, :, c]


def read(i, n):
    """n consecutive wafers from index i as 96x96 uint8 maps"""
    with open(CACHE + "wm811k_96_packed.npy", "rb") as fh:
        fh.seek(OFF + i * S * S // 4)
        return LUT[np.fromfile(fh, np.uint8, n * S * S // 4)].reshape(n, S, S)


def native(x, h, w):
    """96x96 maps back to the die grid (exact for h, w <= 96)"""
    r, c = (((np.arange(n) + 0.5) * S / n).astype(int) for n in (h, w))
    return x[:, r][:, :, c]
