"""Label-free truth, made without looking at the wafer that will be judged. Each lot is cut in two halves (two measurements of one wafer stay in one half);
the fails of a half are added up and folded. A wafer is called positive or negative only from the OTHER half of its lot.
Null: the same added-up map with its dies shuffled inside 3x3 blocks (keeps bad dies, clusters and rings; destroys the lattice)."""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "3"
import sys
import time

from cap import cap

J = cap(float(sys.argv[1]))
import numpy as np

import maps as M
from fold import AB, fold, resid

t0, rng = time.time(), np.random.default_rng(0)
rate = np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
SH = M.SHAPES.astype(np.int64)
use = (rate > 0.002) & (rate < 0.5) & (SH[:, 2] >= 200) & (SH[:, 0] <= 96) & (SH[:, 1] <= 96)
lot = np.unique(M.LOT, return_inverse=True)[1].astype(np.int64)
prod = np.unique(SH @ np.array([10 ** 9, 10 ** 6, 1]), return_inverse=True)[1].astype(np.int64)
key = lot * 10 ** 5 + prod
run = np.nonzero(np.diff(key))[0] + 1                       # wafers of a lot are stored next to each other
beg, end = np.r_[0, run], np.r_[run, M.N]
print("groups", len(beg), "distinct", len(np.unique(key)), flush=True)


def halves(x):
    """0/1 per wafer; wafers whose maps still agree after removing the lot mean (measured twice) stay together"""
    r = x.reshape(len(x), -1).astype(np.float32)
    r -= r.mean(0)
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-6
    c, g = r @ r.T > 0.5, np.arange(len(x))
    for i in range(len(x)):
        j = np.nonzero(c[i])[0]
        g[np.isin(g, g[j])] = g[i]
    out, size = np.zeros(len(x), np.int8), [0, 0]
    for u in rng.permutation(np.unique(g)):
        s = int(size[1] < size[0]) if size[0] != size[1] else int(rng.integers(2))
        out[g == u] = s
        size[s] += (g == u).sum()
    return out, size


pool, meta, side = {}, [], np.full(M.N, -1, np.int8)
gid = np.full(M.N, -1, np.int32)
i = 0
while i < len(beg):
    j = i
    while j < len(beg) and end[j] - beg[i] <= 4096:
        j += 1
    j = max(j, i + 1)
    X = M.read(beg[i], end[j - 1] - beg[i])
    for g in range(i, j):
        q = np.arange(beg[g], end[g])
        q = q[use[q]]
        if len(q) < 8:
            continue
        h, w = SH[q[0], :2]
        x = M.native(X[q - beg[i]], h, w)
        s, size = halves(x == 2)
        if min(size) < 4:
            continue
        side[q], gid[q] = s, len(meta) // 2
        for u in (0, 1):
            pool.setdefault((int(h), int(w)), []).append((len(meta), (x[s == u] == 2).sum(0).astype(np.uint8), np.packbits(x[0] > 0)))
            meta.append((g, u, size[u]))
    if j * 20 // len(beg) > i * 20 // len(beg):
        print(f"{j}/{len(beg)} groups, {len(meta) // 2} lots kept [{time.time() - t0:.0f}s]", flush=True)
    i = j
meta = np.array(meta)


def shuffle(F, v):
    """dies of each map shuffled inside 3x3 blocks (random block offset); v: (n,h,w) bool"""
    n, h, w = F.shape
    o = rng.integers(0, 3, (n, 2))
    blk = ((np.arange(h)[None] + o[:, :1]) // 3)[:, :, None] * 1000 + ((np.arange(w)[None] + o[:, 1:]) // 3)[:, None]
    blk = blk + np.arange(n)[:, None, None] * 10 ** 6
    q = np.nonzero(v.ravel())[0]
    b = blk.ravel()[q]
    a1 = np.argsort(b, kind="stable")
    a2 = np.lexsort((rng.random(len(q)), b))
    out = F.ravel().copy()
    out[q[a1]] = F.ravel()[q[a2]]
    return out.reshape(n, h, w)


T = np.full((2, len(meta)), np.nan, np.float32)
ARG = np.zeros((2, len(meta), 2), np.int16)
for (h, w), L in pool.items():
    for s in range(0, len(L), 256):
        ids = np.array([l[0] for l in L[s:s + 256]])
        F = np.stack([l[1] for l in L[s:s + 256]]).astype(np.float32)
        v = np.stack([np.unpackbits(l[2], count=h * w).reshape(h, w) for l in L[s:s + 256]]).astype(bool)
        V = v * meta[ids, 2][:, None, None].astype(np.float32)
        for c, G in enumerate((F, shuffle(F, v))):
            quad, _, _, pos = fold(*resid(G, V))
            k = quad.argmax(1)
            T[c, ids] = quad[np.arange(len(ids)), k]
            ARG[c, ids] = np.stack([k, pos[np.arange(len(ids)), k]], 1)
np.savez("lots.npz", T=T, ARG=ARG, meta=meta, side=side, gid=gid, AB=np.array(AB), beg=beg, end=end, prod=prod.astype(np.int32))
print(f"lots with truth {len(meta) // 2} [{time.time() - t0:.0f}s]")
for t in (2.5, 3, 3.5, 4, 5, 6, 8):
    print(f"line {t}: real halves {(T[0] >= t).sum()}, shuffled {(T[1] >= t).sum()}")
import ctypes
from ctypes import wintypes


class C(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("PeakWS", "WS", "a", "b", "c", "d", "Commit", "PeakCommit")]


c = C(); c.cb = ctypes.sizeof(c)
ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(ctypes.windll.kernel32.GetCurrentProcess()), ctypes.byref(c), c.cb)
print(f"peak commit {c.PeakCommit / 2 ** 30:.2f} GB")
