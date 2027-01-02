"""Low-RAM WM-811K access (labeled wafers only) and the maker of extra rare-class wafers."""
import ctypes
import math
import os
import sys
from ctypes import wintypes

import numpy as np
import torch
from scipy import ndimage

ROOT = "F:/umm_export/capstone-WM-811K"
CACHE = "F:/umm_export/umm_models/wafer_cache/"
sys.path.insert(0, ROOT)
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit  # noqa: E402

import name_moves as N  # noqa: E402

RARE = [CLASSES.index(c) for c in ("Donut", "Random", "Scratch", "Near-full")]
SOURCE = {"Donut": "Center", "Scratch": "Edge-Ring"}
NONE = CLASSES.index("none")


def peak_gb():
    class P(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "a", "b", "c", "d", "PagefileUsage", "PeakPagefileUsage")]
    p = P()
    f = ctypes.windll.kernel32.K32GetProcessMemoryInfo
    f.argtypes = [wintypes.HANDLE, ctypes.POINTER(P), wintypes.DWORD]
    ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    f(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), ctypes.sizeof(p))
    return p.PeakWorkingSetSize / 2 ** 30, p.PeakPagefileUsage / 2 ** 30


class DS(WM811K):
    """Same split as WM811K (split_seed 0); keeps only labeled wafers in RAM."""

    def __init__(self):
        self.size = 96
        self.labels = np.load(CACHE + "wm811k_labels.npy")
        self.shapes = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
        lab = np.nonzero(self.labels >= 0)[0]
        src = np.load(CACHE + "wm811k_96_packed.npy", mmap_mode="r")
        self.packed = np.empty((len(lab), 96, 24), np.uint8)
        with open(CACHE + "wm811k_96_packed.npy", "rb") as fh:  # plain reads: mapped pages would inflate the working set
            fh.seek(src.offset)
            for i in range(0, len(src), 1 << 15):
                b = np.fromfile(fh, np.uint8, min(1 << 15, len(src) - i) * 96 * 24).reshape(-1, 96, 24)
                j = np.searchsorted(lab, [i, i + len(b)])
                self.packed[j[0]:j[1]] = b[lab[j[0]:j[1]] - i]
        chk = np.random.default_rng(0).integers(0, len(lab), 50)
        assert (self.packed[chk] == src[lab[chk]]).all()
        del src
        self.pos = np.full(len(self.labels), -1, np.int64)
        self.pos[lab] = np.arange(len(lab))
        self.train, self.val, self.test = self._split(0)

    def fetch(self, idx, device):
        p = self.pos[np.asarray(idx)]
        assert (p >= 0).all()
        return unpack2bit(torch.from_numpy(self.packed[p]).to(device))

    def hidden(self, seed):
        """Training-split wafers whose labels are never used at 5 % with this seed."""
        return np.setdiff1d(self.train, self.labeled_subset(0.05, seed))


def defect_only(x, hw):
    """Keep the pass/fail map but drop failing groups smaller than max(6 dies, a quarter of the largest group)."""
    out = x.copy()
    dies = min(hw[0], 96) * min(hw[1], 96) / 96 ** 2
    g, n = ndimage.label(x == 2, np.ones((3, 3)))
    size = np.bincount(g.ravel(), minlength=n + 1) * dies
    size[0] = 0
    out[(x == 2) & (size[g] < max(6, 0.25 * size.max()))] = 1
    return out


class Maker:
    """Extra wafers of a rare class, painted on random labeled none wafers of the same 5 % subset.

    copy: a labeled wafer of the SAME class, turned/flipped, defect moved to a none wafer with a similar grid
    move: a labeled wafer of a COMMON class whose name is changed by a fixed geometric operator
    """

    def __init__(self, ds, lab, dev):
        y = ds.labels[lab]
        x = np.concatenate([ds.fetch(lab[i:i + 512], "cpu")[:, 0].numpy().astype(np.uint8) for i in range(0, len(lab), 512)])
        hw = ds.shapes[lab, :2]
        for i in np.nonzero(np.isin(y, [CLASSES.index("Donut"), CLASSES.index("Scratch")]))[0]:
            x[i] = defect_only(x[i], hw[i])  # used by `copy` only
        self.x = torch.from_numpy(x).to(dev)
        sc = np.nonzero(y == CLASSES.index("Scratch"))[0]
        d = np.minimum(hw[sc], 96)
        self.size = torch.from_numpy((x[sc] == 2).sum((1, 2)) * d.prod(1) / 96 ** 2 / d.min(1)).float().to(dev)
        self.hw = torch.from_numpy(hw.astype(np.int64)).to(dev)
        self.by = {c: torch.from_numpy(np.nonzero(y == c)[0]).to(dev) for c in range(NUM_CLASSES)}
        g = self.hw[self.by[NONE]].float().log()
        g_all = self.hw.float().log()  # near[i] = the 200 none wafers whose die grid is closest to labeled wafer i
        self.near = torch.cat([torch.cdist(q, g, p=float("inf")).add_(torch.rand(len(q), len(g), device=dev) * 1e-3).topk(
            200, largest=False).indices for q in g_all.split(1024)])
        self.dev = dev

    def pick(self, c, n):
        return self.by[c][torch.randint(len(self.by[c]), (n,), device=self.dev)]

    def __call__(self, kind, c, n):
        i = self.pick(NONE, n)
        if kind == "copy":
            s = self.pick(c, n)
            i = self.by[NONE][self.near[s, torch.randint(200, (n,), device=self.dev)]]
        canvas, hw = self.x[i].float(), self.hw[i]
        if kind == "copy":
            y, x = N.die_coords(hw)
            a = N._u(n, -math.pi, math.pi, self.dev)
            f = 1 - 2 * (torch.rand(n, 1, 1, device=self.dev) < 0.5).float()
            return N.paint(canvas, N.read(self.x[s].float(), a.sin() * f * x + a.cos() * y, a.cos() * f * x - a.sin() * y))
        name = CLASSES[c]
        if name in SOURCE:
            s = self.pick(CLASSES.index(SOURCE[name]), n)
            if name == "Donut":
                return N.center_to_donut(self.x[s].float(), canvas, hw)
            return N.ring_to_scratch(self.x[s].float(), self.hw[s], canvas, hw, self.size[torch.randint(len(self.size), (n,), device=self.dev)])
        j = self.near[i].gather(1, torch.rand(n, 200, device=self.dev).argsort(1)[:, :32])
        return N.stack(self.x[self.by[NONE][j]], canvas, *((0.25, 0.75) if name == "Random" else (0.80, 1.0)))
