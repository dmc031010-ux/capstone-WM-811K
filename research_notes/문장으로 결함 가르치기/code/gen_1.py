"""Random failure-pattern simulator for disc-shaped objects tested on an R x C grid.

draw(kind, R, C, rng) returns the per-cell failure probability of one new
random variation of pattern `kind` (1..6).

Coordinates are normalised so that the disc is the unit circle, whatever the
aspect ratio of the cells.
"""
from functools import lru_cache

import numpy as np

__all__ = ["draw"]

# Minimum expected number of failing cells inside the disc, per pattern, so
# that even faint cases on small grids still show the pattern.
_MIN_FAILS = {1: 5.0, 2: 5.0, 3: 4.0, 4: 6.0, 5: 14.0, 6: 18.0}


class _Grid:
    """Geometry that depends only on the grid size."""

    def __init__(self, R, C):
        self.R, self.C = R, C
        self.hx, self.hy = 2.0 / C, 2.0 / R          # cell size
        self.hmax = max(self.hx, self.hy)
        self.hmin = min(self.hx, self.hy)
        self.hmean = np.sqrt(self.hx * self.hy)
        self.x = (np.arange(C) + 0.5) * self.hx - 1.0
        self.y = (np.arange(R) + 0.5) * self.hy - 1.0
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.r = np.hypot(self.X, self.Y)
        safe = np.maximum(self.r, 1e-9)
        self.ct = self.X / safe                      # cos(polar angle)
        self.st = self.Y / safe                      # sin(polar angle)
        # Extent of a cell in the radial direction.
        self.hr = np.abs(self.ct) * self.hx + np.abs(self.st) * self.hy
        self.disc = self.r <= 1.0


@lru_cache(maxsize=256)
def _grid(R, C):
    return _Grid(R, C)


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _noise(g, rng, freq, n=6):
    """Smooth random field, mean about 0 and std about 1 (sum of plane waves)."""
    a = rng.uniform(0.0, 2 * np.pi, n)
    k = freq * rng.uniform(0.4, 1.3, n)
    ph = rng.uniform(0.0, 2 * np.pi, n)
    left = np.exp(1j * (np.outer(g.y, k * np.sin(a)) + ph))
    right = np.exp(1j * np.outer(k * np.cos(a), g.x))
    return (left @ right).real * np.sqrt(2.0 / n)


def _strength(rng):
    """Peak failure probability: mostly clear cases, some faint ones."""
    if rng.random() < 0.25:
        return rng.uniform(0.38, 0.6)
    return rng.uniform(0.6, 1.0)


def _density(g, rng, freq, most=0.6):
    """Uneven density: smooth multiplicative field in [0.15, 1]."""
    a = rng.uniform(0.0, most)
    return np.clip(1.0 - a * (0.5 + 0.5 * _noise(g, rng, freq)), 0.15, 1.0)


def _angle_from(g, phi):
    """Absolute angular distance of every cell from direction phi."""
    c = g.ct * np.cos(phi) + g.st * np.sin(phi)
    return np.arccos(np.clip(c, -1.0, 1.0))


def _ellipse(g, cx, cy, a, b, phi):
    """Elliptic distance: 0 at the centre, 1 on the outline."""
    dx, dy = g.X - cx, g.Y - cy
    c, s = np.cos(phi), np.sin(phi)
    return np.hypot((dx * c + dy * s) / a, (dy * c - dx * s) / b)


def _blob(g, rng, cx, cy, a, b, phi):
    """Irregular soft-edged cluster, values in [0, 1]."""
    d = _ellipse(g, cx, cy, a, b, phi)
    if rng.random() < 0.4:                           # lobed, lopsided outline
        t = rng.uniform(0.0, 2 * np.pi)
        size = np.sqrt(a * b)
        off = rng.uniform(0.4, 0.8) * b
        q = rng.uniform(0.5, 0.75) * size
        d2 = _ellipse(g, cx + off * np.cos(t), cy + off * np.sin(t), q, q, 0.0)
        d = np.minimum(d, d2)
    size = np.sqrt(a * b)
    rough = rng.uniform(0.03, 0.25)
    outline = rough * _noise(g, rng, rng.uniform(1.5, 3.5) / size)
    soft = rng.uniform(0.07, 0.32)
    return _sig((1.0 - d + outline) / soft)


# --------------------------------------------------------------------------
# P1: thin long line or curve
# --------------------------------------------------------------------------
def _path(g, rng):
    """Points and headings of one smooth curve lying mostly inside the disc."""
    lmin = max(0.4, 5.0 * g.hmax)
    for attempt in range(12):
        length = max(lmin, rng.uniform(0.4, 1.7))
        n = int(length / (0.4 * g.hmin)) + 2
        ds = length / n
        t = (np.arange(n) + 0.5) / n
        turn = 0.0
        if rng.random() < 0.8:
            turn = rng.uniform(-1.0, 1.0) * rng.choice([0.6, 1.2, 2.2])
        wig = rng.uniform(0.0, 0.3) if rng.random() < 0.5 else 0.0
        head = (rng.uniform(0.0, 2 * np.pi) + turn * t
                + wig * np.sin(2 * np.pi * (rng.uniform(0.5, 1.5) * t
                                            + rng.random())))
        px = np.cumsum(np.cos(head)) * ds
        py = np.cumsum(np.sin(head)) * ds
        px -= px.mean()
        py -= py.mean()
        if attempt == 11:
            break                                    # centred: always fits
        rad = 0.8 * np.sqrt(rng.random())
        ang = rng.uniform(0.0, 2 * np.pi)
        qx, qy = px + rad * np.cos(ang), py + rad * np.sin(ang)
        rr = np.hypot(qx, qy)
        inside = rr < 1.0
        # Long enough inside the disc, and not merely following the rim.
        if inside.sum() * ds >= lmin and rr[inside].mean() < 0.8:
            px, py = qx, qy
            break
    return px, py, head, t


def _add_scratch(g, rng, p, strength):
    px, py, head, t = _path(g, rng)

    # Uneven intensity along the line, optionally fading towards one end.
    amp = rng.uniform(0.0, 0.35)
    val = 1.0 - amp * (0.5 + 0.5 * np.sin(
        2 * np.pi * (rng.uniform(0.7, 4.0) * t + rng.random())))
    if rng.random() < 0.3:
        fade = t if rng.random() < 0.5 else 1.0 - t
        val = val * (1.0 - rng.uniform(0.2, 0.6) * fade)
    if rng.random() < 0.55:                          # gaps
        for _ in range(rng.integers(1, 4)):
            pos = rng.uniform(0.1, 0.9)
            half = rng.uniform(0.02, 0.06)
            val = np.where(np.abs(t - pos) < half,
                           val * rng.uniform(0.0, 0.2), val)
    val = val * strength

    # Thickness: a single track of cells, or a few close parallel tracks.
    width = rng.uniform(0.0, 0.05) if rng.random() < 0.6 else 0.0
    k = int(width / (0.6 * g.hmin)) + 1
    offs = np.linspace(-0.5, 0.5, k) * width if k > 1 else np.zeros(1)
    side = rng.uniform(0.4, 1.0)
    taper = 1.0 - rng.uniform(0.0, 0.8) * np.abs(2 * t - 1)
    nx, ny = -np.sin(head), np.cos(head)
    for o in offs:
        x, y = px + o * taper * nx, py + o * taper * ny
        ok = x * x + y * y < 1.0
        col = np.clip(((x[ok] + 1.0) / g.hx).astype(int), 0, g.C - 1)
        row = np.clip(((y[ok] + 1.0) / g.hy).astype(int), 0, g.R - 1)
        w = 1.0 if width == 0.0 else 1.0 - (1.0 - side) * abs(2 * o / width)
        np.maximum.at(p, (row, col), val[ok] * w)


def _scratch(g, rng):
    p = np.zeros((g.R, g.C))
    strength = (rng.uniform(0.5, 0.7) if rng.random() < 0.25
                else rng.uniform(0.7, 1.0))
    _add_scratch(g, rng, p, strength)
    if rng.random() < 0.12:                          # occasional second mark
        _add_scratch(g, rng, p, strength * rng.uniform(0.7, 1.0))
    return p


# --------------------------------------------------------------------------
# P2: compact cluster away from both middle and rim
# --------------------------------------------------------------------------
def _local(g, rng):
    size = max(rng.uniform(0.09, 0.26), 1.3 * g.hmean)
    asp = 1.0 + 1.0 * rng.random() ** 1.5
    a, b = size * np.sqrt(asp), size / np.sqrt(asp)
    phi = rng.uniform(0.0, np.pi)
    ang = rng.uniform(0.0, 2 * np.pi)
    ext = np.hypot(a * np.cos(phi - ang), b * np.sin(phi - ang))
    lo, hi = max(0.32, 0.12 + ext), min(0.76, 0.92 - ext)
    rc = rng.uniform(lo, hi) if lo < hi else 0.5 * (lo + hi)
    m = _blob(g, rng, rc * np.cos(ang), rc * np.sin(ang), a, b, phi)
    return _strength(rng) * m * _density(g, rng, 2.5 / size)


# --------------------------------------------------------------------------
# P3: cluster on part of the rim
# --------------------------------------------------------------------------
def _edge_local(g, rng):
    half = 0.13 + 1.45 * rng.random() ** 1.4         # half span in radians
    half = max(half, 2.0 * g.hmax)
    deepest = 0.36 - 0.1 * min(half, 1.5)            # long ones are shallower
    depth = rng.uniform(0.06, deepest)
    da = _angle_from(g, rng.uniform(0.0, 2 * np.pi))
    u = np.minimum(da / half, 1.0)
    taper = rng.uniform(0.0, 0.9)                    # flat band ... rounded
    D = depth * (1.0 - taper * u * u)
    D = D * (1.0 + rng.uniform(0.0, 0.3)
             * _noise(g, rng, rng.uniform(3.0, 9.0)))
    D = np.maximum(D, 0.95 * g.hr)
    soft = rng.uniform(0.06, 0.25) * max(depth, g.hmean)
    m = _sig((g.r - (1.0 - D)) / soft)
    m = m * _sig((half - da) / (rng.uniform(0.04, 0.16) * half))
    return _strength(rng) * m * _density(g, rng, rng.uniform(4.0, 10.0))


# --------------------------------------------------------------------------
# P4: dense cluster at or near the middle
# --------------------------------------------------------------------------
def _centre(g, rng):
    size = max(0.13 + 0.4 * rng.random() ** 1.2, 1.4 * g.hmean)
    asp = 1.0 + 0.7 * rng.random() ** 1.5
    a, b = size * np.sqrt(asp), size / np.sqrt(asp)
    off = 0.17 * rng.random()
    ang = rng.uniform(0.0, 2 * np.pi)
    m = _blob(g, rng, off * np.cos(ang), off * np.sin(ang), a, b,
              rng.uniform(0.0, np.pi))
    strength = (rng.uniform(0.5, 0.7) if rng.random() < 0.25
                else rng.uniform(0.7, 1.0))
    return strength * m * _density(g, rng, 2.5 / size, 0.45)


# --------------------------------------------------------------------------
# P5: ring around the middle with a passing hole
# --------------------------------------------------------------------------
def _ring(g, rng):
    w = max(rng.uniform(0.07, 0.19), 0.65 * g.hmax)  # half width of the band
    hole = max(0.15, 1.3 * g.hmax)
    lo, hi = hole + w, 0.86 - w
    rm = rng.uniform(lo, hi) if lo < hi else 0.5 * (lo + hi)
    off = rng.uniform(0.0, 0.09)
    ang = rng.uniform(0.0, 2 * np.pi)
    e = np.sqrt(1.0 + rng.uniform(0.0, 0.25))
    rho = _ellipse(g, off * np.cos(ang), off * np.sin(ang), e, 1.0 / e,
                   rng.uniform(0.0, np.pi))
    rho = rho + (rng.uniform(0.0, 0.25) * w
                 * _noise(g, rng, rng.uniform(2.5, 7.0)))
    band = _sig((w - np.abs(rho - rm)) / (rng.uniform(0.08, 0.3) * w))

    # One side may be weaker, and a sector may be nearly missing.
    phi = rng.uniform(0.0, 2 * np.pi)
    lop = rng.uniform(0.0, 0.5)
    band = band * (1.0 - lop * (0.5 + 0.5 * (g.ct * np.cos(phi)
                                           + g.st * np.sin(phi))))
    if rng.random() < 0.25:
        da = _angle_from(g, rng.uniform(0.0, 2 * np.pi))
        cut = _sig((rng.uniform(0.2, 0.6) - da) / 0.1)
        band = band * (1.0 - rng.uniform(0.5, 0.95) * cut)
    p = _strength(rng) * band * _density(g, rng, rng.uniform(3.0, 9.0), 0.5)

    if rng.random() < 0.5:                           # stray fails in the hole
        p = np.maximum(p, rng.uniform(0.0, 0.12) * (rho < rm))
    if rng.random() < 0.4:                           # and just outside
        p = np.maximum(p, rng.uniform(0.0, 0.06) * (rho >= rm))
    return p


# --------------------------------------------------------------------------
# P6: all or most of the rim
# --------------------------------------------------------------------------
def _edge_ring(g, rng):
    depth = 0.04 + 0.2 * rng.random() ** 1.7
    phi = rng.uniform(0.0, 2 * np.pi)
    lop = rng.uniform(0.0, 0.6)                      # wider on one side
    D = depth * (1.0 + lop * (g.ct * np.cos(phi) + g.st * np.sin(phi)))
    D = D * (1.0 + rng.uniform(0.0, 0.25)
             * _noise(g, rng, rng.uniform(3.0, 10.0)))
    D = np.maximum(D, 0.95 * g.hr)
    soft = rng.uniform(0.06, 0.3) * max(depth, g.hmean)
    m = _sig((g.r - (1.0 - D)) / soft)
    if rng.random() < 0.4:                           # open part of the ring
        da = _angle_from(g, rng.uniform(0.0, 2 * np.pi))
        cut = _sig((rng.uniform(0.15, 0.8) - da) / rng.uniform(0.04, 0.12))
        m = m * (1.0 - rng.uniform(0.6, 1.0) * cut)
    return _strength(rng) * m * _density(g, rng, rng.uniform(2.0, 9.0), 0.5)


_PATTERNS = {1: _scratch, 2: _local, 3: _edge_local,
             4: _centre, 5: _ring, 6: _edge_ring}


def draw(kind, R, C, rng):
    """Return an (R, C) float array of failure probabilities in [0, 1].

    kind : 1 line, 2 local cluster, 3 partial rim, 4 middle, 5 ring, 6 full rim
    rng  : numpy.random.Generator; every call gives a new variation
    """
    kind = int(kind)
    if kind not in _PATTERNS:
        raise ValueError("kind must be an integer from 1 to 6")
    g = _grid(int(R), int(C))
    p = np.clip(_PATTERNS[kind](g, rng), 0.0, 1.0)

    # Lift patterns that would be too faint to see at all.
    expected = p[g.disc].sum()
    need = _MIN_FAILS[kind]
    if 0.0 < expected < need:
        p = np.minimum(p * (need / expected), 1.0)
    return p
