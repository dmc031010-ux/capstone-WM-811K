"""Random failure-pattern simulator for disc-shaped objects on an R x C grid.

draw(kind, R, C, rng) returns an (R, C) array of failure probabilities.
Coordinates are normalised so that the disc is the unit circle.
"""

from functools import lru_cache

import numpy as np

_N_ANGLE = 360
_ANGLES = (np.arange(_N_ANGLE) + 0.5) * (2 * np.pi / _N_ANGLE) - np.pi
_HARM = np.arange(1, 8)
_COS = np.cos(_HARM[:, None] * _ANGLES)
_SIN = np.sin(_HARM[:, None] * _ANGLES)


class _Grid:
    """Geometry of one grid size; treated as read-only after creation."""

    def __init__(self, R, C):
        self.R, self.C = R, C
        self.hx, self.hy = 2.0 / C, 2.0 / R
        self.h = max(self.hx, self.hy)
        self.cell_area = self.hx * self.hy
        x = (np.arange(C) + 0.5) * self.hx - 1.0
        y = (np.arange(R) + 0.5) * self.hy - 1.0
        self.x = x[None, :]
        self.y = y[:, None]
        self.r = np.sqrt(self.x ** 2 + self.y ** 2)
        theta = np.arctan2(self.y, self.x)
        k = np.floor((theta + np.pi) * _N_ANGLE / (2 * np.pi)).astype(np.intp)
        self.k = np.clip(k, 0, _N_ANGLE - 1)
        self.basis = {n: (self._rbf(y, n), self._rbf(x, n).T)
                      for n in (5, 9, 16)}

    @staticmethod
    def _rbf(t, n):
        knots = np.linspace(-1.2, 1.2, n)
        sigma = 0.7 * (knots[1] - knots[0])
        b = np.exp(-0.5 * ((t[:, None] - knots) / sigma) ** 2)
        return b / np.sqrt((b ** 2).sum(axis=1, keepdims=True))


@lru_cache(maxsize=256)
def _grid(R, C):
    return _Grid(R, C)


# ---------------------------------------------------------------- helpers

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _field(g, rng, n):
    """Smooth random field, zero mean and unit variance at every cell."""
    by, bx = g.basis[n]
    return by @ rng.standard_normal((n, n)) @ bx


def _angular_noise(rng, power=1.0):
    """Smooth periodic noise over the angle table, about unit variance."""
    amp = 1.0 / _HARM ** power
    amp = amp / np.sqrt((amp ** 2).sum())
    a = rng.standard_normal(_HARM.size) * amp
    b = rng.standard_normal(_HARM.size) * amp
    return a @ _COS + b @ _SIN


def _strength(rng, n_cells, low=0.42):
    """Peak density; tiny patterns are kept dense enough to be visible."""
    s = low + (1.0 - low) * rng.random() ** 0.7
    return max(s, min(0.95, 8.0 / max(n_cells, 1.0)))


def _texture(g, rng, p, max_amp=0.35):
    """Uneven density inside a pattern."""
    amp = rng.uniform(0.0, max_amp)
    n = (5, 9, 16)[rng.integers(3)]
    return p * np.clip(1.0 + amp * _field(g, rng, n), 0.35, 1.4)


def _ellipse(g, cx, cy, a, b, phi):
    """Normalised elliptical distance: 1 on the outline."""
    c, s = np.cos(phi), np.sin(phi)
    dx, dy = g.x - cx, g.y - cy
    u = (dx * c + dy * s) / a
    v = (dy * c - dx * s) / b
    return np.sqrt(u * u + v * v)


def _blob(g, rng, cx, cy, size, aspect, phi):
    """Irregular soft-edged cluster, values in 0..1."""
    a, b = size * np.sqrt(aspect), size / np.sqrt(aspect)
    level = 1.0 - _ellipse(g, cx, cy, a, b, phi)
    if rng.random() < 0.5:
        for _ in range(rng.integers(1, 3)):
            t = rng.uniform(0, 2 * np.pi)
            u = rng.uniform(0.4, 0.75) * a * np.cos(t)
            v = rng.uniform(0.4, 0.75) * b * np.sin(t)
            lx = cx + u * np.cos(phi) - v * np.sin(phi)
            ly = cy + u * np.sin(phi) + v * np.cos(phi)
            ls = size * rng.uniform(0.4, 0.65)
            lq = np.sqrt(rng.uniform(1.0, 1.6))
            lobe = _ellipse(g, lx, ly, ls * lq, ls / lq,
                            rng.uniform(0, np.pi))
            level = np.maximum(level, (1.0 - lobe) * (ls / size))
    n = 9 if size > 0.3 else 16
    level = level + rng.uniform(0.03, 0.22) * _field(g, rng, n)
    return _sigmoid(level / rng.uniform(0.04, 0.25))


# --------------------------------------------------------------- patterns

def _curve(g, rng, phi0=None):
    """Random long curve: points, normals, step, length and turn-on mask."""
    step = rng.uniform(0.35, 0.8) * min(g.hx, g.hy)
    need = max(0.45, 5.5 * g.h)
    best, best_score = None, -np.inf
    for _ in range(8):
        length = rng.uniform(need * 1.1, max(1.8, need * 1.5))
        n = max(int(length / step), 8)
        s = np.linspace(0.0, 1.0, n)
        # total turning angle: mostly nearly straight, sometimes an arc
        if rng.random() < 0.65:
            turn = rng.normal(0.0, 0.35)
        else:
            turn = rng.uniform(0.6, 2.3) * rng.choice((-1.0, 1.0))
        phi = rng.uniform(0, 2 * np.pi) if phi0 is None else phi0
        wiggle = rng.uniform(0.0, 0.25) * np.sin(
            2 * np.pi * (rng.uniform(0.5, 2.0) * s + rng.random()))
        head = phi + turn * (s - 0.5) + wiggle
        ds = length / n
        px = np.cumsum(np.cos(head)) * ds
        py = np.cumsum(np.sin(head)) * ds
        m = int(rng.uniform(0.25, 0.75) * n)
        rad = 0.75 * np.sqrt(rng.random())
        ang = rng.uniform(0, 2 * np.pi)
        px += rad * np.cos(ang) - px[m]
        py += rad * np.sin(ang) - py[m]
        rr = np.hypot(px, py)
        inside = rr < 0.98
        visible = inside.sum() * ds
        # a line hugging the rim would look like a rim pattern
        clear = (rr < 0.85).sum() * ds
        score = min(visible - need, clear - 0.6 * need)
        if score > best_score:
            best_score = score
            best = (px, py, head, s, inside, visible, step)
        if score >= 0:
            break
    return best


def _stamp_scratch(g, rng, out, phi0=None, scale=1.0):
    px, py, head, s, inside, visible, step = _curve(g, rng, phi0)

    # density along the line, with slow variation, gaps and fading ends
    base = rng.uniform(0.6, 1.0) * scale
    dens = base * (1.0 + rng.uniform(0.0, 0.2) * np.sin(
        2 * np.pi * (rng.uniform(0.5, 3.0) * s + rng.random())))
    if rng.random() < 0.55:
        for _ in range(rng.integers(1, 4)):
            c, w = rng.uniform(0.1, 0.9), rng.uniform(0.01, 0.055)
            dens[np.abs(s - c) < w] *= rng.uniform(0.0, 0.25)
    if rng.random() < 0.4:
        fade = rng.uniform(0.05, 0.3)
        t = s if rng.random() < 0.5 else 1.0 - s
        dens = dens * np.clip(0.3 + 0.7 * t / fade, 0.0, 1.0)

    # width is about one cell, sometimes two or three on fine grids
    cell = np.sqrt(g.cell_area)
    width = cell * 2.0 * rng.random() ** 2
    width = min(width, max(visible / 8.0 - cell, 0.0))
    m = int(width / (0.7 * min(g.hx, g.hy))) + 1
    offs = np.linspace(-0.5, 0.5, m) * width if m > 1 else np.zeros(1)
    qx = px[None, :] - offs[:, None] * np.sin(head)
    qy = py[None, :] + offs[:, None] * np.cos(head)
    edge = 1.0 - rng.uniform(0.0, 0.5) * np.abs(offs) / (0.5 * width + 1e-9)
    val = dens[None, :] * edge[:, None]

    ix = np.floor((qx + 1.0) / g.hx).astype(np.intp)
    iy = np.floor((qy + 1.0) / g.hy).astype(np.intp)
    ok = (ix >= 0) & (ix < g.C) & (iy >= 0) & (iy < g.R)
    np.maximum.at(out, (iy[ok], ix[ok]), val[ok])
    return head[head.size // 2]


def _scratch(g, rng):
    p = np.zeros((g.R, g.C))
    phi = _stamp_scratch(g, rng, p)
    if rng.random() < 0.12:  # occasional second, roughly parallel mark
        _stamp_scratch(g, rng, p, phi + rng.normal(0.0, 0.2),
                       rng.uniform(0.75, 1.0))
    return p


def _local(g, rng):
    lo = max(0.09, 1.3 * g.h)
    size = lo + (max(0.26, lo) - lo) * rng.random()
    aspect = rng.uniform(1.0, 2.2)
    a = size * np.sqrt(aspect)
    d_lo = max(0.3, 0.9 * a + 0.08)
    d_hi = max(min(0.72, 0.93 - 1.15 * a), d_lo)
    dist = rng.uniform(d_lo, d_hi)
    t = rng.uniform(0, 2 * np.pi)
    p = _blob(g, rng, dist * np.cos(t), dist * np.sin(t), size, aspect,
              rng.uniform(0, np.pi))
    p = p * _strength(rng, np.pi * size ** 2 / g.cell_area, 0.45)
    return _texture(g, rng, p)


def _rim_mask(g, rng, depth, dens):
    """Rim band with angle-dependent depth and density."""
    soft = rng.uniform(0.12, 0.33) * max(depth.max(), 1e-3)
    return dens[g.k] * _sigmoid((g.r - 1.0 + depth[g.k]) / soft)


def _rim_part(g, rng):
    lo = max(0.15, 1.8 * g.h)
    half = lo + (1.4 - lo) * rng.random() ** 1.4
    d_lo = max(0.05, 1.3 * g.h)
    depth0 = d_lo + (max(0.38, 1.5 * d_lo) - d_lo) * rng.random() ** 1.4
    t0 = rng.uniform(-np.pi, np.pi)
    delta = (_ANGLES - t0 + np.pi) % (2 * np.pi) - np.pi
    # skew: one flank may be longer than the other
    skew = rng.uniform(-0.3, 0.3)
    delta = np.abs(delta) / (half * np.where(delta > 0, 1 + skew, 1 - skew))
    shape = 1.0 - np.minimum(delta, 1.0) ** rng.uniform(1.5, 8.0)
    wob = 1.0 + rng.uniform(0.0, 0.3) * _angular_noise(rng, 0.3)
    depth = depth0 * shape * np.clip(wob, 0.5, 1.5)
    dens = _sigmoid((1.0 - delta) / rng.uniform(0.03, 0.15))
    dens = dens * _strength(rng, 1.5 * half * depth0 / g.cell_area, 0.45)
    return _texture(g, rng, _rim_mask(g, rng, depth, dens))


def _centre(g, rng):
    lo = max(0.15, 1.6 * g.h)
    size = lo + (0.5 - lo) * rng.random() ** 1.2
    dist = 0.16 * np.sqrt(rng.random())
    t = rng.uniform(0, 2 * np.pi)
    p = _blob(g, rng, dist * np.cos(t), dist * np.sin(t), size,
              rng.uniform(1.0, 1.6), rng.uniform(0, np.pi))
    p = p * _strength(rng, np.pi * size ** 2 / g.cell_area, 0.5)
    return _texture(g, rng, p, 0.3)


def _donut(g, rng):
    in_lo = max(0.13, 1.5 * g.h)
    inner = rng.uniform(in_lo, 0.42)
    w_lo = max(0.13, 1.5 * g.h)
    w_hi = max(min(0.42, 0.88 - inner), w_lo)
    band = rng.uniform(w_lo, w_hi)
    outer = inner + band
    dist = min(0.2, max(0.92 - outer, 0.0)) * np.sqrt(rng.random())
    t = rng.uniform(0, 2 * np.pi)
    cx, cy = dist * np.cos(t), dist * np.sin(t)
    q = np.sqrt(rng.uniform(1.0, 1.25))
    rr = _ellipse(g, cx, cy, q, 1.0 / q, rng.uniform(0, np.pi))

    small = min(inner, band)
    wavy = rr + rng.uniform(0.03, 0.2) * small * _field(g, rng, 9)
    s_in = rng.uniform(0.06, 0.22) * small
    s_out = rng.uniform(0.06, 0.28) * small
    p = _sigmoid((wavy - inner) / s_in) * _sigmoid((outer - wavy) / s_out)

    # one side of the ring may be weaker than the other
    t = rng.uniform(0, 2 * np.pi)
    side = ((g.x - cx) * np.cos(t) + (g.y - cy) * np.sin(t)) / (rr + 0.05)
    weak = rng.uniform(0.0, 0.6) if rng.random() < 0.6 else 0.0
    p = p * (1.0 - weak * np.clip(0.5 + 0.5 * side, 0.0, 1.0))

    area = np.pi * (outer ** 2 - inner ** 2) / g.cell_area
    p = _texture(g, rng, p * _strength(rng, area, 0.5), 0.3)
    if rng.random() < 0.4:  # a few stray failures in the hole
        p = np.maximum(p, rng.uniform(0.0, 0.12) * (rr < inner))
    return p


def _rim_ring(g, rng):
    d_lo = max(0.04, 1.2 * g.h)
    depth0 = d_lo + (max(0.25, 1.5 * d_lo) - d_lo) * rng.random() ** 1.6
    wob = 1.0 + rng.uniform(0.0, 0.35) * _angular_noise(rng)
    depth = np.maximum(depth0 * np.clip(wob, 0.5, 1.7), 0.8 * d_lo)
    dens = np.clip(1.0 + rng.uniform(0.0, 0.3) * _angular_noise(rng, 0.5),
                   0.5, 1.15)
    if rng.random() < 0.45:  # open part of the ring
        half = rng.uniform(0.15, 0.85)
        t0 = rng.uniform(-np.pi, np.pi)
        delta = np.abs((_ANGLES - t0 + np.pi) % (2 * np.pi) - np.pi)
        gap = _sigmoid((half - delta) / rng.uniform(0.03, 0.15))
        dens = dens * (1.0 - rng.uniform(0.7, 1.0) * gap)
    dens = dens * rng.uniform(0.5, 1.0) ** 0.8
    return _texture(g, rng, _rim_mask(g, rng, depth, dens), 0.25)


def _scattered(g, rng):
    base = 0.2 + 0.45 * rng.random() ** 1.2
    z = rng.uniform(0.0, 0.3) * _field(g, rng, (5, 9)[rng.integers(2)])
    z = z + rng.uniform(-0.25, 0.25) * (2.0 * g.r ** 2 - 1.0)
    return np.clip(base * np.exp(z), 0.55 * base, min(0.85, 1.7 * base))


def _near_full(g, rng):
    passing = 0.1 * rng.random() ** 1.3
    q = passing * np.exp(rng.uniform(0.0, 0.6) * _field(g, rng, 5))
    q = np.minimum(q, 0.3)
    if rng.random() < 0.4:  # small surviving patch
        size = rng.uniform(0.08, 0.2)
        dist = np.sqrt(rng.random())
        t = rng.uniform(0, 2 * np.pi)
        patch = _blob(g, rng, dist * np.cos(t), dist * np.sin(t), size,
                      rng.uniform(1.0, 2.0), rng.uniform(0, np.pi))
        q = np.maximum(q, rng.uniform(0.3, 0.9) * patch)
    return 1.0 - q


_PATTERNS = {
    1: _scratch,
    2: _local,
    3: _rim_part,
    4: _centre,
    5: _donut,
    6: _rim_ring,
    7: _scattered,
    8: _near_full,
}


def draw(kind, R, C, rng):
    """Return an (R, C) array of failure probabilities for pattern `kind`."""
    try:
        pattern = _PATTERNS[int(kind)]
    except KeyError:
        raise ValueError("kind must be an integer from 1 to 8") from None
    return np.clip(pattern(_grid(int(R), int(C)), rng), 0.0, 1.0)
