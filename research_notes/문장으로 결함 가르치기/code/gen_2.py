"""Random failure-pattern simulator for disc-shaped grids (numpy only).

Coordinates are normalised so that the disc is the unit circle, whatever the
grid shape: x and y run from -1 to 1 across the columns and rows.
"""
from functools import lru_cache

import numpy as np

_TAU = 2.0 * np.pi


class _Grid:
    """Cell-centre geometry for one grid shape (treated as read-only)."""

    def __init__(self, R, C):
        self.R, self.C = R, C
        self.x = (np.arange(C) + 0.5) * 2.0 / C - 1.0
        self.y = (np.arange(R) + 0.5) * 2.0 / R - 1.0
        self.X = self.x[None, :]
        self.Y = self.y[:, None]
        self.r = np.sqrt(self.X ** 2 + self.Y ** 2)
        self.theta = np.arctan2(self.Y, self.X)
        self.hx, self.hy = 2.0 / C, 2.0 / R
        self.h = max(self.hx, self.hy)       # coarse cell side
        self.hmin = min(self.hx, self.hy)    # fine cell side


@lru_cache(maxsize=64)
def _grid(R, C):
    return _Grid(R, C)


def _step(t):
    """Smoothstep: 0 for t <= 0, 1 for t >= 1."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _noise(g, rng, freq, waves=8):
    """Smooth random field, about unit variance, clipped to [-2, 2].

    A sum of random plane waves, evaluated as a cheap matrix product.
    """
    k = freq * rng.uniform(0.4, 1.0, waves)
    a = rng.uniform(0.0, _TAU, waves)
    ph = rng.uniform(0.0, _TAU, waves)
    ax = np.outer(g.x, k * np.cos(a)) + ph
    ay = np.outer(g.y, k * np.sin(a))
    f = np.cos(ay) @ np.cos(ax).T - np.sin(ay) @ np.sin(ax).T
    return np.clip(f * np.sqrt(2.0 / waves), -2.0, 2.0)


def _finish(g, rng, shape, lo, hi=1.0, uneven=0.35):
    """Apply overall strength and uneven density to a 0..1 shape."""
    peak = rng.uniform(lo, hi)
    amp = rng.uniform(0.0, uneven)
    texture = np.clip(1.0 + amp * _noise(g, rng, rng.uniform(4.0, 20.0)),
                      0.3, 1.4)
    return np.clip(shape * peak * texture, 0.0, 1.0)


def _blob(g, rng, cx, cy, a, b, phi, bend=0.0):
    """Filled irregular ellipse with semi-axes a, b and a random soft edge."""
    dx, dy = g.X - cx, g.Y - cy
    c, s = np.cos(phi), np.sin(phi)
    u = (c * dx + s * dy) / a
    v = (c * dy - s * dx) / b
    if bend:
        v = v + bend * (u * u - 0.3)
    d = np.sqrt(u * u + v * v)
    rough = rng.uniform(0.03, 0.24)
    d = d + rough * _noise(g, rng, rng.uniform(1.5, 5.0) / a)
    soft = rng.uniform(0.1, 0.9)
    return _step((1.0 - d) / soft + 0.5)


def _scratch(g, rng):
    lo = max(0.45, 5.0 * g.h)
    for _ in range(12):
        L = rng.uniform(lo, 1.75)
        n = int(L / (0.2 * g.hmin)) + 2
        s = np.linspace(-0.5, 0.5, n)
        max_turn = min(2.2, 1.8 * L)
        turn = np.clip(rng.normal(0.0, 0.9), -max_turn, max_turn)
        head = (rng.uniform(0.0, _TAU) + turn * s
                + rng.normal(0.0, 0.8) * s * s
                + rng.uniform(0.0, 0.2)
                * np.sin(_TAU * rng.uniform(0.5, 2.5) * s
                         + rng.uniform(0.0, _TAU)))
        ch, sh = np.cos(head), np.sin(head)
        x = np.cumsum(ch) * (L / n)
        y = np.cumsum(sh) * (L / n)
        x -= x.mean()
        y -= y.mean()
        rho = 0.85 * np.sqrt(rng.random())
        ang = rng.uniform(0.0, _TAU)
        px, py = x + rho * np.cos(ang), y + rho * np.sin(ang)
        r = np.hypot(px, py)
        inside = r < 0.98
        # Long enough inside the disc, and not simply following the rim.
        if (inside.mean() * L >= 0.95 * lo
                and np.mean(r[inside] > 0.83) < 0.5):
            break
    else:
        px, py = x, y

    # Strength along the line: slow variation, optional fading end, gaps.
    v = 1.0 + rng.uniform(0.0, 0.3) * np.sin(
        _TAU * rng.uniform(0.5, 4.0) * s + rng.uniform(0.0, _TAU))
    if rng.random() < 0.35:
        t = s + 0.5 if rng.random() < 0.5 else 0.5 - s
        v = v * (1.0 - rng.uniform(0.2, 0.7) * t)
    v = v * rng.uniform(0.55, 1.0)
    if rng.random() < 0.55:
        for _ in range(int(rng.integers(1, 4))):
            mid = rng.uniform(-0.4, 0.4)
            half = 0.5 * rng.uniform(0.03, 0.13)
            v[np.abs(s - mid) < half] *= rng.uniform(0.0, 0.15)
    v = np.clip(v, 0.0, 1.0)

    # Usually one cell wide, sometimes slightly wider on fine grids.
    width = rng.uniform(0.0, 0.045) if rng.random() < 0.5 else 0.0
    if width > g.hmin:
        m = int(np.ceil(width / (0.6 * g.hmin))) + 1
        off = np.linspace(-0.5 * width, 0.5 * width, m)[:, None]
        px = (px - off * sh).ravel()
        py = (py + off * ch).ravel()
        v = np.tile(v, m)

    keep = px * px + py * py < 1.0
    px, py, v = px[keep], py[keep], v[keep]
    col = np.clip(((px + 1.0) * 0.5 * g.C).astype(int), 0, g.C - 1)
    row = np.clip(((py + 1.0) * 0.5 * g.R).astype(int), 0, g.R - 1)
    idx = row * g.C + col
    size = g.R * g.C
    count = np.bincount(idx, minlength=size)
    total = np.bincount(idx, weights=v, minlength=size)
    # Mean strength per cell; cells that are barely grazed get less.
    p = total / np.maximum(count, 1) * np.minimum(count / 3.0, 1.0)
    return np.clip(p.reshape(g.R, g.C), 0.0, 1.0)


def _local(g, rng):
    a_min = max(0.10, 1.6 * g.h)
    a = a_min + (0.34 - a_min) * rng.random() ** 1.3
    b = max(a / rng.uniform(1.0, 2.2), min(a, max(0.07, 1.3 * g.h)))
    # Keep clear of both the middle and the rim.
    rho_lo, rho_hi = 0.28 + 0.5 * a, 0.95 - 1.25 * a
    rho = rng.uniform(rho_lo, rho_hi)
    ang = rng.uniform(0.0, _TAU)
    bend = rng.uniform(-0.5, 0.5) if rng.random() < 0.5 else 0.0
    shape = _blob(g, rng, rho * np.cos(ang), rho * np.sin(ang), a, b,
                  rng.uniform(0.0, np.pi), bend)
    return _finish(g, rng, shape, 0.45)


def _edge_local(g, rng):
    w_min = max(0.13, 1.6 * g.h)
    w = w_min + (1.25 - w_min) * rng.random() ** 1.4   # half-width, radians
    d_min = max(0.06, 1.3 * g.h)
    d_max = max(min(0.38, 1.5 * w), 1.2 * d_min)
    depth = d_min + (d_max - d_min) * rng.random() ** 1.2
    th0 = rng.uniform(0.0, _TAU)
    da = np.mod(g.theta - th0 + np.pi, _TAU) - np.pi

    wobble = _noise(g, rng, rng.uniform(3.0, 12.0))
    rough = rng.uniform(0.02, 0.15)
    # Skewed so that one flank can be longer than the other.
    u = np.abs(da) / w * (1.0 + rng.uniform(-0.25, 0.25) * np.sign(da))
    u = u + rough * wobble
    # Low power: rounded mound; high power: flat band with blunt ends.
    q = np.clip(u, 0.0, 1.0) ** rng.uniform(1.5, 6.0)
    local_depth = depth * np.sqrt(1.0 - q) * (1.0 - rough * wobble)
    local_depth = np.maximum(local_depth, min(depth, 0.9 * g.h))
    soft = depth * rng.uniform(0.15, 1.0)
    radial = _step((g.r - 1.0 + local_depth) / soft + 0.5)
    angular = _step((1.0 - u) / rng.uniform(0.1, 0.6) + 0.5)
    return _finish(g, rng, radial * angular, 0.45)


def _center(g, rng):
    a_min = max(0.14, 1.6 * g.h)
    a = rng.uniform(a_min, 0.55)
    b = max(a / rng.uniform(1.0, 1.7), min(a, 1.4 * g.h))
    rho = min(0.16, 0.5 * a) * np.sqrt(rng.random())
    ang = rng.uniform(0.0, _TAU)
    shape = _blob(g, rng, rho * np.cos(ang), rho * np.sin(ang), a, b,
                  rng.uniform(0.0, np.pi))
    return _finish(g, rng, shape, 0.55, uneven=0.3)


def _donut(g, rng):
    inner = rng.uniform(max(0.15, 1.6 * g.h), 0.45)
    width = rng.uniform(max(0.11, 1.4 * g.h), 0.35)
    outer = inner + width
    rho = min(0.15, 0.88 - outer) * np.sqrt(rng.random())
    ang = rng.uniform(0.0, _TAU)
    dx = g.X - rho * np.cos(ang)
    dy = g.Y - rho * np.sin(ang)

    # Slightly elliptical ring with a wavy outline.
    phi = rng.uniform(0.0, np.pi)
    e = rng.uniform(1.0, 1.15)
    c, s = np.cos(phi), np.sin(phi)
    u = (c * dx + s * dy) * e
    v = (c * dy - s * dx) / e
    d = np.sqrt(u * u + v * v)
    scale = min(width, inner)
    dn = d + rng.uniform(0.02, 0.16) * scale * _noise(
        g, rng, rng.uniform(3.0, 10.0))
    soft = scale * rng.uniform(0.15, 0.8)
    band = (_step((dn - inner) / soft + 0.5)
            * _step((outer - dn) / soft + 0.5))

    # One side may be weaker, occasionally almost open.
    gap = rng.uniform(0.6, 0.95) if rng.random() < 0.2 \
        else rng.uniform(0.0, 0.5)
    phi = rng.uniform(0.0, _TAU)
    cosang = (u * np.cos(phi) + v * np.sin(phi)) / np.maximum(d, 1e-9)
    side = np.clip(0.5 + 0.5 * cosang, 0.0, 1.0)
    band = band * (1.0 - gap * side ** rng.uniform(2.0, 8.0))

    # A few stray failures in the hole and a faint halo just outside.
    hole = rng.uniform(0.0, 0.12) * (d < inner)
    halo = rng.uniform(0.0, 0.08) * _step((outer + 0.2 - d) / 0.2)
    shape = np.maximum(band, np.maximum(hole, halo))
    return _finish(g, rng, shape, 0.5)


def _edge_ring(g, rng):
    d_min = max(0.045, 1.25 * g.h)
    d_max = max(0.24, 1.5 * d_min)
    depth = d_min + (d_max - d_min) * rng.random() ** 1.5

    # Depth varies around the rim, both lopsidedly and irregularly.
    lop = rng.uniform(0.0, 0.4) * np.cos(g.theta - rng.uniform(0.0, _TAU))
    wavy = rng.uniform(0.0, 0.2) * _noise(g, rng, rng.uniform(2.0, 10.0))
    local_depth = np.maximum(depth * (1.0 + lop + wavy),
                             min(depth, 1.1 * g.h))
    soft = depth * rng.uniform(0.15, 1.0)
    shape = _step((g.r - 1.0 + local_depth) / soft + 0.5)

    # Density may also differ from one side to the other.
    side = 0.5 + 0.5 * np.cos(g.theta - rng.uniform(0.0, _TAU))
    shape = shape * (1.0 - rng.uniform(0.0, 0.45) * side)

    # Sometimes part of the rim is spared (at most about a quarter).
    if rng.random() < 0.45:
        half = rng.uniform(0.12, 0.75)
        da = np.abs(np.mod(g.theta - rng.uniform(0.0, _TAU) + np.pi, _TAU)
                    - np.pi)
        spared = _step((half - da) / rng.uniform(0.1, 0.3) + 0.5)
        shape = shape * (1.0 - rng.uniform(0.7, 1.0) * spared)
    return _finish(g, rng, shape, 0.45)


_PATTERNS = {
    1: _scratch,
    2: _local,
    3: _edge_local,
    4: _center,
    5: _donut,
    6: _edge_ring,
}


def draw(kind, R, C, rng):
    """Return an (R, C) array of failure probabilities for one random pattern.

    kind: 1 scratch, 2 local cluster, 3 partial rim cluster,
          4 central cluster, 5 ring around the middle, 6 full rim ring.
    """
    try:
        pattern = _PATTERNS[int(kind)]
    except KeyError:
        raise ValueError("kind must be an integer from 1 to 6") from None
    return pattern(_grid(int(R), int(C)), rng)
