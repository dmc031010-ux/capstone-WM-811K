"""Random generator of failure-probability maps for eight disc failure patterns.

Coordinates: the disc is the unit circle, x runs along columns, y along rows,
so non-square cells are handled correctly. Lengths are in disc radii.
"""
from functools import lru_cache

import numpy as np

_TWO_PI = 2.0 * np.pi
_N_HARMONICS = 5


class _Grid:
    """Geometry of an R x C grid. Cached and shared, so never modify it."""

    def __init__(self, R, C):
        self.shape = (R, C)
        self.hx = 2.0 / C
        self.hy = 2.0 / R
        self.h = max(self.hx, self.hy)       # coarsest cell side
        self.hmin = min(self.hx, self.hy)    # finest cell side
        self.xs = (np.arange(C) + 0.5) * self.hx - 1.0
        self.ys = (np.arange(R) + 0.5) * self.hy - 1.0
        self.x = np.tile(self.xs, (R, 1))
        self.y = np.tile(self.ys[:, None], (1, C))
        self.r = np.hypot(self.x, self.y)
        self.theta = np.arctan2(self.y, self.x)
        unit = ((self.x + 1j * self.y) / np.maximum(self.r, 1e-9)).ravel()
        rows = []
        power = unit
        for _ in range(_N_HARMONICS):
            rows.append(power.real)
            rows.append(power.imag)
            power = power * unit
        self.harmonics = np.array(rows)


@lru_cache(maxsize=64)
def _grid(R, C):
    return _Grid(R, C)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _smooth(g, rng, fmin, fmax, n=6):
    """Smooth random field, mean about 0 and std about 1.

    A sum of n plane waves with angular frequencies in [fmin, fmax],
    evaluated as a low-rank matrix product for speed.
    """
    f = rng.uniform(fmin, fmax, n)
    a = rng.uniform(0.0, _TWO_PI, n)
    phase = rng.uniform(0.0, _TWO_PI, n)
    ax = np.outer(f * np.cos(a), g.xs) + phase[:, None]
    ay = np.outer(g.ys, f * np.sin(a))
    field = np.cos(ay) @ np.cos(ax) - np.sin(ay) @ np.sin(ax)
    return field * np.sqrt(2.0 / n)


def _angular(g, rng):
    """Smooth random function of the angle only, std about 1."""
    k = np.repeat(np.arange(1, _N_HARMONICS + 1), 2)
    scale = 1.0 / np.sqrt(k)
    coef = rng.normal(size=k.size) * scale
    coef /= np.sqrt(0.5 * np.sum(scale ** 2))
    return (coef @ g.harmonics).reshape(g.shape)


def _strength(g, rng, lo, hi=1.0):
    """Peak failure probability; small grids need a higher minimum."""
    if min(g.shape) < 30:
        lo = min(lo + 0.12, hi)
    return rng.uniform(lo, hi)


def _density(g, rng, fmin, fmax, max_amp=0.3):
    """Multiplicative unevenness of the density inside a pattern."""
    amp = rng.uniform(0.0, max_amp)
    return np.clip(1.0 + amp * _smooth(g, rng, fmin, fmax), 0.3, 1.3)


def _blob(g, rng, cx, cy, a, b):
    """Irregular elliptical cluster with semi-axes a and b, values in 0..1."""
    t = rng.uniform(0.0, np.pi)
    ct, st = np.cos(t), np.sin(t)
    dx, dy = g.x - cx, g.y - cy
    d = np.hypot((ct * dx + st * dy) / a, (ct * dy - st * dx) / b)
    size = np.sqrt(a * b)
    d = d + rng.uniform(0.03, 0.24) * _smooth(g, rng, 1.2 / size, 3.5 / size)
    return _sigmoid((1.0 - d) / rng.uniform(0.04, 0.24))


# ---------------------------------------------------------------- patterns

def _add_scratch(g, rng, p):
    min_len = max(0.5, 6.0 * g.h)
    length = float(np.clip(rng.lognormal(np.log(0.95), 0.4),
                           1.1 * min_len, 2.0))
    n = int(length / (0.4 * g.hmin)) + 2
    s = np.linspace(-0.5, 0.5, n)

    # The heading changes along the curve: straight, arc or slight S-shape.
    turn = np.clip(rng.normal(0.0, 0.8), -2.5, 2.5)
    wiggle = rng.normal(0.0, 0.2) * np.sin(
        _TWO_PI * rng.uniform(0.5, 1.5) * s + rng.uniform(0.0, _TWO_PI))
    heading = rng.uniform(0.0, _TWO_PI) + turn * s + wiggle
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    x = np.cumsum(cos_h) * (length / n)
    y = np.cumsum(sin_h) * (length / n)
    x -= x.mean()
    y -= y.mean()

    # Random position, pulled inwards until enough of the line is on the disc.
    rm = 0.8 * np.sqrt(rng.random())
    phi = rng.uniform(0.0, _TWO_PI)
    mx, my = rm * np.cos(phi), rm * np.sin(phi)
    for _ in range(12):
        inside = (x + mx) ** 2 + (y + my) ** 2 < 1.0
        if inside.mean() * length >= min_len:
            break
        mx *= 0.7
        my *= 0.7
    x = x + mx
    y = y + my

    # Failure probability along the line: uneven, fading, with gaps.
    q = 1.0 + rng.uniform(0.0, 0.25) * np.sin(
        _TWO_PI * rng.uniform(0.7, 3.0) * s + rng.uniform(0.0, _TWO_PI))
    if rng.random() < 0.35:
        ramp = s + 0.5 if rng.random() < 0.5 else 0.5 - s
        q *= 1.0 - rng.uniform(0.2, 0.6) * ramp
    for _ in range(rng.integers(0, 4)):
        centre = rng.uniform(-0.4, 0.4)
        half = rng.uniform(0.015, 0.06)
        q[np.abs(s - centre) < half] *= rng.uniform(0.0, 0.3)
    q *= _strength(g, rng, 0.6, 1.05)

    # Thickness: from about one cell to a few cells on fine grids.
    max_width = max(1.0 * g.h, min(2.5 * g.h, 0.07))
    width = rng.uniform(0.1 * g.hmin, max_width)
    m = int(np.ceil(1.5 * width / g.hmin)) + 1
    offsets = np.linspace(-0.5, 0.5, m) if m > 1 else np.zeros(1)
    px = x[:, None] - sin_h[:, None] * offsets * width
    py = y[:, None] + cos_h[:, None] * offsets * width
    values = q[:, None] * (1.0 - 0.6 * np.abs(offsets))

    i = np.floor((py + 1.0) / g.hy).astype(np.intp)
    j = np.floor((px + 1.0) / g.hx).astype(np.intp)
    ok = (i >= 0) & (i < g.shape[0]) & (j >= 0) & (j < g.shape[1])
    np.maximum.at(p, (i[ok], j[ok]), values[ok])


def _scratch(g, rng):
    p = np.zeros(g.shape)
    _add_scratch(g, rng, p)
    if rng.random() < 0.12:
        _add_scratch(g, rng, p)
    return p


def _local(g, rng):
    a_min = max(0.11, 1.6 * g.h)
    a = a_min + (0.35 - a_min) * rng.random() ** 1.3
    b = max(a * rng.uniform(0.5, 1.0), 1.3 * g.h)
    lo = max(0.32, a + 0.12)
    hi = max(lo + 0.02, 0.92 - a)
    rc = rng.uniform(lo, hi)
    phi = rng.uniform(0.0, _TWO_PI)
    blob = _blob(g, rng, rc * np.cos(phi), rc * np.sin(phi), a, b)
    return blob * _density(g, rng, 3.0, 14.0) * _strength(g, rng, 0.45)


def _edge_local(g, rng):
    lo = max(0.15, 1.6 * g.h)
    half = lo + (1.2 - lo) * rng.random() ** 1.3
    d_lo = max(0.07, 1.4 * g.h)
    depth = d_lo + (0.38 - d_lo) * rng.random() ** 1.4
    phi = rng.uniform(0.0, _TWO_PI)
    t = np.abs((g.theta - phi + np.pi) % _TWO_PI - np.pi) / half
    t = t + rng.uniform(0.0, 0.12) * _smooth(g, rng, 3.0, 10.0)

    # Depth profile along the rim: pointed, lens-shaped or nearly flat.
    exponent = rng.uniform(1.5, 7.0)
    shape = 1.0 - np.minimum(np.maximum(t, 0.0), 2.0) ** exponent
    shape = np.maximum(shape, -1.0)
    rough = rng.uniform(0.02, 0.2) * _smooth(g, rng, 4.0, 14.0)
    soft = rng.uniform(0.05, 0.2)
    p = _sigmoid(((g.r - 1.0) / depth + shape + rough) / soft)
    return p * _density(g, rng, 3.0, 12.0) * _strength(g, rng, 0.45)


def _centre(g, rng):
    a_min = max(0.14, 1.8 * g.h)
    a = a_min + (0.55 - a_min) * rng.random() ** 1.2
    b = max(a * rng.uniform(0.65, 1.0), 1.5 * g.h)
    rc = rng.uniform(0.0, 0.15)
    phi = rng.uniform(0.0, _TWO_PI)
    blob = _blob(g, rng, rc * np.cos(phi), rc * np.sin(phi), a, b)
    return blob * _density(g, rng, 2.0, 10.0, 0.25) * _strength(g, rng, 0.55)


def _donut(g, rng):
    inner = rng.uniform(max(0.14, 1.5 * g.h), 0.42)
    outer = min(inner + rng.uniform(max(0.14, 1.6 * g.h), 0.42), 0.85)
    rc = rng.uniform(0.0, 0.13)
    phi = rng.uniform(0.0, _TWO_PI)
    t = rng.uniform(0.0, np.pi)
    ct, st = np.cos(t), np.sin(t)
    dx = g.x - rc * np.cos(phi)
    dy = g.y - rc * np.sin(phi)
    stretch = np.sqrt(rng.uniform(1.0, 1.3))
    d = np.hypot((ct * dx + st * dy) / stretch, (ct * dy - st * dx) * stretch)

    rough = 0.15 * min(inner, outer - inner)
    d_in = d + rng.uniform(0.1, 1.0) * rough * _smooth(g, rng, 3.0, 10.0)
    d_out = d + rng.uniform(0.1, 1.6) * rough * _smooth(g, rng, 3.0, 10.0)
    soft_in = rng.uniform(0.06, 0.2) * inner
    soft_out = rng.uniform(0.06, 0.25) * (outer - inner)
    band = (_sigmoid((d_in - inner) / soft_in)
            * _sigmoid((outer - d_out) / soft_out))

    # One side may be weaker, but the ring stays recognisable.
    side = 1.0 + rng.uniform(0.0, 0.25) * _angular(g, rng)
    p = band * np.clip(side, 0.35, 1.3)
    p *= _density(g, rng, 3.0, 10.0, 0.2) * _strength(g, rng, 0.5)
    if rng.random() < 0.4:
        p = np.maximum(p, rng.uniform(0.0, 0.1))
    return p


def _edge_ring(g, rng):
    d_lo = max(0.045, 1.1 * g.h)
    depth = d_lo + (max(0.24, d_lo + 0.05) - d_lo) * rng.random() ** 1.5
    vary = 1.0 + rng.uniform(0.0, 0.3) * _angular(g, rng)
    local_depth = depth * np.clip(vary, 0.6, 1.7)
    rough = rng.uniform(0.0, 0.15) * _smooth(g, rng, 5.0, 16.0)
    soft = rng.uniform(0.05, 0.2)
    p = _sigmoid(((g.r - 1.0) / local_depth + 1.0 + rough) / soft)

    side = 1.0 + rng.uniform(0.0, 0.25) * _angular(g, rng)
    p *= np.clip(side, 0.45, 1.3)
    if rng.random() < 0.45:      # an opening in the ring
        phi = rng.uniform(0.0, _TWO_PI)
        half = rng.uniform(0.1, 0.85)
        t = np.abs((g.theta - phi + np.pi) % _TWO_PI - np.pi)
        keep = rng.uniform(0.0, 0.4)
        p *= keep + (1.0 - keep) * _sigmoid(
            (t - half) / rng.uniform(0.03, 0.12))
    return p * _density(g, rng, 3.0, 12.0, 0.2) * _strength(g, rng, 0.5)


def _scattered(g, rng):
    level = rng.uniform(0.2, 0.62)
    broad = rng.uniform(0.0, 0.15) * _smooth(g, rng, 1.0, 5.0)
    fine = rng.uniform(0.0, 0.2) * _smooth(g, rng, 8.0, 25.0, 10)
    return level * np.clip(1.0 + broad + fine, 0.5, 1.5)


def _near_full(g, rng):
    level = rng.uniform(0.91, 1.0)
    uneven = rng.uniform(0.0, 0.04) * _smooth(g, rng, 1.0, 8.0)
    p = np.clip(level + uneven, 0.8, 1.0)
    if rng.random() < 0.3:       # a small patch that partly survives
        a = rng.uniform(0.08, 0.2)
        b = a * rng.uniform(0.5, 1.0)
        rc = np.sqrt(rng.random())
        phi = rng.uniform(0.0, _TWO_PI)
        patch = _blob(g, rng, rc * np.cos(phi), rc * np.sin(phi), a, b)
        p = p * (1.0 - rng.uniform(0.2, 0.8) * patch)
    return p


_PATTERNS = {
    1: _scratch,
    2: _local,
    3: _edge_local,
    4: _centre,
    5: _donut,
    6: _edge_ring,
    7: _scattered,
    8: _near_full,
}


def draw(kind, R, C, rng):
    """Return an (R, C) array of failure probabilities for pattern `kind`."""
    try:
        pattern = _PATTERNS[int(kind)]
    except KeyError:
        raise ValueError("kind must be an integer from 1 to 8") from None
    g = _grid(int(R), int(C))
    p = pattern(g, rng)
    # Some discs also carry a slight haze of extra failures.
    if kind <= 6 and rng.random() < 0.3:
        haze = rng.uniform(0.0, 0.04)
        p = p + haze * (1.0 - p)
    return np.clip(p, 0.0, 1.0)
