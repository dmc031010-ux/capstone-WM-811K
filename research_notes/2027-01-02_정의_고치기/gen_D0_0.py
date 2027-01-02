"""Random probability maps for eight failure patterns on a disc-shaped grid."""
from functools import lru_cache

import numpy as np

_BINS = 360
_ANG = (np.arange(_BINS) + 0.5) * (2 * np.pi / _BINS) - np.pi


@lru_cache(maxsize=256)
def _geometry(R, C):
    """Cell-centre coordinates in units of the disc radius (treat as read-only)."""
    y = (np.arange(R) + 0.5) * 2.0 / R - 1.0
    x = (np.arange(C) + 0.5) * 2.0 / C - 1.0
    X, Y = np.meshgrid(x, y)
    rad = np.hypot(X, Y)
    ang = np.arctan2(Y, X)
    bins = ((ang + np.pi) * (_BINS / (2 * np.pi))).astype(np.intp) % _BINS
    return x, y, X, Y, rad, bins, rad <= 1.0


def _field(x, y, rng, scale, n=4):
    """Smooth random field in [-1, 1]; `scale` is its typical feature size."""
    k = rng.uniform(0.5, 2.2, n) / scale
    a = rng.uniform(0, 2 * np.pi, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    w = rng.uniform(0.4, 1.0, n)
    w /= w.sum()
    u = np.outer(y, k * np.sin(a)) + ph
    v = np.outer(k * np.cos(a), x)
    return (np.cos(u) * w) @ np.cos(v) - (np.sin(u) * w) @ np.sin(v)


def _ramp(d, soft):
    """0 to 1 transition centred at d = 0 with half-width `soft`."""
    return np.clip(0.5 + d / (2.0 * soft), 0.0, 1.0)


def _density(x, y, rng, lo, hi, uneven, scale, faint=None):
    """Peak failure probability with smooth unevenness, sometimes faint."""
    if faint is not None and rng.random() < 0.2:
        peak = rng.uniform(faint, lo)
    else:
        peak = rng.uniform(lo, hi)
    u = rng.uniform(0.0, uneven)
    return peak * (1.0 - u * (0.5 + 0.5 * _field(x, y, rng, scale)))


def _ragged(x, y, rng, p, strength):
    """Thin the pattern out in small irregular spots."""
    f = _field(x, y, rng, rng.uniform(0.1, 0.25), 5)
    cuts = _ramp(f - rng.uniform(0.1, 0.5), 0.15)
    return p * (1.0 - rng.uniform(0.0, strength) * cuts)


def _angular_noise(rng, kmax=7):
    """Smooth periodic noise, roughly in [-1, 1], on the angle table."""
    k = np.arange(1, kmax + 1)
    w = rng.uniform(0.2, 1.0, kmax) / np.sqrt(k)
    ph = rng.uniform(0, 2 * np.pi, kmax)
    return np.cos(np.outer(_ANG, k) + ph) @ w / (0.7 * w.sum())


def _angle_from(a0):
    """Absolute angular distance from a0 on the angle table."""
    return np.abs((_ANG - a0 + np.pi) % (2 * np.pi) - np.pi)


def _blob(geo, rng, cx, cy, a, b, soft, wobble, tilt=None, halo=None):
    """Irregular, rotated, soft-edged ellipse.

    `halo` is an optional (extent, level) pair for a sparse surrounding zone.
    """
    x, y, X, Y = geo[:4]
    t = rng.uniform(0, np.pi) if tilt is None else tilt
    c, s = np.cos(t), np.sin(t)
    dx, dy = X - cx, Y - cy
    q = np.sqrt(((c * dx + s * dy) / a) ** 2 + ((c * dy - s * dx) / b) ** 2)
    q = q - wobble * _field(x, y, rng, 0.7 * a)
    p = _ramp(1.0 - q, soft)
    if halo is not None:
        extent, level = halo
        p = np.maximum(p, level * _ramp(extent - q, 0.35 * extent))
    return p


def _scratch(R, C, rng):
    px, py = 2.0 / C, 2.0 / R
    cell = max(px, py)
    step = 0.4 * min(px, py)

    min_len = max(0.45, 6.0 * cell)
    length = min_len + (1.8 - min_len) * rng.random() ** 1.3
    n = int(length / step) + 2
    t = np.linspace(0.0, 1.0, n)

    # Heading along the path: straight, gently bent or strongly curved.
    if rng.random() < 0.15:
        turn = rng.uniform(1.2, 2.5) * rng.choice((-1.0, 1.0))
    else:
        turn = rng.normal(0.0, 0.55)
    head = (rng.uniform(0, 2 * np.pi) + turn * (t - 0.5)
            + rng.uniform(0.0, 0.35)
            * np.sin(2 * np.pi * rng.uniform(0.5, 2.0) * t
                     + rng.uniform(0, 2 * np.pi)))
    ch, sh = np.cos(head), np.sin(head)
    ds = length / (n - 1)
    x0, y0 = np.cumsum(ch) * ds, np.cumsum(sh) * ds
    x0 -= x0.mean()
    y0 -= y0.mean()

    # Place it so that a long enough part lies on the disc.
    best, bx, by = -1.0, x0, y0
    tries = 12
    for i in range(tries):
        rr = 0.85 * np.sqrt(rng.random()) * (1.0 - i / tries)
        aa = rng.uniform(0, 2 * np.pi)
        xs, ys = x0 + rr * np.cos(aa), y0 + rr * np.sin(aa)
        inside = np.mean(xs * xs + ys * ys < 0.96) * length
        if inside > best:
            best, bx, by = inside, xs, ys
        if inside >= 0.9 * min_len:
            break

    # Failure probability along the path: uneven, with gaps and faded ends.
    along = 1.0 - rng.uniform(0.0, 0.4) * (
        0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 4.0) * t
                           + rng.uniform(0, 2 * np.pi)))
    for _ in range(rng.integers(0, 4)):
        gap = np.abs(t - rng.uniform(0.1, 0.9)) < rng.uniform(0.015, 0.07)
        along[gap] *= rng.uniform(0.0, 0.2)
    if rng.random() < 0.4:
        fade = np.clip(0.3 + t / rng.uniform(0.1, 0.5), 0.0, 1.0)
        along *= fade if rng.random() < 0.5 else fade[::-1]
    along *= rng.uniform(0.45, 1.0)

    # Rasterise a thin ribbon around the path.
    width = (0.2 + 1.8 * rng.random() ** 1.3) * np.sqrt(px * py)
    m = int(np.ceil(width / step)) + 1
    off = np.linspace(-0.5, 0.5, m)[:, None] * width
    off = off * (1.0 + rng.uniform(0.0, 0.4)
                 * np.sin(2 * np.pi * rng.uniform(0.5, 2.0) * t
                          + rng.uniform(0, 2 * np.pi)))
    j = np.floor((bx - off * sh + 1.0) / px).astype(np.intp)
    i = np.floor((by + off * ch + 1.0) / py).astype(np.intp)
    val = np.broadcast_to(along, i.shape)
    ok = (i >= 0) & (i < R) & (j >= 0) & (j < C)
    p = np.zeros(R * C)
    np.maximum.at(p, i[ok] * C + j[ok], val[ok])
    return p.reshape(R, C)


def _local(geo, cell, rng):
    x, y = geo[:2]
    a = max(0.12 + 0.3 * rng.random() ** 1.3, 1.6 * cell)
    b = max(min(a * rng.uniform(0.4, 1.0), 0.3), min(a, 1.3 * cell))
    # The cluster may stretch towards the middle or the rim,
    # but its centre stays clear of both.
    d = rng.uniform(max(0.3, 0.8 * a + 0.1), min(0.72, 1.02 - 0.8 * a))
    t = rng.uniform(0, 2 * np.pi)
    tilt = t + rng.normal(0.0, 0.3) if rng.random() < 0.4 else None
    halo = None
    if rng.random() < 0.35:
        halo = (rng.uniform(1.3, 1.9), rng.uniform(0.1, 0.4))
    p = _blob(geo, rng, d * np.cos(t), d * np.sin(t), a, b,
              rng.uniform(0.08, 0.45), rng.uniform(0.0, 0.4), tilt, halo)
    p = p * _density(x, y, rng, 0.45, 1.0, 0.5, a, faint=0.3)
    return _ragged(x, y, rng, p, 0.6)


def _centre(geo, cell, rng):
    x, y = geo[:2]
    a = max(0.13 + 0.52 * rng.random() ** 1.3, 1.6 * cell)
    b = max(a * rng.uniform(0.65, 1.0), min(a, 1.3 * cell))
    # Large blobs may sit further off-centre; they still cover the middle.
    d = rng.uniform(0.0, max(0.12, 0.5 * a))
    t = rng.uniform(0, 2 * np.pi)
    halo = None
    if rng.random() < 0.4:
        extent = min(rng.uniform(1.4, 2.4), max(1.2, 0.8 / a))
        halo = (extent, rng.uniform(0.1, 0.4))
    p = _blob(geo, rng, d * np.cos(t), d * np.sin(t), a, b,
              rng.uniform(0.08, 0.5), rng.uniform(0.0, 0.35), None, halo)
    p = p * _density(x, y, rng, 0.55, 1.0, 0.4, a, faint=0.35)
    return _ragged(x, y, rng, p, 0.6)


def _donut(geo, cell, rng):
    x, y, X, Y = geo[:4]
    bins = geo[5]
    d = rng.uniform(0.0, 0.15)
    t = rng.uniform(0, 2 * np.pi)
    inner = max(rng.uniform(0.14, 0.42), 1.6 * cell)
    width = max(rng.uniform(0.13, 0.4), 1.4 * cell)
    width = min(width, 0.9 - d - inner)
    dx, dy = X - d * np.cos(t), Y - d * np.sin(t)

    # Slightly elliptical radius, then an irregular outline.
    e = rng.uniform(0.0, 0.12)
    f = rng.uniform(0, np.pi)
    c, s = np.cos(f), np.sin(f)
    q = np.sqrt(((c * dx + s * dy) * (1.0 + e)) ** 2
                + ((c * dy - s * dx) * (1.0 - e)) ** 2)
    q = q + rng.uniform(0.0, 0.35) * min(inner, width) * _field(x, y, rng, 0.35)
    soft_in = rng.uniform(0.1, 0.45) * min(inner, width)
    soft_out = rng.uniform(0.1, 0.5) * width
    p = _ramp(q - inner, soft_in) * _ramp(inner + width - q, soft_out)
    p = p * _density(x, y, rng, 0.45, 1.0, 0.55, 0.4, faint=0.32)
    if rng.random() < 0.4:  # weaker or broken over part of the turn
        weak = _ramp(_angular_noise(rng, 4) - rng.uniform(0.1, 0.5), 0.2)
        p = p * (1.0 - rng.uniform(0.2, 0.8) * weak)[bins]
    p = _ragged(x, y, rng, p, 0.5)
    if rng.random() < 0.5:  # a few failures left inside the hole
        level = min(rng.uniform(0.0, 0.18), 0.3 * float(p.max()))
        p = np.maximum(p, level * (q < inner))
    return p


def _rim(geo, cell, rng, full):
    x, y, _, _, rad, bins, _ = geo
    a0 = rng.uniform(-np.pi, np.pi)
    dist = _angle_from(a0)
    if full:
        if rng.random() < 0.35:  # hardly more than the outermost cells
            depth = rng.uniform(0.8, 1.5) * cell
        else:
            depth = max(rng.uniform(0.04, 0.22), rng.uniform(0.9, 1.4) * cell)
        if rng.random() < 0.5:  # an opening, at most about a quarter turn
            half = rng.uniform(0.1, 0.75)
            present = _ramp(dist - half, rng.uniform(0.05, 0.25))
            present = np.maximum(present, rng.uniform(0.0, 0.3))
        else:
            present = np.ones(_BINS)
        prof = depth * (1.0 + rng.uniform(0.0, 0.4) * _angular_noise(rng))
        if rng.random() < 0.4:  # thicker on one side
            prof = prof * (1.0 + rng.uniform(0.1, 0.45)
                           * np.cos(_ANG - rng.uniform(-np.pi, np.pi)))
        if rng.random() < 0.4:  # local thick patches
            for _ in range(rng.integers(1, 4)):
                da = _angle_from(rng.uniform(-np.pi, np.pi))
                prof = prof + (rng.uniform(0.04, 0.14)
                               * np.exp(-(da / rng.uniform(0.08, 0.3)) ** 2))
    else:
        depth = max(0.07 + 0.43 * rng.random() ** 1.3, 1.4 * cell)
        half = max(rng.uniform(0.18, 1.45), 1.6 * cell)
        present = _ramp(half - dist, rng.uniform(0.1, 0.35) * half)
        # From a flat band to a rounded bump growing inwards from the rim.
        bump = np.sqrt(np.clip(1.0 - (dist / (1.2 * half)) ** 2, 0.0, 1.0))
        prof = depth * bump ** rng.uniform(0.2, 1.8)
        prof = prof * (1.0 + rng.uniform(0.0, 0.4) * _angular_noise(rng))
        if rng.random() < 0.25:  # a tongue reaching inwards
            da = _angle_from(a0 + rng.uniform(-0.6, 0.6) * half)
            prof = prof + (rng.uniform(0.08, 0.3)
                           * np.exp(-(da / rng.uniform(0.1, 0.3)) ** 2))
            prof = np.minimum(prof, 0.68)
        if rng.random() < 0.35:  # thin tails running on along the rim
            reach = min(1.8, half * rng.uniform(1.2, 1.8))
            tail = rng.uniform(0.3, 0.9) * _ramp(reach - dist, 0.2)
            present = np.maximum(present, tail)
    prof = np.maximum(prof, min(depth, 0.9 * cell))
    soft = max(rng.uniform(0.1, 0.5) * depth, 0.2 * cell)
    p = _ramp(rad - 1.0 + prof[bins], soft) * present[bins]
    p = p * _density(x, y, rng, 0.45, 1.0, 0.5, 0.35, faint=0.35)
    return _ragged(x, y, rng, p, 0.5)


def _scattered(geo, rng):
    x, y, X, Y, rad = geo[:5]
    p = (0.13 + 0.49 * rng.random() ** 1.2) * (
        1.0 + rng.uniform(0.0, 0.4) * _field(x, y, rng, 0.5))
    if rng.random() < 0.4:  # small clumps without any overall shape
        p = p * (1.0 + rng.uniform(0.1, 0.5) * _field(x, y, rng, 0.15, 5))
    if rng.random() < 0.4:  # weak trend between middle and rim
        p = p * (1.0 + rng.uniform(-0.25, 0.35) * (2.0 * rad * rad - 1.0))
    if rng.random() < 0.3:  # weak trend across the disc
        t = rng.uniform(0, 2 * np.pi)
        p = p * (1.0 + rng.uniform(0.0, 0.3)
                 * (np.cos(t) * X + np.sin(t) * Y))
    if rng.random() < 0.25:  # outermost cells fail more often
        p = p * (1.0 + rng.uniform(0.2, 0.8) * _ramp(rad - 0.93, 0.05))
    return np.clip(p, 0.08, 0.75)


def _near_full(geo, rng):
    x, y, _, _, rad = geo[:5]
    p = rng.uniform(0.91, 1.0) - rng.uniform(0.0, 0.08) * (
        0.5 + 0.5 * _field(x, y, rng, 0.4))
    if rng.random() < 0.35:  # small patch where some cells survive
        d = rng.uniform(0.0, 0.95)
        t = rng.uniform(0, 2 * np.pi)
        a = rng.uniform(0.1, 0.25)
        hole = _blob(geo, rng, d * np.cos(t), d * np.sin(t), a,
                     a * rng.uniform(0.5, 1.0), 0.4, 0.3)
        p = p * (1.0 - rng.uniform(0.2, 0.8) * hole)
    if rng.random() < 0.2:  # slightly healthier rim
        p = p * (1.0 - rng.uniform(0.05, 0.3) * _ramp(rad - 0.95, 0.04))
    return p


def draw(kind, R, C, rng):
    """Return an (R, C) array of failure probabilities for pattern `kind` (1-8)."""
    kind, R, C = int(kind), int(R), int(C)
    if not 1 <= kind <= 8:
        raise ValueError("kind must be an integer from 1 to 8")
    geo = _geometry(R, C)
    cell = 2.0 / min(R, C)

    if kind == 1:
        p = _scratch(R, C, rng)
        if rng.random() < 0.1:  # a second, weaker stroke
            p = np.maximum(p, rng.uniform(0.5, 1.0) * _scratch(R, C, rng))
    elif kind == 2:
        p = _local(geo, cell, rng)
    elif kind == 3:
        p = _rim(geo, cell, rng, full=False)
    elif kind == 4:
        p = _centre(geo, cell, rng)
    elif kind == 5:
        p = _donut(geo, cell, rng)
    elif kind == 6:
        p = _rim(geo, cell, rng, full=True)
    elif kind == 7:
        p = _scattered(geo, rng)
    else:
        p = _near_full(geo, rng)

    if kind <= 6:
        # Keep small or faint patterns visible after sampling.
        inside = geo[6]
        cells = int(np.count_nonzero(inside))
        total = float(p[inside].sum())
        if kind == 1:
            need = 6.0
        elif kind <= 4:
            need = min(max(0.012 * cells, 5.0), 40.0)
        elif kind == 5:
            need = min(max(0.03 * cells, 10.0), 80.0)
        else:
            need = min(max(0.02 * cells, 10.0), 60.0)
        if 0.0 < total < need:
            p = p * (need / total)
    return np.clip(p, 0.0, 1.0)
