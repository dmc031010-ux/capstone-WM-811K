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
    disc = rad <= 1.0
    # Edge cells: at least one of the four neighbours is off the disc.
    out = np.pad(rad > 0.99, 1, constant_values=True)
    edge = (out[1:-1, 1:-1] | out[:-2, 1:-1] | out[2:, 1:-1]
            | out[1:-1, :-2] | out[1:-1, 2:])
    n_edge = int((edge & disc).sum())
    return x, y, X, Y, rad, bins, disc, edge, n_edge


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


def _density(x, y, rng, lo, hi, uneven, scale, cell):
    """Peak failure probability with smooth unevenness and optional patchiness."""
    peak = rng.uniform(lo, hi)
    u = rng.uniform(0.0, uneven)
    p = peak * (1.0 - u * (0.5 + 0.5 * _field(x, y, rng, scale)))
    if rng.random() < 0.45:  # small passing patches, a few cells wide
        f = _field(x, y, rng, rng.uniform(0.9, 2.0) * cell, 6)
        p = p * (1.0 - rng.uniform(0.2, 0.7) * np.clip(0.3 - 1.5 * f, 0.0, 1.0))
    return p


def _angular_noise(rng, kmax=7):
    """Smooth periodic noise, roughly in [-1, 1], on the angle table."""
    k = np.arange(1, kmax + 1)
    w = rng.uniform(0.2, 1.0, kmax) / np.sqrt(k)
    ph = rng.uniform(0, 2 * np.pi, kmax)
    return np.cos(np.outer(_ANG, k) + ph) @ w / (0.7 * w.sum())


def _angle_from(a0):
    """Absolute angular distance from a0 on the angle table."""
    return np.abs((_ANG - a0 + np.pi) % (2 * np.pi) - np.pi)


def _blob(geo, rng, cx, cy, a, b, soft, wobble):
    """Irregular, rotated, soft-edged ellipse."""
    x, y, X, Y = geo[:4]
    t = rng.uniform(0, np.pi)
    c, s = np.cos(t), np.sin(t)
    dx, dy = X - cx, Y - cy
    q = np.sqrt(((c * dx + s * dy) / a) ** 2 + ((c * dy - s * dx) / b) ** 2)
    return _ramp(1.0 - q + wobble * _field(x, y, rng, 0.7 * a), soft)


def _add_loose(p, geo, rng, cx, cy, reach, strength, cell):
    """Add loose, clumpy failures that thin out away from (cx, cy)."""
    x, y, X, Y = geo[:4]
    t = rng.uniform(0, np.pi)
    c, s = np.cos(t), np.sin(t)
    dx, dy = X - cx, Y - cy
    other = reach * rng.uniform(0.5, 1.0)
    q2 = ((c * dx + s * dy) / reach) ** 2 + ((c * dy - s * dx) / other) ** 2
    f = _field(x, y, rng, rng.uniform(0.9, 2.0) * cell, 6)
    h = strength * np.exp(-q2) * np.clip(0.6 + 1.4 * f, 0.0, 1.0)
    return 1.0 - (1.0 - p) * (1.0 - h)


def _scratch(R, C, rng):
    px, py = 2.0 / C, 2.0 / R
    cell = max(px, py)
    step = 0.4 * min(px, py)

    min_len = max(0.5, 7.0 * cell)
    length = min_len + (1.8 - min_len) * rng.random() ** 1.3
    n = int(length / step) + 2
    t = np.linspace(0.0, 1.0, n)

    # Heading along the path: straight, gently bent or strongly curved.
    if rng.random() < 0.15:
        turn = rng.uniform(1.2, 2.5) * rng.choice((-1.0, 1.0))
    else:
        turn = rng.normal(0.0, 0.55)
    head = (rng.uniform(0, 2 * np.pi) + turn * (t - 0.5)
            + rng.uniform(0.0, 0.3)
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
        rr = 0.8 * np.sqrt(rng.random()) * (1.0 - i / tries)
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
        gap = np.abs(t - rng.uniform(0.1, 0.9)) < rng.uniform(0.015, 0.06)
        along[gap] *= rng.uniform(0.0, 0.2)
    if rng.random() < 0.4:
        fade = np.clip(0.3 + t / rng.uniform(0.1, 0.5), 0.0, 1.0)
        along *= fade if rng.random() < 0.5 else fade[::-1]
    along *= rng.uniform(0.55, 1.0)

    # Rasterise a thin ribbon around the path.
    width = rng.uniform(0.2, 1.6) * np.sqrt(px * py)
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
    if rng.random() < 0.3:  # large: may cover the middle or touch the rim
        a = rng.uniform(0.35, 0.6)
        ratio = rng.uniform(0.65, 1.0)
    else:
        a = rng.uniform(0.13, 0.35)
        ratio = rng.uniform(0.5, 1.0)
    a = max(a, 2.0 * cell)
    b = max(a * ratio, min(a, 1.6 * cell))
    # The cluster's own centre is clearly off the middle and inside the rim.
    d = rng.uniform(max(0.3, min(0.7 * a + 0.12, 0.36)),
                    min(0.7, 0.98 - 0.75 * a))
    t = rng.uniform(0, 2 * np.pi)
    cx, cy = d * np.cos(t), d * np.sin(t)
    p = _blob(geo, rng, cx, cy, a, b,
              rng.uniform(0.08, 0.45), rng.uniform(0.0, 0.5))
    p = p * _density(x, y, rng, 0.55, 1.0, 0.45, a, cell)
    if rng.random() < 0.45:  # loose tail, mostly on the outer side
        shift = rng.uniform(0.0, 0.3)
        t2 = t + rng.normal(0.0, 0.8)
        p = _add_loose(p, geo, rng, cx + shift * np.cos(t2),
                       cy + shift * np.sin(t2),
                       min(rng.uniform(1.2, 2.0) * a, 0.6),
                       rng.uniform(0.1, 0.5), cell)
    return p


def _centre(geo, cell, rng):
    x, y = geo[:2]
    a = max(rng.uniform(0.15, 0.52), 1.8 * cell)
    b = max(a * rng.uniform(0.65, 1.0), min(a, 1.5 * cell))
    d = rng.uniform(0.0, 0.15)
    t = rng.uniform(0, 2 * np.pi)
    cx, cy = d * np.cos(t), d * np.sin(t)
    p = _blob(geo, rng, cx, cy, a, b,
              rng.uniform(0.08, 0.5), rng.uniform(0.0, 0.4))
    p = p * _density(x, y, rng, 0.6, 1.0, 0.4, a, cell)
    if rng.random() < 0.5:  # loose halo around the dense core
        p = _add_loose(p, geo, rng, cx, cy,
                       min(rng.uniform(1.4, 2.5) * a, 0.65),
                       rng.uniform(0.1, 0.5), cell)
    return p


def _donut(geo, cell, rng):
    x, y, X, Y = geo[:4]
    d = rng.uniform(0.0, 0.12)
    t = rng.uniform(0, 2 * np.pi)
    inner = max(rng.uniform(0.14, 0.4), 1.6 * cell)
    width = max(rng.uniform(0.13, 0.36), 1.4 * cell)
    width = min(width, 0.87 - d - inner)
    dx, dy = X - d * np.cos(t), Y - d * np.sin(t)

    # Slightly elliptical radius, then an irregular outline.
    e = rng.uniform(0.0, 0.12)
    f = rng.uniform(0, np.pi)
    c, s = np.cos(f), np.sin(f)
    q = np.sqrt(((c * dx + s * dy) * (1.0 + e)) ** 2
                + ((c * dy - s * dx) * (1.0 - e)) ** 2)
    q = q + rng.uniform(0.0, 0.3) * min(inner, width) * _field(x, y, rng, 0.35)
    soft_in = rng.uniform(0.1, 0.45) * min(inner, width)
    soft_out = rng.uniform(0.1, 0.5) * width
    p = _ramp(q - inner, soft_in) * _ramp(inner + width - q, soft_out)
    p = p * _density(x, y, rng, 0.45, 1.0, 0.55, 0.4, cell)
    if rng.random() < 0.4:  # a few failures left inside the hole
        p = np.maximum(p, rng.uniform(0.0, 0.12) * (q < inner))
    return p


def _rim_part(geo, cell, rng):
    """Cluster at the rim covering at most about half the circumference."""
    x, y, _, _, rad, bins = geo[:6]
    a0 = rng.uniform(-np.pi, np.pi)
    dist = _angle_from(a0)
    depth = max(0.1 + 0.4 * rng.random() ** 1.3, 1.8 * cell)
    half = max(0.22 + 1.28 * rng.random() ** 1.2, 2.2 * cell)
    present = _ramp(half - dist, min(rng.uniform(0.1, 0.35) * half, 0.35))
    # From a flat band to a rounded bump growing inwards from the rim.
    bump = np.sqrt(np.clip(1.0 - (dist / (1.2 * half)) ** 2, 0.0, 1.0))
    prof = depth * bump ** rng.uniform(0.2, 1.6)
    prof = prof * (1.0 + rng.uniform(0.0, 0.4) * _angular_noise(rng))
    prof = np.maximum(prof, 1.1 * cell)
    soft = max(rng.uniform(0.1, 0.5) * depth, 0.2 * cell)
    p = _ramp(rad - 1.0 + prof[bins], soft) * present[bins]
    p = p * _density(x, y, rng, 0.5, 1.0, 0.5, 0.35, cell)
    if rng.random() < 0.45:  # loose failures reaching inwards
        r = rng.uniform(0.65, 0.9)
        t = a0 + rng.uniform(-0.4, 0.4) * half
        p = _add_loose(p, geo, rng, r * np.cos(t), r * np.sin(t),
                       rng.uniform(0.25, 0.5), rng.uniform(0.15, 0.6), cell)
    return p


def _rim_full(geo, cell, rng):
    """Band along all or most of the rim, down to a single cell thick."""
    x, y, _, _, rad, bins, _, edge, _ = geo
    thin = rng.random() < 0.4
    if thin:
        depth = rng.uniform(0.5, 1.2) * cell
        # A few spots where the line is thicker.
        prof = depth + rng.uniform(0.0, 3.0) * cell * np.clip(
            _angular_noise(rng, 10) - rng.uniform(0.0, 0.3), 0.0, 1.0)
    else:
        depth = max(rng.uniform(0.05, 0.22), 1.3 * cell)
        prof = depth * (1.0 + rng.uniform(0.0, 0.45) * _angular_noise(rng))
        if rng.random() < 0.4:  # thicker on one side
            prof = prof * (1.0 + rng.uniform(0.1, 0.5)
                           * np.cos(_ANG - rng.uniform(-np.pi, np.pi)))
        prof = np.maximum(prof, 1.1 * cell)

    present = np.ones(_BINS)
    if rng.random() < 0.5:  # an open or weak stretch, at most about a third
        dist = _angle_from(rng.uniform(-np.pi, np.pi))
        rest = rng.uniform(0.0, 0.5)
        present = rest + (1.0 - rest) * _ramp(
            dist - rng.uniform(0.1, 1.0), rng.uniform(0.05, 0.3))
    if rng.random() < 0.5:  # density varying around the rim
        present = present * (1.0 - rng.uniform(0.1, 0.7) * np.clip(
            0.5 + 0.7 * _angular_noise(rng, 5), 0.0, 1.0))

    soft = max(rng.uniform(0.1, 0.5) * depth, 0.2 * cell)
    p = _ramp(rad - 1.0 + prof[bins], soft)
    if thin:
        p = np.maximum(p, edge * rng.uniform(0.75, 1.0))
    p = p * present[bins]
    return p * _density(x, y, rng, 0.5, 1.0, 0.4, 0.35, cell)


def _scattered(geo, rng):
    x, y, _, _, rad = geo[:5]
    p = rng.uniform(0.27, 0.65) * (
        1.0 + rng.uniform(0.0, 0.4) * _field(x, y, rng, 0.5))
    if rng.random() < 0.4:  # weak trend between middle and rim
        p = p * (1.0 + rng.uniform(-0.25, 0.25) * (2.0 * rad * rad - 1.0))
    return np.clip(p, 0.12, 0.78)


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
    elif kind == 2:
        p = _local(geo, cell, rng)
    elif kind == 3:
        p = _rim_part(geo, cell, rng)
    elif kind == 4:
        p = _centre(geo, cell, rng)
    elif kind == 5:
        p = _donut(geo, cell, rng)
    elif kind == 6:
        p = _rim_full(geo, cell, rng)
    elif kind == 7:
        p = _scattered(geo, rng)
    else:
        p = _near_full(geo, rng)

    if kind <= 6:
        # Keep small or faint patterns distinguishable from healthy scatter.
        need = {1: 7.0, 2: 9.0, 3: 9.0, 4: 7.0, 5: 10.0,
                6: 0.4 * geo[8]}[kind]
        total = float(p[geo[6]].sum())
        if 0.0 < total < need:
            p = p * (need / total)
    return np.clip(p, 0.0, 1.0)
