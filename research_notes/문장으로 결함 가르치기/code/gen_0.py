import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def _noise(y, x, rng, freq, k=6):
    """Smooth random field over the grid, about zero mean and unit variance."""
    ang = rng.uniform(0.0, 2.0 * np.pi, k)
    mag = freq * rng.uniform(0.5, 1.5, k)
    phase = rng.uniform(0.0, 2.0 * np.pi, k)
    a = np.outer(y, mag * np.sin(ang)) + phase
    b = np.outer(x, mag * np.cos(ang))
    # cos(a + b) summed over k waves, written as two matrix products
    f = np.cos(a) @ np.cos(b).T - np.sin(a) @ np.sin(b).T
    return f / np.sqrt(k / 2.0)


def _strength(rng, lo, pitch):
    """Overall fail probability; small grids get a higher floor so that
    a pattern made of few cells stays visible."""
    lo = min(0.8, lo + 1.5 * max(0.0, pitch - 0.04))
    return lo + (1.0 - lo) * rng.random() ** 0.8


def _uneven(y, x, rng, freq, most=0.55):
    """Multiplicative density variation in [1 - most, 1]."""
    depth = rng.uniform(0.0, most)
    n = _noise(y, x, rng, freq)
    return 1.0 - depth * np.clip(0.5 + 0.5 * n, 0.0, 1.0)


def _ellipse(X, Y, cx, cy, a, b, ang):
    """Normalised elliptical distance: 1 on the outline."""
    c, s = np.cos(ang), np.sin(ang)
    dx, dy = X - cx, Y - cy
    u = (dx * c + dy * s) / a
    v = (dy * c - dx * s) / b
    return np.sqrt(u * u + v * v)


def _blob(y, x, X, Y, rng, cx, cy, a, b, ang, lobe_dir):
    """Irregular compact cluster, sometimes with a second smaller lobe."""
    size = np.sqrt(a * b)
    d = _ellipse(X, Y, cx, cy, a, b, ang)
    if rng.random() < 0.35:
        shift = size * rng.uniform(0.6, 0.95)
        q = size * rng.uniform(0.45, 0.7)
        d2 = _ellipse(X, Y, cx + shift * np.cos(lobe_dir),
                      cy + shift * np.sin(lobe_dir),
                      q, q * rng.uniform(0.7, 1.0),
                      rng.uniform(0.0, np.pi))
        d = np.minimum(d, d2)
    d = d + rng.uniform(0.03, 0.2) * _noise(
        y, x, rng, rng.uniform(1.5, 3.5) / size)
    p = _sigmoid((1.0 - d) / rng.uniform(0.05, 0.22))
    return p * _uneven(y, x, rng, rng.uniform(1.5, 3.5) / size)


def _scratch(R, C, rng, pitch):
    lmin = max(0.5, 7.0 * pitch)
    length = lmin + (1.8 - lmin) * rng.random() ** 1.2
    n = int(length * max(R, C) / 2.0 / 0.4) + 2
    s = np.linspace(0.0, 1.0, n)

    # Path built by integrating a slowly changing heading
    bend = rng.uniform(-2.2, 2.2) * rng.random()
    bend2 = rng.uniform(-0.8, 0.8) * rng.random()
    wiggle = rng.uniform(0.0, 0.25)
    head = (rng.uniform(0.0, 2.0 * np.pi) + bend * s + bend2 * s * s
            + wiggle * np.sin(2.0 * np.pi * rng.uniform(0.5, 2.0) * s
                              + rng.uniform(0.0, 2.0 * np.pi)))
    px = np.cumsum(np.cos(head)) * length / n
    py = np.cumsum(np.sin(head)) * length / n
    px -= px.mean()
    py -= py.mean()

    # Place it so that most of it is on the disc and it does not hug the rim
    reach = 0.8
    for _ in range(25):
        r0 = reach * np.sqrt(rng.random())
        t = rng.uniform(0.0, 2.0 * np.pi)
        qx, qy = px + r0 * np.cos(t), py + r0 * np.sin(t)
        rr = np.sqrt(qx * qx + qy * qy)
        if (rr < 0.97).mean() > 0.85 and (rr > 0.85).mean() < 0.3:
            break
        reach *= 0.85

    # Density along the path: slow variation, faded ends, gaps
    m = 1.0 - rng.uniform(0.0, 0.5) * (0.5 + 0.5 * np.sin(
        2.0 * np.pi * rng.uniform(0.5, 3.0) * s
        + rng.uniform(0.0, 2.0 * np.pi)))
    if rng.random() < 0.4:
        fade = rng.uniform(0.1, 0.4)
        end = s if rng.random() < 0.5 else 1.0 - s
        m = m * np.clip(0.35 + 0.65 * end / fade, 0.0, 1.0)
    for _ in range(rng.integers(0, 4)):
        g = rng.uniform(0.1, 0.9)
        half = 0.5 * rng.uniform(0.03, 0.12)
        m = np.where(np.abs(s - g) < half, m * rng.uniform(0.0, 0.2), m)
    m = m * _strength(rng, 0.55, pitch)

    # Splat path points onto the nearest 3x3 cells; distances in cell units
    gy = (qy + 1.0) * R / 2.0 - 0.5
    gx = (qx + 1.0) * C / 2.0 - 0.5
    off = np.arange(-1, 2)
    oy = np.repeat(off, 3)
    ox = np.tile(off, 3)
    iy = np.rint(gy).astype(np.int64)[:, None] + oy
    ix = np.rint(gx).astype(np.int64)[:, None] + ox
    dist = np.sqrt((iy - gy[:, None]) ** 2 + (ix - gx[:, None]) ** 2)
    wmax = 0.7 if min(R, C) < 40 else 0.95
    width = rng.uniform(0.48, wmax)
    v = _sigmoid((width - dist) / rng.uniform(0.05, 0.13)) * m[:, None]

    ok = (iy >= 0) & (iy < R) & (ix >= 0) & (ix < C)
    idx = (iy * C + ix)[ok]
    v = v[ok]
    order = np.argsort(v)
    out = np.zeros(R * C)
    out[idx[order]] = v[order]  # the largest value is written last and wins
    return out.reshape(R, C)


def _local(y, x, X, Y, rng, pitch):
    lo = max(0.09, 1.4 * pitch)
    a = lo + (0.34 - lo) * rng.random() ** 1.2
    b = max(a * rng.uniform(0.45, 1.0), min(a, 1.1 * pitch))
    ang = rng.uniform(0.0, np.pi)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    # Extent along the radius keeps it off both the middle and the rim
    ext = np.hypot(a * np.cos(ang - phi), b * np.sin(ang - phi))
    r0 = rng.uniform(max(0.32, ext + 0.12), max(0.46, 0.88 - ext))
    side = np.pi / 2.0 if rng.random() < 0.5 else -np.pi / 2.0
    lobe = phi + side + rng.uniform(-0.3, 0.3)
    p = _blob(y, x, X, Y, rng, r0 * np.cos(phi), r0 * np.sin(phi),
              a, b, ang, lobe)
    return p * _strength(rng, 0.5, pitch)


def _edge_local(y, x, X, Y, rng, pitch):
    r = np.sqrt(X * X + Y * Y)
    phi = rng.uniform(-np.pi, np.pi)
    # Angle relative to the centre of the cluster, in [-pi, pi]
    c, s = np.cos(phi), np.sin(phi)
    dphi = np.abs(np.arctan2(Y * c - X * s, X * c + Y * s))

    hlo = max(0.14, 1.6 * pitch)
    half = hlo + (1.55 - hlo) * rng.random() ** 1.6
    dlo = max(0.07, 1.4 * pitch)
    depth = dlo + (0.36 - dlo) * rng.random() ** 1.3
    k = rng.uniform(2.0, 5.0)
    radial = np.maximum(0.0, 1.0 - r) / depth
    d = np.sqrt(radial * radial + (dphi / half) ** k)
    size = np.sqrt(depth * min(half, 0.6))
    d = d + rng.uniform(0.03, 0.18) * _noise(
        y, x, rng, rng.uniform(1.5, 3.5) / size)
    p = _sigmoid((1.0 - d) / rng.uniform(0.05, 0.2))
    p = p * _uneven(y, x, rng, rng.uniform(1.0, 3.0) / size)
    return p * _strength(rng, 0.5, pitch)


def _center(y, x, X, Y, rng, pitch):
    lo = max(0.13, 1.6 * pitch)
    a = lo + (0.55 - lo) * rng.random() ** 1.1
    b = max(a * rng.uniform(0.6, 1.0), min(a, 1.3 * pitch))
    r0 = rng.uniform(0.0, min(0.17, 0.08 + 0.3 * b))
    t = rng.uniform(0.0, 2.0 * np.pi)
    p = _blob(y, x, X, Y, rng, r0 * np.cos(t), r0 * np.sin(t), a, b,
              rng.uniform(0.0, np.pi), rng.uniform(0.0, 2.0 * np.pi))
    return p * _strength(rng, 0.6, pitch)


def _donut(y, x, X, Y, rng, pitch):
    hw = rng.uniform(max(0.06, 0.8 * pitch), 0.18)
    hlo = max(0.15, 1.5 * pitch)
    hole = rng.uniform(hlo, max(hlo + 0.02, min(0.48, 0.80 - 2.0 * hw)))
    mid = hole + hw
    r0 = rng.uniform(0.0, 0.11)
    t = rng.uniform(0.0, 2.0 * np.pi)
    cx, cy = r0 * np.cos(t), r0 * np.sin(t)
    q = rng.uniform(0.88, 1.0)
    d = _ellipse(X, Y, cx, cy, 1.0, q, rng.uniform(0.0, np.pi))
    d = d + hw * rng.uniform(0.05, 0.3) * _noise(
        y, x, rng, rng.uniform(1.5, 3.5) / mid)
    p = _sigmoid((1.0 - np.abs(d - mid) / hw) / rng.uniform(0.06, 0.22))

    # One side of the ring may be weaker than the other
    tilt = rng.uniform(0.0, 0.6) * rng.random()
    a = rng.uniform(0.0, 2.0 * np.pi)
    side = ((X - cx) * np.cos(a) + (Y - cy) * np.sin(a)) / (mid + hw)
    p = p * (1.0 - tilt * np.clip(0.5 + 0.5 * side, 0.0, 1.0))
    p = p * _uneven(y, x, rng, rng.uniform(1.5, 4.0) / mid, 0.45)

    # A few stray failures may remain inside the hole
    if rng.random() < 0.4:
        p = np.maximum(p, rng.uniform(0.02, 0.12) * (d < mid))
    return p * _strength(rng, 0.55, pitch)


def _edge_ring(y, x, X, Y, rng, pitch):
    r = np.sqrt(X * X + Y * Y)
    dlo = max(0.04, 1.3 * pitch)
    depth = dlo + (max(0.22, dlo + 0.04) - dlo) * rng.random() ** 1.3

    # Band may be wider on one side, with an irregular inner boundary
    a = rng.uniform(0.0, 2.0 * np.pi)
    ecc = rng.uniform(0.0, 0.35)
    side = X * np.cos(a) + Y * np.sin(a)
    local = depth * (1.0 + ecc * side)
    d = np.maximum(0.0, 1.0 - r) / local
    d = d + rng.uniform(0.03, 0.18) * _noise(
        y, x, rng, rng.uniform(3.0, 10.0))
    p = _sigmoid((1.0 - d) / rng.uniform(0.05, 0.2))

    # Sometimes a part of the circumference (at most about 80 degrees) is open
    if rng.random() < 0.4:
        g = rng.uniform(-np.pi, np.pi)
        half = rng.uniform(0.12, 0.7)
        c, s = np.cos(g), np.sin(g)
        dphi = np.abs(np.arctan2(Y * c - X * s, X * c + Y * s))
        keep = rng.uniform(0.0, 0.3)
        p = p * (keep + (1.0 - keep) * _sigmoid((dphi - half) / 0.06))

    p = p * _uneven(y, x, rng, rng.uniform(1.5, 7.0), 0.5)
    return p * _strength(rng, 0.55, pitch)


_AREA_KINDS = {2: _local, 3: _edge_local, 4: _center,
               5: _donut, 6: _edge_ring}


def draw(kind, R, C, rng):
    """Return an (R, C) array of fail probabilities for pattern `kind` (1-6).

    Coordinates are scaled so that the disc is the unit circle, whatever
    the ratio of R to C.
    """
    kind = int(kind)
    if kind != 1 and kind not in _AREA_KINDS:
        raise ValueError("kind must be an integer from 1 to 6")
    pitch = 2.0 / min(R, C)  # larger cell side, in disc radii
    if kind == 1:
        p = _scratch(R, C, rng, pitch)
    else:
        y = (2.0 * np.arange(R) + 1.0) / R - 1.0
        x = (2.0 * np.arange(C) + 1.0) / C - 1.0
        X, Y = np.meshgrid(x, y)
        p = _AREA_KINDS[kind](y, x, X, Y, rng, pitch)
    return np.clip(p, 0.0, 1.0)
