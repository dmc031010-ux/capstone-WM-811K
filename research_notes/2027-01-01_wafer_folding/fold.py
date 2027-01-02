"""Shared statistics: every function takes F (fails per die) and V (tests per die), both (n,h,w) float32, and returns one score per map."""
import numpy as np

AB = [(a, b) for a in range(1, 9) for b in range(1, 9) if a * b > 1]
COS = {}


def box(x, k=2):
    """sum over a (2k+1)^2 window"""
    for ax in (1, 2):
        c = np.cumsum(np.pad(x, [(0, 0)] + [(k + 1, k) if i == ax else (0, 0) for i in (1, 2)]), axis=ax, dtype=np.float32)
        x = np.take(c, np.arange(2 * k + 1, c.shape[ax]), ax) - np.take(c, np.arange(0, c.shape[ax] - 2 * k - 1), ax)
    return x


def cosets(n, a):
    """(2a, n) indicator: half of the wafer x position modulo a"""
    if (n, a) not in COS:
        r = np.arange(n)
        m = np.zeros((2 * a, n), np.float32)
        m[(r >= n / 2) * a + r % a, r] = 1
        COS[n, a] = m
    return COS[n, a]


def resid(F, V):
    """fails beyond the 5x5 local rate, and their binomial variance"""
    m = np.clip(box(F) / np.maximum(box(V), 1), 0, 1)
    return F - m * V, np.maximum(m * (1 - m), 0.02) * V


def fold(res, var):
    """(n,63 periods) lists: per period the four quadrant z values are combined in three ways.
    quad = best position by its weakest quadrant (ours) | one = best position over the whole wafer | chi = epoch-folding chi-square, as a normal score"""
    n, h, w = res.shape
    quad, one, chi = (np.full((n, len(AB)), -9, np.float32) for _ in range(3))
    pos = np.zeros((n, len(AB)), np.int16)
    for k, (a, b) in enumerate(AB):
        A, B = cosets(h, a), cosets(w, b)
        s, v = (A @ res @ B.T).reshape(n, 2, a, 2, b), (A @ var @ B.T).reshape(n, 2, a, 2, b)
        z = (s / np.sqrt(np.maximum(v, 0.5))).min((1, 3)).reshape(n, -1)
        pos[:, k] = z.argmax(1)
        quad[:, k] = z.max(1)
        z = (s.sum((1, 3)) / np.sqrt(np.maximum(v.sum((1, 3)), 0.5))).reshape(n, -1)
        one[:, k] = z.max(1)
        d = a * b - 1
        x = ((z ** 2).sum(1) / d) ** (1 / 3)
        chi[:, k] = (x - (1 - 2 / (9 * d))) / np.sqrt(2 / (9 * d))
    return quad, one, chi, pos
