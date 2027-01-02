"""AutoMove (draft, not registered yet): SEARCH for the geometric program that turns one class into another.

One program family covers every hand-made move:
  fail(p) = OR over K source wafers of fail_k( polar( p - shift ) with radius (rho - hole) / zoom )
            inside an angular window and a source-radius window, painted on a labeled none wafer.
Each program holds ranges; every made wafer draws its own numbers inside them.
Score = MMD between frozen self-supervised features of made wafers and of the few labeled target wafers
(no target label beyond those few, no training).
"""
import math

import torch

import name_moves as N
from data import CLASSES, NONE

# name: (lowest, highest) value a range end can take
SPACE = dict(hole=(0.0, 0.6), zoom=(0.4, 1.6), shift=(0.0, 1.6), window=(0.05, 1.0), r_in=(0.0, 0.9), r_out=(0.1, 1.05))
KEYS = list(SPACE)
LAYERS = (1, 2, 4, 8, 16, 32)


def decode(z):
    """z in [0,1]^(2*len(KEYS)) -> {name: (lo, hi)}"""
    out = {}
    for i, k in enumerate(KEYS):
        lo, hi = SPACE[k]
        a, b = sorted((float(z[2 * i]), float(z[2 * i + 1])))
        out[k] = (lo + a * (hi - lo), lo + b * (hi - lo))
    return out


def apply(mk, src, K, prog, n):
    """n made wafers from class `src` with K stacked layers."""
    dev = mk.dev
    i = mk.pick(NONE, n)
    canvas, hw = mk.x[i].float(), mk.hw[i]
    u = {k: N._u(n, *prog[k], dev) for k in KEYS}
    y, x = N.die_coords(hw)
    a = N._u(n, -math.pi, math.pi, dev)
    y, x = y - u["shift"] * a.sin(), x - u["shift"] * a.cos()
    rho, phi = torch.hypot(y, x), torch.atan2(y, x)
    q = (rho - u["hole"]) / u["zoom"]
    # the window is centred on the direction that points back to the wafer centre, so a shifted arc stays inside
    d = torch.atan2((phi - a - math.pi).sin(), (phi - a - math.pi).cos()).abs()
    on = (q >= 0) & (q >= u["r_in"]) & (q <= u["r_out"]) & (d <= u["window"] * math.pi)
    fail = torch.zeros_like(on)
    for _ in range(K):
        s = mk.pick(src, n)
        b = phi * (1 - 2 * (torch.rand(n, 1, 1, device=dev) < 0.5).float()) + N._u(n, -math.pi, math.pi, dev)
        fail |= N.read(mk.x[s].float(), q * b.sin(), q * b.cos())
    return N.paint(canvas, fail & on)


def mmd(f, g, scale):
    """Unbiased MMD^2 with a mix of three Gaussian widths."""
    k = lambda a, b: sum(torch.exp(-torch.cdist(a, b) ** 2 / (2 * (scale * s) ** 2)) for s in (0.5, 1.0, 2.0)) / 3
    n, m = len(f), len(g)
    kf, kg = k(f, f), k(g, g)
    return ((kf.sum() - kf.trace()) / (n * (n - 1)) + (kg.sum() - kg.trace()) / (m * (m - 1)) - 2 * k(f, g).mean()).item()


@torch.no_grad()
def search(mk, enc, target, gen, iters=8, pop=96, n=64, elite=12):
    """Cross-entropy search per (source, layers); returns the best few (score, source, K, program)."""
    from wafer import augment as A
    t = mk.x[mk.by[target]].float()[:, None]
    g = torch.cat([enc(A.hflip(A.rotate(t))) for _ in range(max(1, 256 // len(t)))])  # labeled targets, turned
    scale = torch.cdist(g, g).median().item()
    best = []
    for src in range(len(CLASSES)):
        if src == target:
            continue
        for K in (LAYERS if src in (NONE, CLASSES.index("Random")) else (1,)):
            mu, sd = torch.full((2 * len(KEYS),), 0.5), torch.full((2 * len(KEYS),), 0.35)
            for _ in range(iters):
                z = (mu + sd * torch.randn(pop, len(mu), generator=gen)).clamp(0, 1)
                s = torch.tensor([mmd(enc(apply(mk, src, K, decode(v), n)[:, None]), g, scale) for v in z])
                e = z[s.argsort()[:elite]]
                mu, sd = e.mean(0), e.std(0) + 0.02
                best.append((s.min().item(), CLASSES[src], K, decode(z[s.argmin()])))
    return sorted(best, key=lambda r: r[0])[:10], scale
