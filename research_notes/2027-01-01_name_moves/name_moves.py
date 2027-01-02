"""Name moves: geometric operators that CHANGE a wafer's class name in a known way.

  Center    --blow a hole open-->        Donut
  Edge-Ring --cut an arc, move inside--> Scratch
  none      --stack several wafers-->    Random  --stack more--> Near-full

No generator is trained and no pattern is drawn: every failing die comes from a real labeled wafer.
Maps are (B,96,96) tensors with 0 = outside, 1 = pass, 2 = fail; hw = native die grid of the canvas wafer.
"""
import math

import torch

S = 96


def _u(b, lo, hi, dev, *shape):
    return torch.rand(b, *(shape or (1, 1)), device=dev) * (hi - lo) + lo


def die_coords(hw):
    """Normalised (y, x) in [-1, 1] of the centre of the native die that owns each pixel."""
    p = torch.arange(S, device=hw.device, dtype=torch.float64) + 0.5
    out = []
    for n in (hw[:, 0], hw[:, 1]):
        n = n.double().clamp(max=S)[:, None]
        out.append(((2 * (p[None] * n / S).floor() + 1) / n - 1).float())
    b = len(hw)
    return out[0][:, :, None].expand(b, S, S), out[1][:, None, :].expand(b, S, S)


def read(src, y, x):
    """Is the source wafer failing at normalised position (y, x)?"""
    i, j = ((y + 1) * S / 2).floor().long(), ((x + 1) * S / 2).floor().long()
    ok = (i >= 0) & (i < S) & (j >= 0) & (j < S)
    b = torch.arange(len(src), device=src.device)[:, None, None]
    return ok & (src[b, i.clamp(0, S - 1), j.clamp(0, S - 1)] == 2)


def paint(canvas, fail):
    return torch.where(fail & (canvas == 1), 2.0, canvas)


def center_to_donut(src, canvas, hw):
    """Blow the centre point up into a hole of radius r0: radius rho reads the source at (rho - r0) / s."""
    b, dev = len(src), src.device
    y, x = die_coords(hw)
    rho, phi = torch.hypot(y, x), torch.atan2(y, x)
    r0, s = _u(b, 0.15, 0.35, dev), _u(b, 0.6, 1.0, dev)
    q = (rho - r0) / s
    a = phi * (1 - 2 * (torch.rand(b, 1, 1, device=dev) < 0.5).float()) + _u(b, -math.pi, math.pi, dev)
    return paint(canvas, (q >= 0) & (q <= 0.5) & read(src, q * a.sin(), q * a.cos()))


def ring_to_scratch(src, hw_src, canvas, hw, size):
    """Cut an arc of the failing rim and move it rigidly to the inside, in units of dies.
    size: arc length / wafer diameter, drawn from the labeled Scratches of the same 5 % subset."""
    b, dev = len(src), src.device
    y, x = die_coords(hw)
    H, W = (hw[:, k].float().clamp(max=S)[:, None, None] / 2 for k in (0, 1))
    Hs, Ws = (hw_src[:, k].float().clamp(max=S)[:, None, None] / 2 for k in (0, 1))
    t0, turn = _u(b, -math.pi, math.pi, dev), _u(b, -math.pi, math.pi, dev)
    r, a = 0.65 * _u(b, 0, 1, dev).sqrt(), _u(b, -math.pi, math.pi, dev)
    dy, dx = (y - r * a.sin()) * H, (x - r * a.cos()) * W            # dies from the new position
    ys = turn.sin() * dx + turn.cos() * dy + (Hs - 0.5) * t0.sin()  # same arc on the source rim
    xs = turn.cos() * dx - turn.sin() * dy + (Ws - 0.5) * t0.cos()
    yn, xn = ys / Hs, xs / Ws
    R = torch.minimum(Hs, Ws)
    length = torch.minimum(size[:, None, None] * 2 * torch.minimum(H, W), math.pi * R)  # at most half the rim
    d = torch.atan2(yn, xn) - t0
    d = torch.atan2(d.sin(), d.cos()).abs()
    rim = (1 - torch.hypot(yn, xn)) * R <= 1.5
    return paint(canvas, rim & (d <= length / (2 * R)) & read(src, yn, xn))


def stack(layers, canvas, lo, hi):
    """OR real none wafers (B,K,96,96, already on a similar grid) until a target fail rate is reached."""
    b, k = layers.shape[:2]
    f = torch.cat([(canvas == 2)[:, None], layers == 2], 1).cumsum(1, dtype=torch.uint8) > 0
    on = (canvas > 0)[:, None]
    rate = (f & on).sum((2, 3)) / on.sum((2, 3))
    want = _u(b, lo, hi, canvas.device)[:, 0]
    pick = (rate < want).sum(1).clamp(max=k)
    return paint(canvas, f[torch.arange(b, device=canvas.device), pick])
