"""DualMetric-WNet: decoupled Die-Pitch (native h x w) stem -> canonical wafer-disk warp -> Wafer-Radius backbone.

Strict parameter-matched variant of WMRNet(use_rzp=True) (exact 130,961 params):
  - Stage 1 runs stride-1 masked 3x3 convs on each wafer's exact native die lattice (0:h, 0:w)
    with MaskedBatchNorm2d so zero-padding outside valid dies never contaminates statistics or edges.
  - Metric-Transfer Bridge warps learned die-pitch features from (0:h, 0:w) onto a canonical 48x48
    wafer disk via differentiable bilinear grid_sample (with continuous rotation + hflip in train).
  - Stages 2-4 + RadialZonePool2d are identical to WMRNet(use_rzp=True).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from wafer.models import RadialZonePool2d


class MaskedBatchNorm2d(nn.Module):
    """BatchNorm2d that computes mean/var strictly over valid mask pixels (exact same 2*C params)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: (B, 1, H, W) float/bool in {0, 1}
        m = mask.to(x.dtype)
        if self.training:
            # Compute stats in fp32 for AMP stability
            xf = x.float()
            mf = m.float()
            denom = mf.sum(dim=(0, 2, 3)).clamp_min(1.0)  # (1,)
            mean = (xf * mf).sum(dim=(0, 2, 3)) / denom
            diff = (xf - mean.view(1, -1, 1, 1)) * mf
            var = (diff * diff).sum(dim=(0, 2, 3)) / denom
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                self.running_mean.mul_(1.0 - self.momentum).add_(mean * self.momentum)
                n_eff = denom.clamp_min(2.0)
                unbiased_var = var * (n_eff / (n_eff - 1.0))
                self.running_var.mul_(1.0 - self.momentum).add_(unbiased_var * self.momentum)
            use_mean, use_var = mean, var
        else:
            use_mean, use_var = self.running_mean.float(), self.running_var.float()

        inv_std = torch.rsqrt(use_var + self.eps)
        w = self.weight.float() * inv_std
        b = self.bias.float() - use_mean * w
        out = x.float() * w.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)
        return (out.to(x.dtype)) * m


def d4_augment_native(cells: torch.Tensor, hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Lossless D4 symmetry (rot90 + hflip) inside top-left (0:h, 0:w) of (B, 1, 96, 96) canvas."""
    b, _, s, _ = cells.shape
    dev = cells.device
    h = hw[:, 0].clamp(max=s)
    w = hw[:, 1].clamp(max=s)

    k = torch.randint(0, 4, (b,), device=dev)
    flip = torch.randint(0, 2, (b,), device=dev).bool()

    # Output dimensions after rot90(k): swap h, w when k is odd
    odd = (k % 2) == 1
    out_h = torch.where(odd, w, h)
    out_w = torch.where(odd, h, w)

    # Coordinate grids (B, S, S) in [0, S-1]
    idx = torch.arange(s, device=dev)
    oy = idx[None, :, None].expand(b, s, s)
    ox = idx[None, None, :].expand(b, s, s)
    inside = (oy < out_h[:, None, None]) & (ox < out_w[:, None, None])

    # Apply horizontal flip in output frame first
    ox_f = torch.where(flip[:, None, None], (out_w[:, None, None] - 1 - ox).clamp(min=0), ox)

    # Inverse map of rot90(k) (counter-clockwise k*90 deg) from (oy, ox_f) -> (sy, sx) in (0:h, 0:w)
    # k=0: (oy, ox_f)
    # k=1 (90 CCW, out_h=w, out_w=h): sy = ox_f, sx = w - 1 - oy
    # k=2 (180): sy = h - 1 - oy, sx = w - 1 - ox_f
    # k=3 (270 CCW, out_h=w, out_w=h): sy = h - 1 - ox_f, sx = oy
    h1 = (h - 1)[:, None, None]
    w1 = (w - 1)[:, None, None]
    k3 = k[:, None, None]

    sy = torch.where(
        k3 == 0, oy,
        torch.where(k3 == 1, ox_f, torch.where(k3 == 2, h1 - oy, h1 - ox_f)),
    ).clamp(0, s - 1)
    sx = torch.where(
        k3 == 0, ox_f,
        torch.where(k3 == 1, w1 - oy, torch.where(k3 == 2, w1 - ox_f, oy)),
    ).clamp(0, s - 1)

    bi = torch.arange(b, device=dev)[:, None, None]
    out = cells[bi, 0, sy, sx] * inside.to(cells.dtype)
    return out.unsqueeze(1), torch.stack([out_h, out_w], dim=1)


def build_metric_warp_grid(
    hw: torch.Tensor,
    out_size: int = 48,
    canvas_size: int = 96,
    augment: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build grid_sample grid mapping canonical wafer disk [-1, 1]^2 -> native sub-box [0:w, 0:h] in canvas."""
    b = hw.shape[0]
    dev = hw.device
    lin = (torch.arange(out_size, device=dev, dtype=torch.float32) + 0.5) / out_size * 2.0 - 1.0
    yc, xc = torch.meshgrid(lin, lin, indexing="ij")  # (out_size, out_size)
    xc = xc.unsqueeze(0).expand(b, -1, -1)
    yc = yc.unsqueeze(0).expand(b, -1, -1)

    if augment:
        # Continuous rotation + hflip in canonical circular wafer space (preserves disk geometry)
        ang = torch.rand(b, 1, 1, device=dev) * (2.0 * math.pi)
        ca, sa = torch.cos(ang), torch.sin(ang)
        fl = torch.where(torch.rand(b, 1, 1, device=dev) < 0.5, -1.0, 1.0)
        xf = xc * fl
        xr = xf * ca - yc * sa
        yr = xf * sa + yc * ca
    else:
        xr, yr = xc, yc

    # Map [-1, 1] -> [-1, -1 + 2 * (hw / canvas_size)] for align_corners=False
    h = hw[:, 0].clamp(max=canvas_size).float().view(b, 1, 1)
    w = hw[:, 1].clamp(max=canvas_size).float().view(b, 1, 1)
    x_src = -1.0 + (w / canvas_size) * (xr + 1.0)
    y_src = -1.0 + (h / canvas_size) * (yr + 1.0)

    # Mask coordinates outside canonical [-1, 1]^2 (corners after rotation) out-of-bounds -> zero-padded
    oob = (xr < -1.0) | (xr > 1.0) | (yr < -1.0) | (yr > 1.0)
    x_src = torch.where(oob, torch.full_like(x_src, 2.0), x_src)
    y_src = torch.where(oob, torch.full_like(y_src, 2.0), y_src)
    return torch.stack([x_src, y_src], dim=-1).to(dtype)


class DualMetricWMRNet(nn.Module):
    """Exact 130,961-param dual-metric counterpart to WMRNet(use_rzp=True).

    When fed (x_in, hw):
      - Stage 1 runs stride-1 masked convs on (0:h, 0:w) inside the 96x96 canvas.
      - Metric-Transfer Bridge warps (0:h, 0:w) features + valid mask to canonical 48x48 wafer disk.
      - Stages 2-4 + RadialZonePool2d run identically to WMRNet(use_rzp=True).
    """

    def __init__(self, num_classes: int, in_ch: int = 1, out_dim: int = 36, native_mode: bool = True, warp_mode: str = "bilinear"):
        super().__init__()
        self.native_mode = bool(native_mode)
        self.warp_mode = str(warp_mode)

        # Stage 1 (Die-Pitch Micro Stem, stride=1 on native (0:h, 0:w)): exact same conv/BN params as WMRBody Stage 1
        self.s1_c1 = nn.Conv2d(in_ch, 24, 3, stride=1, padding=1, bias=False)
        self.s1_b1 = MaskedBatchNorm2d(24)
        self.s1_c2 = nn.Conv2d(24, 24, 3, stride=1, padding=1, bias=False)
        self.s1_b2 = MaskedBatchNorm2d(24)

        # Stage 2: 48 -> 24 (24 -> 40)
        self.s2_c1 = nn.Conv2d(24, 40, 3, padding=1, bias=False)
        self.s2_b1 = nn.BatchNorm2d(40)
        self.s2_c2 = nn.Conv2d(40, 40, 3, padding=1, bias=False)
        self.s2_b2 = nn.BatchNorm2d(40)
        self.s2_skip = nn.Conv2d(24, 40, 1, bias=False)
        self.s2_sb = nn.BatchNorm2d(40)

        # Stage 3: 24 -> 12 (40 -> 56)
        self.s3_c1 = nn.Conv2d(40, 56, 3, padding=1, bias=False)
        self.s3_b1 = nn.BatchNorm2d(56)
        self.s3_c2 = nn.Conv2d(56, 56, 3, padding=1, bias=False)
        self.s3_b2 = nn.BatchNorm2d(56)
        self.s3_skip = nn.Conv2d(40, 56, 1, bias=False)
        self.s3_sb = nn.BatchNorm2d(56)

        # Stage 4: 12 -> 6 (56 -> 72, grouped 3x3)
        self.s4_c1 = nn.Conv2d(56, 72, 3, padding=1, groups=2, bias=False)
        self.s4_b1 = nn.BatchNorm2d(72)
        self.s4_c2 = nn.Conv2d(72, 72, 3, padding=1, groups=2, bias=False)
        self.s4_b2 = nn.BatchNorm2d(72)
        self.s4_skip = nn.Conv2d(56, 72, 1, bias=False)
        self.s4_sb = nn.BatchNorm2d(72)

        self.zpool = RadialZonePool2d(72, out_dim=out_dim)
        self.feat_dim = int(out_dim)
        self.norm = nn.LayerNorm(self.feat_dim)
        self.fc = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x_in: torch.Tensor, hw: torch.Tensor | None = None, warp_aug: bool = False) -> torch.Tensor:
        b, _, s, _ = x_in.shape
        if hw is None or not self.native_mode:
            hw_use = torch.full((b, 2), s, device=x_in.device, dtype=torch.long)
        else:
            hw_use = hw.clamp(max=s)

        # Stage 1: Die-Pitch Micro Stem on native (0:h, 0:w) with exact valid-die masking
        v_nat = (x_in[:, :1] > 0.25).to(x_in.dtype)
        h1 = F.gelu(self.s1_b1(self.s1_c1(x_in), v_nat)) * v_nat
        h1 = F.gelu(self.s1_b2(self.s1_c2(h1), v_nat)) * v_nat

        # Differentiable Metric-Transfer Bridge: (0:h, 0:w) -> canonical 48x48 wafer disk
        grid = build_metric_warp_grid(hw_use, out_size=48, canvas_size=s, augment=warp_aug, dtype=h1.dtype)
        h48 = F.grid_sample(h1, grid, mode=self.warp_mode, padding_mode="zeros", align_corners=False)
        v48 = (F.grid_sample(v_nat, grid, mode=self.warp_mode, padding_mode="zeros", align_corners=False) > 0.5).to(h1.dtype)
        h48 = h48 * v48

        # Stages 2-4: Canonical Wafer-Radius Macro Backbone (identical to WMRBody)
        res2 = self.s2_b2(self.s2_c2(F.gelu(self.s2_b1(self.s2_c1(h48)))))
        h2 = F.avg_pool2d(F.gelu(res2 + self.s2_sb(self.s2_skip(h48))) * v48, 2)
        v24 = F.max_pool2d(v48, 2)

        res3 = self.s3_b2(self.s3_c2(F.gelu(self.s3_b1(self.s3_c1(h2)))))
        f12 = F.avg_pool2d(F.gelu(res3 + self.s3_sb(self.s3_skip(h2))) * v24, 2)
        v12 = F.max_pool2d(v24, 2)

        res4 = self.s4_b2(self.s4_c2(F.gelu(self.s4_b1(self.s4_c1(f12)))))
        f6 = F.avg_pool2d(F.gelu(res4 + self.s4_sb(self.s4_skip(f12))) * v12, 2)

        # RadialZonePool2d expects x_in with >0.25 on valid wafer pixels; v48 in {0, 1} matches exact semantics
        feat = self.norm(self.zpool(f6, v48))
        return self.fc(feat)
