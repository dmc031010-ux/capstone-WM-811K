"""SP-WNet (Sensitivity-Guided Projection Wafer Network) and TinyViT baseline.

Architecture stages:
  Stage 1: LearnableGeometricStem (1D Radial + Angular + Radon, optional 2D Polar/Oriented ablation)
  Stage 2: SensitivityGatedBlock x N (Residual SwiGLU / MLP with Class-Balanced Gradient Sensitivity Gate)
  Stage 3: Sensitivity Pruning + Linear Classification Head
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_std(x: torch.Tensor, dim: int, keepdim: bool = False, eps: float = 1e-12) -> torch.Tensor:
    """Numerically safe standard deviation whose gradient never diverges at zero variance."""
    return torch.sqrt(x.var(dim=dim, unbiased=False, keepdim=keepdim).clamp_min(0.0) + eps)


def _init_line_kernels(n_orient: int, ksize: int) -> torch.Tensor:
    """Initialize zero-mean ridge/line filters across n_orient angles in [0, pi)."""
    half = ksize // 2
    ax = torch.linspace(-1.0, 1.0, ksize)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    kernels = []
    for i in range(n_orient):
        th = i * math.pi / n_orient
        perp = -math.sin(th) * xx + math.cos(th) * yy
        along = math.cos(th) * xx + math.sin(th) * yy
        sigma_p = 1.6 / max(half, 1)
        ridge = torch.exp(-0.5 * (perp / sigma_p) ** 2) * torch.exp(-0.25 * along ** 2)
        ridge = ridge - ridge.mean()
        ridge = ridge / ridge.abs().sum().clamp_min(1e-6)
        kernels.append(ridge)
    return torch.stack(kernels, dim=0).unsqueeze(1)


def _init_strip_kernels(n_orient: int = 8, ksize: int = 13) -> torch.Tensor:
    """Initialize positive 1px-wide directional strip kernels along n_orient angles in [0, pi)."""
    ax = torch.linspace(-1.0, 1.0, ksize)
    yy, xx = torch.meshgrid(ax, ax, indexing="ij")
    sigma_p = 1.1 / max(ksize // 2, 1)
    kernels = []
    for i in range(n_orient):
        th = i * math.pi / n_orient
        perp = -math.sin(th) * xx + math.cos(th) * yy
        along = math.cos(th) * xx + math.sin(th) * yy
        strip = torch.exp(-0.5 * (perp / sigma_p) ** 2) * torch.exp(-0.2 * along ** 2)
        strip = strip / strip.sum().clamp_min(1e-6)
        kernels.append(strip)
    return torch.stack(kernels, dim=0).unsqueeze(1)


def _estimate_die_scale(x_f: torch.Tensor) -> torch.Tensor:
    """Unsupervised per-wafer die block size estimate s_hat in [1.0, 3.0]."""
    b, _, h, w = x_f.shape
    tx = ((x_f[..., 1:] - x_f[..., :-1]).abs() > 1e-6).any(dim=2).any(dim=1).float().sum(dim=-1)
    ty = ((x_f[:, :, 1:, :] - x_f[:, :, :-1, :]).abs() > 1e-6).any(dim=3).any(dim=1).float().sum(dim=-1)
    sx = w / (tx + 1.0)
    sy = h / (ty + 1.0)
    return (0.5 * (sx + sy)).clamp(1.0, 3.0).view(b, 1, 1, 1)


class CurvilinearEvidenceBranch(nn.Module):
    """Wafer-masked, r_map-aware multi-scale Cartesian curvilinear stem (~19K-30K params)."""

    def __init__(self, width: str = "base"):
        super().__init__()
        if width == "base":
            c1, c2, c3, c4 = 24, 40, 56, 64
        elif width == "wide":
            c1, c2, c3, c4 = 32, 48, 64, 80
        else:
            raise ValueError(f"CurvilinearEvidenceBranch width must be 'base' or 'wide', got {width!r}")
        self.width = width

        # Stage 1: 96 -> 48
        self.s1_conv = nn.Conv2d(4, c1, 3, padding=1, bias=False)
        self.s1_bn = nn.BatchNorm2d(c1)

        # Stage 2: 48 -> 24 with multi-orientation DW (3x3, 1x5, 5x1) + residual DW-Sep
        self.s2_dw3 = nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False)
        self.s2_dwh = nn.Conv2d(c1, c1, (1, 5), padding=(0, 2), groups=c1, bias=False)
        self.s2_dwv = nn.Conv2d(c1, c1, (5, 1), padding=(2, 0), groups=c1, bias=False)
        self.s2_pw = nn.Conv2d(c1, c2, 1, bias=False)
        self.s2_bn = nn.BatchNorm2d(c2)
        self.s2_rdw = nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False)
        self.s2_rpw = nn.Conv2d(c2, c2, 1, bias=False)
        self.s2_rbn = nn.BatchNorm2d(c2)

        # Stage 3: 24 -> 12 with standard + dilated DW (3x3 d=1, d=2) + residual DW-Sep
        self.s3_dw3 = nn.Conv2d(c2, c2, 3, padding=1, groups=c2, bias=False)
        self.s3_dwd = nn.Conv2d(c2, c2, 3, padding=2, dilation=2, groups=c2, bias=False)
        self.s3_pw = nn.Conv2d(c2, c3, 1, bias=False)
        self.s3_bn = nn.BatchNorm2d(c3)
        self.s3_rdw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=False)
        self.s3_rpw = nn.Conv2d(c3, c3, 1, bias=False)
        self.s3_rbn = nn.BatchNorm2d(c3)

        # Stage 4: 12 -> 12 evidence projection
        self.s4_dw = nn.Conv2d(c3, c3, 3, padding=1, groups=c3, bias=False)
        self.s4_pw = nn.Conv2d(c3, c4, 1, bias=False)
        self.s4_bn = nn.BatchNorm2d(c4)

        self.proj_glob = nn.Linear(2 * c4, 16)
        self.proj_in = nn.Linear(c4, 8)
        self.proj_mid = nn.Linear(c4, 8)
        self.proj_out = nn.Linear(c4, 8)

    @staticmethod
    def _masked_mean(feat: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        m = mask_bool.to(feat.dtype)
        return (feat * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1.0)

    def _pool_zone(self, feat: torch.Tensor, mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        v_max = self._masked_topk_mean(feat, mask_bool, k)
        if self.zone_stat == "max_avg":
            v_avg = self._masked_mean(feat, mask_bool)
            return torch.cat([v_max, v_avg], dim=1)
        return v_max

    @staticmethod
    def _masked_amax(feat: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        has_any = mask_bool.flatten(2).any(dim=2)
        vals = feat.masked_fill(~mask_bool, -1e4).amax(dim=(2, 3))
        return torch.where(has_any, vals, torch.zeros_like(vals))

    @staticmethod
    def _masked_topk_mean(feat: torch.Tensor, mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 1:
            return WaferTopoResBranch._masked_amax(feat, mask_bool)
        flat_f = feat.flatten(2)
        flat_m = mask_bool.flatten(2)
        kk = min(int(k), flat_f.shape[2])
        vals = flat_f.masked_fill(~flat_m, -1e4).topk(kk, dim=2).values
        valid_cnt = flat_m.sum(dim=2, keepdim=True)
        rank = torch.arange(kk, device=feat.device).view(1, 1, kk)
        keep = rank < valid_cnt
        denom = valid_cnt.clamp(min=1, max=kk).to(feat.dtype)
        out = (vals * keep.to(feat.dtype)).sum(dim=2) / denom.squeeze(2)
        return torch.where(valid_cnt.squeeze(2) > 0, out, torch.zeros_like(out))

    def forward(self, defect: torch.Tensor, valid: torch.Tensor, anom: torch.Tensor, r_2d: torch.Tensor) -> torch.Tensor:
        r_b = r_2d.expand(defect.shape[0], -1, -1, -1)
        x_geom = torch.cat([defect, valid, anom, r_b * valid], dim=1)

        # Stage 1 (96 -> 48): MaxPool preserves thin 1px scratches at full amplitude
        h1 = F.gelu(self.s1_bn(self.s1_conv(x_geom))) * valid
        h1 = F.max_pool2d(h1, 2)
        v48 = F.max_pool2d(valid, 2)

        # Stage 2 (48 -> 24)
        m2 = self.s2_dw3(h1) + self.s2_dwh(h1) + self.s2_dwv(h1)
        h2 = F.gelu(self.s2_bn(self.s2_pw(m2))) * v48
        h2 = h2 + F.gelu(self.s2_rbn(self.s2_rpw(self.s2_rdw(h2))))
        h2 = F.max_pool2d(h2 * v48, 2)
        v24 = F.max_pool2d(v48, 2)

        # Stage 3 (24 -> 12)
        m3 = self.s3_dw3(h2) + self.s3_dwd(h2)
        h3 = F.gelu(self.s3_bn(self.s3_pw(m3))) * v24
        h3 = h3 + F.gelu(self.s3_rbn(self.s3_rpw(self.s3_rdw(h3))))
        h3 = F.max_pool2d(h3 * v24, 2)
        v12 = F.max_pool2d(v24, 2)

        # Stage 4 (12 x 12)
        f = F.gelu(self.s4_bn(self.s4_pw(self.s4_dw(h3)))) * v12

        v_mask = v12 > 0.5
        r12 = F.adaptive_avg_pool2d(r_2d, (f.shape[-2], f.shape[-1]))
        g_max = self._masked_amax(f, v_mask)
        g_avg = (f * v_mask.to(f.dtype)).sum(dim=(2, 3)) / v_mask.to(f.dtype).sum(dim=(2, 3)).clamp_min(1.0)

        z_in = (r12 < 0.45) & v_mask
        z_mid = (r12 >= 0.45) & (r12 < 0.75) & v_mask
        z_out = (r12 >= 0.75) & v_mask

        return torch.cat(
            [
                self.proj_glob(torch.cat([g_max, g_avg], dim=1)),
                self.proj_in(self._masked_amax(f, z_in)),
                self.proj_mid(self._masked_amax(f, z_mid)),
                self.proj_out(self._masked_amax(f, z_out)),
            ],
            dim=1,
        )


class WaferTopoResBranch(nn.Module):
    """True-3x3 residual stem over 6 rotation-invariant wafer physics channels (~132K-148K params)."""

    def __init__(
        self,
        use_attn: bool = False,
        s1_stride: int = 1,
        in_mode: str = "6ch",
        use_zone_pool: bool = True,
        pool_topk: int = 1,
        down_pool: str = "max",
        use_fine_pool: bool = True,
        use_proj: bool = True,
        use_valid_mask: bool = True,
        zone_mode: str = "3zone",
        zone_stat: str = "max",
    ):
        super().__init__()
        self.use_attn = bool(use_attn)
        self.use_zone_pool = bool(use_zone_pool)
        self.use_fine_pool = bool(use_fine_pool)
        self.use_proj = bool(use_proj)
        self.use_valid_mask = bool(use_valid_mask)
        if zone_mode not in ("3zone", "2zone", "soft3"):
            raise ValueError(f"zone_mode must be '3zone', '2zone', or 'soft3', got {zone_mode!r}")
        if zone_stat not in ("max", "max_avg"):
            raise ValueError(f"zone_stat must be 'max' or 'max_avg', got {zone_stat!r}")
        self.zone_mode = zone_mode
        self.zone_stat = zone_stat
        self.pool_topk = int(pool_topk)
        if down_pool not in ("max", "avg"):
            raise ValueError(f"down_pool must be 'max' or 'avg', got {down_pool!r}")
        self.down_pool = down_pool
        self.s1_stride = int(s1_stride)
        if self.s1_stride not in (1, 2):
            raise ValueError(f"s1_stride must be 1 or 2, got {s1_stride!r}")
        in_ch_map = {"1ch": 1, "2ch": 2, "3ch": 3, "4ch": 4, "6ch": 6}
        if in_mode not in in_ch_map:
            raise ValueError(f"in_mode must be one of {list(in_ch_map)}, got {in_mode!r}")
        self.in_mode = in_mode
        # Stage 1: 96 -> 48 (in_ch -> 24)
        self.s1_c1 = nn.Conv2d(in_ch_map[in_mode], 24, 3, stride=self.s1_stride, padding=1, bias=False)
        self.s1_b1 = nn.BatchNorm2d(24)
        self.s1_c2 = nn.Conv2d(24, 24, 3, padding=1, bias=False)
        self.s1_b2 = nn.BatchNorm2d(24)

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

        if self.use_zone_pool and self.zone_mode == "soft3":
            self.zone_r_mu = nn.Parameter(torch.tensor([0.26, 0.58, 0.90]))
            self.zone_r_log_sig = nn.Parameter(torch.full((3,), math.log(0.20)))

        if self.use_proj:
            if self.use_fine_pool:
                self.proj_fine = nn.Linear(56, 12)
            self.proj_glob = nn.Linear(144, 18)
            if self.use_zone_pool:
                z_in_dim = 144 if self.zone_stat == "max_avg" else 72
                if self.zone_mode == "2zone":
                    self.proj_in = nn.Linear(z_in_dim, 9)
                    self.proj_out = nn.Linear(z_in_dim, 9)
                else:
                    self.proj_in = nn.Linear(z_in_dim, 6)
                    self.proj_mid = nn.Linear(z_in_dim, 6)
                    self.proj_out = nn.Linear(z_in_dim, 6)

        if self.use_attn:
            self.attn_norm = nn.LayerNorm(56)
            self.attn_q = nn.Linear(56, 4)
            self.attn_v = nn.Linear(56, 56)
            self.proj_attn = nn.Linear(4 * 56, 16)

    @staticmethod
    def _masked_mean(feat: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        m = mask_bool.to(feat.dtype)
        return (feat * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1.0)

    def _pool_zone(self, feat: torch.Tensor, mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        v_max = self._masked_topk_mean(feat, mask_bool, k)
        if self.zone_stat == "max_avg":
            v_avg = self._masked_mean(feat, mask_bool)
            return torch.cat([v_max, v_avg], dim=1)
        return v_max

    @staticmethod
    def _masked_amax(feat: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        has_any = mask_bool.flatten(2).any(dim=2)
        vals = feat.masked_fill(~mask_bool, -1e4).amax(dim=(2, 3))
        return torch.where(has_any, vals, torch.zeros_like(vals))

    @staticmethod
    def _masked_topk_mean(feat: torch.Tensor, mask_bool: torch.Tensor, k: int) -> torch.Tensor:
        if k <= 1:
            return WaferTopoResBranch._masked_amax(feat, mask_bool)
        flat_f = feat.flatten(2)
        flat_m = mask_bool.flatten(2)
        kk = min(int(k), flat_f.shape[2])
        vals = flat_f.masked_fill(~flat_m, -1e4).topk(kk, dim=2).values
        valid_cnt = flat_m.sum(dim=2, keepdim=True)
        rank = torch.arange(kk, device=feat.device).view(1, 1, kk)
        keep = rank < valid_cnt
        denom = valid_cnt.clamp(min=1, max=kk).to(feat.dtype)
        out = (vals * keep.to(feat.dtype)).sum(dim=2) / denom.squeeze(2)
        return torch.where(valid_cnt.squeeze(2) > 0, out, torch.zeros_like(out))

    def forward(
        self,
        defect: torch.Tensor,
        valid: torch.Tensor,
        anom: torch.Tensor,
        r_2d: torch.Tensor,
        return_spatial: bool = False,
    ):
        if self.in_mode == "1ch":
            x_in = 0.5 * (valid + defect)
        elif self.in_mode == "2ch":
            x_in = torch.cat([defect, valid], dim=1)
        elif self.in_mode == "3ch":
            r_b = r_2d.expand(defect.shape[0], -1, -1, -1)
            x_in = torch.cat([defect, valid, r_b * valid], dim=1)
        elif self.in_mode == "4ch":
            r_b = r_2d.expand(defect.shape[0], -1, -1, -1)
            x_in = torch.cat([defect, valid, anom, r_b * valid], dim=1)
        else:
            conn3_excl = ((F.avg_pool2d(defect, 3, stride=1, padding=1) * 9.0 - defect) / 8.0).clamp(0.0, 1.0) * defect
            ring_contrast = (F.avg_pool2d(defect, 7, stride=1, padding=3) - F.avg_pool2d(defect, 3, stride=1, padding=1)) * valid
            r_b = r_2d.expand(defect.shape[0], -1, -1, -1)
            x_in = torch.cat([defect, valid, anom, r_b * valid, conn3_excl, ring_contrast], dim=1)

        # Stage 1 (96 -> 48)
        m_val = valid if self.use_valid_mask else torch.ones_like(valid)
        if self.s1_stride == 2:
            v48 = F.max_pool2d(m_val, 2)
            h1 = F.gelu(self.s1_b1(self.s1_c1(x_in)))
            h1 = F.gelu(self.s1_b2(self.s1_c2(h1))) * v48
        else:
            h1 = F.gelu(self.s1_b1(self.s1_c1(x_in)))
            h1 = F.gelu(self.s1_b2(self.s1_c2(h1))) * m_val
            h1 = F.max_pool2d(h1, 2)
            v48 = F.max_pool2d(m_val, 2)

        # Stage 2 (48 -> 24)
        pool_fn = F.avg_pool2d if self.down_pool == "avg" else F.max_pool2d
        res2 = self.s2_b2(self.s2_c2(F.gelu(self.s2_b1(self.s2_c1(h1)))))
        h2 = F.gelu(res2 + self.s2_sb(self.s2_skip(h1))) * v48
        h2 = pool_fn(h2, 2)
        v24 = F.max_pool2d(v48, 2)

        # Stage 3 (24 -> 12)
        res3 = self.s3_b2(self.s3_c2(F.gelu(self.s3_b1(self.s3_c1(h2)))))
        f12 = pool_fn(F.gelu(res3 + self.s3_sb(self.s3_skip(h2))) * v24, 2)
        v12 = F.max_pool2d(v24, 2)

        # Stage 4 (12 -> 6)
        res4 = self.s4_b2(self.s4_c2(F.gelu(self.s4_b1(self.s4_c1(f12)))))
        f6 = pool_fn(F.gelu(res4 + self.s4_sb(self.s4_skip(f12))) * v12, 2)
        v6 = F.max_pool2d(v12, 2)

        v12_mask = v12 > 0.5
        v6_mask = v6 > 0.5
        r6 = F.adaptive_avg_pool2d(r_2d, (f6.shape[-2], f6.shape[-1]))
        k12 = self.pool_topk
        k6 = max(1, self.pool_topk // 2) if self.pool_topk > 1 else 1
        g_max = self._masked_topk_mean(f6, v6_mask, k6)
        g_avg = (f6 * v6_mask.to(f6.dtype)).sum(dim=(2, 3)) / v6_mask.to(f6.dtype).sum(dim=(2, 3)).clamp_min(1.0)

        parts = []
        if self.use_fine_pool:
            v_f12 = self._masked_topk_mean(f12, v12_mask, k12)
            parts.append(self.proj_fine(v_f12) if self.use_proj else v_f12)
        v_glob = torch.cat([g_max, g_avg], dim=1)
        parts.append(self.proj_glob(v_glob) if self.use_proj else v_glob)
        if self.use_zone_pool:
            if self.zone_mode == "2zone":
                z_in = (r6 < 0.75) & v6_mask
                z_out = (r6 >= 0.75) & v6_mask
                v_in = self._pool_zone(f6, z_in, k6)
                v_out = self._pool_zone(f6, z_out, k6)
                if self.use_proj:
                    parts.extend([self.proj_in(v_in), self.proj_out(v_out)])
                else:
                    parts.extend([v_in, v_out])
            elif self.zone_mode == "soft3":
                sig = self.zone_r_log_sig.exp().clamp(0.05, 1.0).view(3, 1, 1)
                mu = self.zone_r_mu.clamp(0.0, 1.0).view(3, 1, 1)
                r6_2d = r6.squeeze(0)  # (1, 6, 6)
                logits_z = -0.5 * ((r6_2d - mu) / sig) ** 2  # (3, 6, 6)
                w_z = torch.softmax(logits_z, dim=0)  # (3, 6, 6)
                log_w = w_z.clamp_min(1e-4).log().to(f6.dtype)
                v_zs = []
                for j in range(3):
                    wj = w_z[j].view(1, 1, f6.shape[-2], f6.shape[-1]).to(f6.dtype)
                    lwj = log_w[j].view(1, 1, f6.shape[-2], f6.shape[-1])
                    v_max = self._masked_topk_mean(f6 + lwj, v6_mask, k6)
                    if self.zone_stat == "max_avg":
                        wm = wj * v6_mask.to(f6.dtype)
                        v_avg = (f6 * wm).sum(dim=(2, 3)) / wm.sum(dim=(2, 3)).clamp_min(1e-6)
                        v_zs.append(torch.cat([v_max, v_avg], dim=1))
                    else:
                        v_zs.append(v_max)
                if self.use_proj:
                    parts.extend([self.proj_in(v_zs[0]), self.proj_mid(v_zs[1]), self.proj_out(v_zs[2])])
                else:
                    parts.extend(v_zs)
            else:
                z_in = (r6 < 0.45) & v6_mask
                z_mid = (r6 >= 0.45) & (r6 < 0.75) & v6_mask
                z_out = (r6 >= 0.75) & v6_mask
                v_in = self._pool_zone(f6, z_in, k6)
                v_mid = self._pool_zone(f6, z_mid, k6)
                v_out = self._pool_zone(f6, z_out, k6)
                if self.use_proj:
                    parts.extend([self.proj_in(v_in), self.proj_mid(v_mid), self.proj_out(v_out)])
                else:
                    parts.extend([v_in, v_mid, v_out])
        if self.use_attn:
            tok = self.attn_norm(f12.flatten(2).transpose(1, 2))
            vm = v12_mask.flatten(1)
            has_any = vm.any(dim=1, keepdim=True)
            logits = self.attn_q(tok).transpose(1, 2).masked_fill(~vm.unsqueeze(1), -1e4)
            w = torch.softmax(logits.float(), dim=-1).to(tok.dtype)
            val = self.attn_v(tok)
            pooled = (w @ val).reshape(f12.shape[0], -1)
            p_attn = self.proj_attn(pooled)
            attn_out = torch.where(has_any, p_attn, torch.zeros_like(p_attn))
            parts.append(attn_out)

        out = torch.cat(parts, dim=1)
        if return_spatial:
            v12_ret = v12 if self.use_valid_mask else F.max_pool2d(valid, 8)
            return out, f12, v12_ret
        return out


class LearnableGeometricStem(nn.Module):
    """Differentiable domain-specific geometric basis projection for 2D wafer bin maps.

    Input:  x (B, 1, H, W) in [0, 1] where 0=bg, 0.5=normal die, 1.0=defect die.
    Output: z (B, K) geometric factor representation.
    """

    def __init__(
        self,
        img_size: int = 96,
        n_rings: int = 12,
        n_sectors: int = 16,
        n_angles: int = 16,
        n_bins: int = 24,
        stem_mode: str = "1d",
        aniso_scale: bool = False,
        curved_radon: bool = False,
        polar_topo: bool = False,
        polar_r: int = 12,
        polar_t: int = 24,
        polar_hi: bool = False,
        curv_ev: bool = False,
        curv_width: str = "base",
        topo_res: bool = False,
        topo_attn: bool = False,
        use_2d_lines: bool = True,
        topo_s1_stride: int = 1,
        topo_in_mode: str = "6ch",
        topo_zone_pool: bool = True,
        topo_pool_topk: int = 1,
        topo_down_pool: str = "max",
        topo_fine_pool: bool = True,
        topo_use_proj: bool = True,
        topo_valid_mask: bool = True,
        topo_zone_mode: str = "3zone",
        topo_zone_stat: str = "max",
    ):
        super().__init__()
        if stem_mode not in ("1d", "2d", "topo_only"):
            raise ValueError(f"stem_mode must be '1d', '2d', or 'topo_only', got {stem_mode!r}")
        self.img_size = img_size
        self.n_rings = n_rings
        self.n_sectors = n_sectors
        self.n_angles = n_angles
        self.n_bins = n_bins
        self.stem_mode = stem_mode
        self.aniso_scale = bool(aniso_scale)
        self.curved_radon = bool(curved_radon)
        self.polar_topo = bool(polar_topo)
        self.polar_hi = bool(polar_hi)
        self.curv_ev = bool(curv_ev)
        self.curv_width = curv_width
        self.topo_res = bool(topo_res)
        self.topo_attn = bool(topo_attn)
        self.use_2d_lines = bool(use_2d_lines)
        self.topo_s1_stride = int(topo_s1_stride)
        self.topo_in_mode = topo_in_mode
        self.topo_zone_pool = bool(topo_zone_pool)
        self.topo_pool_topk = int(topo_pool_topk)
        self.topo_down_pool = topo_down_pool
        self.topo_fine_pool = bool(topo_fine_pool)
        self.topo_use_proj = bool(topo_use_proj)
        self.topo_valid_mask = bool(topo_valid_mask)
        self.topo_zone_mode = topo_zone_mode
        self.topo_zone_stat = topo_zone_stat
        if self.polar_topo and self.polar_hi:
            self.polar_r = 24 if int(polar_r) == 12 else int(polar_r)
            self.polar_t = 48 if int(polar_t) == 24 else int(polar_t)
        else:
            self.polar_r = int(polar_r)
            self.polar_t = int(polar_t)

        xx, yy, r, theta = self._build_coords(img_size, img_size, torch.device("cpu"))
        self.register_buffer("xx", xx, persistent=False)
        self.register_buffer("yy", yy, persistent=False)
        self.register_buffer("r_map", r, persistent=False)
        self.register_buffer("theta_map", theta, persistent=False)

        names = []
        if stem_mode != "topo_only":
            # 1. Learnable Radial Ring Basis
            self.ring_mu = nn.Parameter(torch.linspace(0.04, 0.96, n_rings))
            self.ring_log_sigma = nn.Parameter(torch.full((n_rings,), math.log(0.08)))

            # 2. Learnable Angular Sector Basis
            self.sec_theta = nn.Parameter(torch.linspace(-math.pi, math.pi, n_sectors + 1)[:-1])
            self.sec_log_kappa = nn.Parameter(torch.full((n_sectors,), math.log(8.0)))

            # 3. Differentiable Radon-like Line Basis
            self.radon_theta = nn.Parameter(torch.linspace(0.0, math.pi, n_angles + 1)[:-1])
            self.bin_mu = nn.Parameter(torch.linspace(-0.95, 0.95, n_bins))
            self.bin_log_sigma = nn.Parameter(torch.full((n_bins,), math.log(0.06)))

            # Build human-readable factor names for interpretability reporting
            for i in range(n_rings):
                names.extend([f"radial_r{i}_mean", f"radial_r{i}_share", f"radial_r{i}_std"])
            names.extend(["global_defect_ratio", "global_log_area"])
            names.extend([
                "ang_mean", "ang_std", "ang_max", "ang_min", "ang_contrast",
                "ang_top1", "ang_top2", "ang_top3", "ang_top4",
                "ang_arc2_max", "ang_arc3_max", "ang_arc4_max", "ang_entropy",
                "ang_fft1", "ang_fft2", "ang_fft3", "ang_fft4",
            ])
            names.extend([
                "radon_p_top1", "radon_p_top2", "radon_p_top3",
                "radon_c_top1", "radon_c_top2", "radon_c_top3",
                "radon_p_std_max", "radon_p_std_mean",
                "radon_c_std_max", "radon_c_std_mean",
                "radon_p_contrast", "radon_c_contrast",
                "radon_p_inner_max", "radon_p_outer_max",
                "radon_c_inner_max", "radon_c_outer_max",
            ])

        if stem_mode == "2d":
            for band in ("inner", "mid", "outer"):
                names.extend([
                    f"polar2d_{band}_avg_max", f"polar2d_{band}_top3",
                    f"polar2d_{band}_avg_std", f"polar2d_{band}_contrast",
                    f"polar2d_{band}_max_max", f"polar2d_{band}_max_std",
                ])
            if self.aniso_scale:
                self.line_k9 = nn.Parameter(_init_line_kernels(8, 9))
                self.line_k15 = nn.Parameter(_init_line_kernels(8, 15))
                for ks in (9, 15):
                    names.extend([
                        f"aniso{ks}_max", f"aniso{ks}_top6", f"aniso{ks}_contrast", f"aniso{ks}_orient_conc",
                        f"aniso{ks}_inner_max", f"aniso{ks}_inner_mean", f"aniso{ks}_outer_max", f"aniso{ks}_outer_mean",
                    ])
            elif self.use_2d_lines:
                self.line_k9 = nn.Parameter(_init_line_kernels(8, 9))
                self.line_k5 = nn.Parameter(_init_line_kernels(8, 5))
                names.extend([
                    "loc9_max", "loc9_top4", "loc9_contrast", "loc9_orient_std",
                    "loc9_inner_max", "loc9_inner_mean", "loc9_outer_max", "loc9_outer_mean",
                    "loc5_max", "loc5_top4", "loc5_contrast", "loc5_orient_std",
                    "loc5_inner_max", "loc5_inner_mean", "loc5_outer_max", "loc5_outer_mean",
                ])

        if self.curved_radon:
            self.radon_kappa = nn.Parameter(torch.tensor([-0.35, 0.0, 0.35]))
            if not hasattr(self, "line_k9"):
                self.register_buffer("zm_k9", _init_line_kernels(8, 9), persistent=False)
            self.register_buffer("strip_k13", _init_strip_kernels(8, 13), persistent=False)
            names.extend([
                "cradon_p_top1", "cradon_p_top2", "cradon_p_top3",
                "cradon_c_top1", "cradon_c_top2", "cradon_c_top3",
                "cradon_p_curve_gain", "cradon_c_curve_gain",
                "cradon_p_std_max", "cradon_c_std_max",
                "cradon_p_contrast", "cradon_c_contrast",
                "strip_max", "strip_top4", "strip_contrast",
                "strip_orient_conc", "strip_inner_max", "strip_outer_max",
            ])

        if self.polar_topo:
            if not hasattr(self, "line_k9") and not hasattr(self, "zm_k9"):
                self.register_buffer("zm_k9", _init_line_kernels(8, 9), persistent=False)
            w_ptopo = self._build_polar_basis(r, theta, self.polar_r, self.polar_t)
            self.register_buffer("w_ptopo", w_ptopo, persistent=False)
            if self.polar_hi:
                self.ptopo_in = nn.Sequential(nn.Conv2d(4, 24, 1, bias=False), nn.BatchNorm2d(24), nn.GELU())
                self.ptopo_dw1 = nn.Conv2d(24, 24, 3, padding=0, groups=24, bias=False)
                self.ptopo_pw1 = nn.Conv2d(24, 24, 1, bias=False)
                self.ptopo_bn1 = nn.BatchNorm2d(24)
                self.ptopo_dw2 = nn.Conv2d(24, 24, 3, padding=0, groups=24, bias=False)
                self.ptopo_pw2 = nn.Conv2d(24, 32, 1, bias=False)
                self.ptopo_bn2 = nn.BatchNorm2d(32)
                self.ptopo_dw2d = nn.Conv2d(32, 32, 3, dilation=(1, 2), padding=0, groups=32, bias=False)
                self.ptopo_pw2d = nn.Conv2d(32, 32, 1, bias=False)
                self.ptopo_bn2d = nn.BatchNorm2d(32)
                self.ptopo_dw3 = nn.Conv2d(32, 32, 3, padding=0, groups=32, bias=False)
                self.ptopo_pw3 = nn.Conv2d(32, 48, 1, bias=False)
                self.ptopo_bn3 = nn.BatchNorm2d(48)
                self.ptopo_head = nn.Conv2d(48, 8, 1, bias=True)
                for band in ("inner", "mid", "outer"):
                    for ci in range(8):
                        names.append(f"ptopo_{band}_ch{ci}_max")
                    names.extend([
                        f"ptopo_{band}_arc3_max", f"ptopo_{band}_rad3_max",
                        f"ptopo_{band}_mean", f"ptopo_{band}_std",
                    ])
            else:
                self.ptopo_in = nn.Sequential(nn.Conv2d(4, 16, 1, bias=False), nn.BatchNorm2d(16), nn.GELU())
                self.ptopo_dw1 = nn.Conv2d(16, 16, 3, padding=0, groups=16, bias=False)
                self.ptopo_pw1 = nn.Conv2d(16, 16, 1, bias=False)
                self.ptopo_bn1 = nn.BatchNorm2d(16)
                self.ptopo_dw2 = nn.Conv2d(16, 16, 3, padding=0, groups=16, bias=False)
                self.ptopo_pw2 = nn.Conv2d(16, 16, 1, bias=False)
                self.ptopo_bn2 = nn.BatchNorm2d(16)
                self.ptopo_head = nn.Conv2d(16, 4, 1, bias=True)
                for band in ("inner", "mid", "outer"):
                    names.extend([
                        f"ptopo_{band}_ch0_max", f"ptopo_{band}_ch1_max",
                        f"ptopo_{band}_ch2_max", f"ptopo_{band}_ch3_max",
                        f"ptopo_{band}_arc3_max", f"ptopo_{band}_rad3_max",
                    ])
            names.extend(["morph_isolated_frac", "morph_core_frac", "anom_spatial_conc", "anom_log_elongation"])

        self.base_dim = len(names)
        if self.curv_ev:
            self.curv_branch = CurvilinearEvidenceBranch(width=curv_width)
            names.extend([f"curv_glob_{i}" for i in range(16)])
            names.extend([f"curv_inner_{i}" for i in range(8)])
            names.extend([f"curv_mid_{i}" for i in range(8)])
            names.extend([f"curv_outer_{i}" for i in range(8)])

        if self.topo_res:
            self.topo_branch = WaferTopoResBranch(
                use_attn=self.topo_attn,
                s1_stride=self.topo_s1_stride,
                in_mode=self.topo_in_mode,
                use_zone_pool=self.topo_zone_pool,
                pool_topk=self.topo_pool_topk,
                down_pool=self.topo_down_pool,
                use_fine_pool=self.topo_fine_pool,
                use_proj=self.topo_use_proj,
                use_valid_mask=self.topo_valid_mask,
                zone_mode=self.topo_zone_mode,
                zone_stat=self.topo_zone_stat,
            )
            if self.topo_fine_pool:
                n_fine = 12 if self.topo_use_proj else 56
                names.extend([f"topo_fine_{i}" for i in range(n_fine)])
            n_glob = 18 if self.topo_use_proj else 144
            names.extend([f"topo_glob_{i}" for i in range(n_glob)])
            if self.topo_zone_pool:
                z_raw = 144 if self.topo_zone_stat == "max_avg" else 72
                if self.topo_zone_mode == "2zone":
                    n_z = 9 if self.topo_use_proj else z_raw
                    names.extend([f"topo_inner_{i}" for i in range(n_z)])
                    names.extend([f"topo_outer_{i}" for i in range(n_z)])
                else:
                    n_z = 6 if self.topo_use_proj else z_raw
                    names.extend([f"topo_inner_{i}" for i in range(n_z)])
                    names.extend([f"topo_mid_{i}" for i in range(n_z)])
                    names.extend([f"topo_outer_{i}" for i in range(n_z)])
            if self.topo_attn:
                names.extend([f"topo_attn_{i}" for i in range(16)])

        self.factor_names = names
        self.out_dim = len(names)
        if 0 < self.base_dim < self.out_dim:
            self.group_slices = [(0, self.base_dim), (self.base_dim, self.out_dim)]
        else:
            self.group_slices = [(0, self.out_dim)]

    @staticmethod
    def _build_coords(h: int, w: int, device: torch.device):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device),
            torch.linspace(-1.0, 1.0, w, device=device),
            indexing="ij",
        )
        r = torch.sqrt(xx * xx + yy * yy)
        theta = torch.atan2(yy, xx)
        return xx.reshape(-1), yy.reshape(-1), r.reshape(-1), theta.reshape(-1)

    @staticmethod
    def _build_polar_basis(r_flat: torch.Tensor, th_flat: torch.Tensor, n_r: int, n_t: int) -> torch.Tensor:
        r_mu = torch.linspace(0.04, 0.96, n_r, device=r_flat.device)
        r_sig = max(0.06, 0.95 / max(n_r, 1))
        w_r = torch.exp(-0.5 * ((r_flat.unsqueeze(0) - r_mu.unsqueeze(1)) / r_sig) ** 2)
        t_mu = torch.linspace(-math.pi, math.pi, n_t + 1, device=th_flat.device)[:-1]
        kappa = max(8.0, 0.75 * n_t)
        w_t = torch.exp(kappa * (torch.cos(th_flat.unsqueeze(0) - t_mu.unsqueeze(1)) - 1.0))
        return (w_r.unsqueeze(1) * w_t.unsqueeze(0)).reshape(n_r * n_t, -1)

    @staticmethod
    def _polar_pad(t: torch.Tensor, pad_r: int = 1, pad_t: int = 1) -> torch.Tensor:
        t_c = torch.cat([t[..., -pad_t:], t, t[..., :pad_t]], dim=-1) if pad_t > 0 else t
        return F.pad(t_c, (0, 0, pad_r, pad_r), mode="constant", value=0.0) if pad_r > 0 else t_c

    def _zero_mean_k9(self, dtype: torch.dtype) -> torch.Tensor:
        if hasattr(self, "line_k9"):
            k = self.line_k9
            return (k - k.mean(dim=(-2, -1), keepdim=True)).to(dtype)
        return self.zm_k9.to(dtype)

    def _get_coords(self, h: int, w: int, device: torch.device, dtype: torch.dtype):
        if h == self.img_size and w == self.img_size:
            return (
                self.xx.to(device=device, dtype=dtype),
                self.yy.to(device=device, dtype=dtype),
                self.r_map.to(device=device, dtype=dtype),
                self.theta_map.to(device=device, dtype=dtype),
            )
        xx, yy, r, theta = self._build_coords(h, w, device)
        return xx.to(dtype), yy.to(dtype), r.to(dtype), theta.to(dtype)

    def forward(self, x: torch.Tensor, return_spatial: bool = False):
        if self.stem_mode == "topo_only":
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                x_f = x.float()
                b, _, h, w = x_f.shape
                valid = (x_f > 0.25).float()
                defect = (x_f > 0.75).float()
                glob_ratio = defect.flatten(1).sum(dim=1, keepdim=True) / valid.flatten(1).sum(dim=1, keepdim=True).clamp_min(1.0)
                anom_cache = (defect - glob_ratio.view(b, 1, 1, 1)) * valid
                _, _, r_map, _ = self._get_coords(h, w, x_f.device, x_f.dtype)
            if return_spatial:
                topo_vec, f12_out, v12_out = self.topo_branch(
                    defect, valid, anom_cache, r_map.view(1, 1, h, w), return_spatial=True
                )
                return topo_vec.float().to(x.dtype), f12_out, v12_out
            topo_vec = self.topo_branch(defect, valid, anom_cache, r_map.view(1, 1, h, w))
            return topo_vec.float().to(x.dtype)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            b, _, h, w = x_f.shape
            valid = (x_f > 0.25).float()
            defect = (x_f > 0.75).float()
            v_flat = valid.view(b, -1)
            d_flat = defect.view(b, -1)
            vd_flat = torch.cat([v_flat, d_flat], dim=0)
            xx, yy, r_map, th_map = self._get_coords(h, w, x_f.device, x_f.dtype)

            # --- Stage 1A: Learnable Radial Ring Basis ---
            r_sig = self.ring_log_sigma.exp().clamp(min=0.02, max=0.5).unsqueeze(1)
            w_r = torch.exp(-0.5 * ((r_map.unsqueeze(0) - self.ring_mu.unsqueeze(1)) / r_sig) ** 2)
            den_r_raw, num_r = (vd_flat @ w_r.t()).chunk(2, dim=0)
            den_r = den_r_raw.clamp_min(1e-6)
            ring_mean = num_r / den_r
            ring_share = num_r / d_flat.sum(dim=1, keepdim=True).clamp_min(1.0)
            ring_std = torch.sqrt((ring_mean * (1.0 - ring_mean)).clamp_min(0.0) + 1e-6)
            radial_feats = torch.stack([ring_mean, ring_share, ring_std], dim=-1).reshape(b, -1)
            glob_ratio = d_flat.sum(dim=1, keepdim=True) / v_flat.sum(dim=1, keepdim=True).clamp_min(1.0)
            glob_area = torch.log1p(v_flat.sum(dim=1, keepdim=True)) * 0.1

            # --- Stage 1B: Learnable Angular Sector Basis ---
            kappa = self.sec_log_kappa.exp().clamp(min=1.0, max=64.0).unsqueeze(1)
            w_sec = torch.exp(kappa * (torch.cos(th_map.unsqueeze(0) - self.sec_theta.unsqueeze(1)) - 1.0))
            den_sec_raw, num_sec = (vd_flat @ w_sec.t()).chunk(2, dim=0)
            s = num_sec / den_sec_raw.clamp_min(1e-6)  # (B, n_sectors)

            s_mean = s.mean(dim=1, keepdim=True)
            s_std = _safe_std(s, dim=1, keepdim=True)
            s_max = s.max(dim=1, keepdim=True).values
            s_min = s.min(dim=1, keepdim=True).values
            s_top4 = torch.topk(s, k=min(4, self.n_sectors), dim=1).values
            arc2 = (0.5 * (s + torch.roll(s, -1, dims=1))).max(dim=1, keepdim=True).values
            arc3 = ((s + torch.roll(s, -1, dims=1) + torch.roll(s, -2, dims=1)) / 3.0).max(dim=1, keepdim=True).values
            arc4 = ((s + torch.roll(s, -1, dims=1) + torch.roll(s, -2, dims=1) + torch.roll(s, -3, dims=1)) / 4.0).max(dim=1, keepdim=True).values
            p_s = s / (s.sum(dim=1, keepdim=True) + 1e-6)
            ang_ent = -(p_s * (p_s + 1e-8).log()).sum(dim=1, keepdim=True) / math.log(self.n_sectors)
            fft_mag = torch.fft.rfft(s.float(), dim=1)[:, 1:5].abs() / self.n_sectors

            # --- Stage 1C: Differentiable Radon-like Line Basis ---
            cos_t = torch.cos(self.radon_theta).unsqueeze(1)
            sin_t = torch.sin(self.radon_theta).unsqueeze(1)
            proj = cos_t * xx.unsqueeze(0) + sin_t * yy.unsqueeze(0)  # (A, HW)
            b_sig = self.bin_log_sigma.exp().clamp(min=0.02, max=0.5).view(1, self.n_bins, 1)
            w_line = torch.exp(
                -0.5 * ((proj.unsqueeze(1) - self.bin_mu.view(1, self.n_bins, 1)) / b_sig) ** 2
            ).reshape(self.n_angles * self.n_bins, -1)
            cnt_v, cnt_d = (vd_flat @ w_line.t()).view(2 * b, self.n_angles, self.n_bins).chunk(2, dim=0)
            p_line = cnt_d / cnt_v.clamp_min(1.0)
            c_line = cnt_d / float(max(h, w))

            p_top3 = torch.topk(p_line.flatten(1), k=3, dim=1).values
            c_top3 = torch.topk(c_line.flatten(1), k=3, dim=1).values
            p_ang_std = _safe_std(p_line, dim=2)
            c_ang_std = _safe_std(c_line, dim=2)
            p_cont = p_top3[:, :1] - p_line.mean(dim=(1, 2), keepdim=False).unsqueeze(1)
            c_cont = c_top3[:, :1] - c_line.mean(dim=(1, 2), keepdim=False).unsqueeze(1)

            inner_mask = (self.bin_mu.abs() < 0.5).view(1, 1, self.n_bins)
            p_in = p_line.masked_fill(~inner_mask, 0.0).amax(dim=(1, 2), keepdim=False).unsqueeze(1)
            p_out = p_line.masked_fill(inner_mask, 0.0).amax(dim=(1, 2), keepdim=False).unsqueeze(1)
            c_in = c_line.masked_fill(~inner_mask, 0.0).amax(dim=(1, 2), keepdim=False).unsqueeze(1)
            c_out = c_line.masked_fill(inner_mask, 0.0).amax(dim=(1, 2), keepdim=False).unsqueeze(1)

            feats = [
                radial_feats, glob_ratio, glob_area,
                s_mean, s_std, s_max, s_min, s_max - s_mean,
                s_top4, arc2, arc3, arc4, ang_ent, fft_mag,
                p_top3, c_top3,
                p_ang_std.max(dim=1, keepdim=True).values, p_ang_std.mean(dim=1, keepdim=True),
                c_ang_std.max(dim=1, keepdim=True).values, c_ang_std.mean(dim=1, keepdim=True),
                p_cont, c_cont, p_in, p_out, c_in, c_out,
            ]

            anom_cache = None
            aniso9_cache = None
            if self.stem_mode == "2d":
                extras2d, anom_cache, aniso9_cache = self._forward_2d_extras(
                    x_f, defect, valid, v_flat, d_flat, w_r, w_sec, r_map, glob_ratio, h, w
                )
                feats.extend(extras2d)

            if self.curved_radon or self.polar_topo or self.curv_ev or self.topo_res:
                if anom_cache is None:
                    anom_cache = (defect - glob_ratio.view(b, 1, 1, 1)) * valid
                if (self.curved_radon or self.polar_topo) and aniso9_cache is None:
                    resp9 = F.conv2d(anom_cache, self._zero_mean_k9(x_f.dtype), padding=4) * valid
                    aniso9_cache = (resp9.amax(dim=1, keepdim=True) - resp9.mean(dim=1, keepdim=True)) * valid

            if self.curved_radon:
                feats.extend(self._forward_curved_radon(
                    x_f, xx, yy, r_map, v_flat, d_flat, b_sig, anom_cache, valid, h, w
                ))

        if self.polar_topo:
            feats.extend(self._forward_polar_topo(
                defect, valid, v_flat, d_flat, xx, yy, r_map, th_map, glob_ratio, anom_cache, aniso9_cache, h, w
            ))

        if self.curv_ev:
            feats.append(self.curv_branch(defect, valid, anom_cache, r_map.view(1, 1, h, w)))

        f12_out, v12_out = None, None
        if self.topo_res:
            if return_spatial:
                topo_vec, f12_out, v12_out = self.topo_branch(
                    defect, valid, anom_cache, r_map.view(1, 1, h, w), return_spatial=True
                )
                feats.append(topo_vec)
            else:
                feats.append(self.topo_branch(defect, valid, anom_cache, r_map.view(1, 1, h, w)))

        z_cat = torch.cat([f.float() for f in feats], dim=1).to(x.dtype)
        if return_spatial:
            return z_cat, f12_out, v12_out
        return z_cat

    def _forward_curved_radon(self, x_f, xx, yy, r_map, v_flat, d_flat, b_sig, anom, valid, h, w):
        b = x_f.shape[0]
        cos_t = torch.cos(self.radon_theta).unsqueeze(1)
        sin_t = torch.sin(self.radon_theta).unsqueeze(1)
        u_lin = cos_t * xx.unsqueeze(0) + sin_t * yy.unsqueeze(0)
        v_orth = -sin_t * xx.unsqueeze(0) + cos_t * yy.unsqueeze(0)
        v_orth_sq = v_orth * v_orth
        vd_flat = torch.cat([v_flat, d_flat], dim=0)
        p_list, c_list = [], []
        for idx in range(self.radon_kappa.shape[0]):
            proj_c = u_lin + self.radon_kappa[idx] * v_orth_sq
            w_c = torch.exp(
                -0.5 * ((proj_c.unsqueeze(1) - self.bin_mu.view(1, self.n_bins, 1)) / b_sig) ** 2
            ).reshape(self.n_angles * self.n_bins, -1)
            cnt_vc, cnt_dc = (vd_flat @ w_c.t()).view(2 * b, self.n_angles, self.n_bins).chunk(2, dim=0)
            p_list.append(cnt_dc / cnt_vc.clamp_min(1.0))
            c_list.append(cnt_dc / float(max(h, w)))
        p_all = torch.stack(p_list, dim=1)
        c_all = torch.stack(c_list, dim=1)
        cp_top3 = torch.topk(p_all.flatten(1), k=3, dim=1).values
        cc_top3 = torch.topk(c_all.flatten(1), k=3, dim=1).values
        p_gain = p_all[:, [0, 2]].amax(dim=(1, 2, 3)).unsqueeze(1) - p_all[:, 1].amax(dim=(1, 2)).unsqueeze(1)
        c_gain = c_all[:, [0, 2]].amax(dim=(1, 2, 3)).unsqueeze(1) - c_all[:, 1].amax(dim=(1, 2)).unsqueeze(1)
        cp_std_max = _safe_std(p_all, dim=3).amax(dim=(1, 2)).unsqueeze(1)
        cc_std_max = _safe_std(c_all, dim=3).amax(dim=(1, 2)).unsqueeze(1)
        cp_cont = cp_top3[:, :1] - p_all.mean(dim=(1, 2, 3)).unsqueeze(1)
        cc_cont = cc_top3[:, :1] - c_all.mean(dim=(1, 2, 3)).unsqueeze(1)

        resp_pos = F.relu(F.conv2d(anom, self._zero_mean_k9(x_f.dtype), padding=4) * valid)
        strip = F.conv2d(resp_pos, self.strip_k13.to(x_f.dtype), padding=6, groups=8) * valid
        s_flat = strip.flatten(1)
        s_max = s_flat.max(dim=1, keepdim=True).values
        s_mean = s_flat.mean(dim=1, keepdim=True)
        s_top4 = torch.topk(F.adaptive_max_pool2d(strip, 6).flatten(1), k=4, dim=1).values.mean(dim=1, keepdim=True)
        s_orient = strip.amax(dim=(2, 3))
        s_oconc = s_orient.max(dim=1, keepdim=True).values - s_orient.mean(dim=1, keepdim=True)
        if not self.aniso_scale and not self.use_2d_lines:
            return extras, None, None

        r_2d = r_map.view(1, 1, h, w)
        in_z = ((r_2d < 0.65) & (valid > 0.5)).float()
        out_z = ((r_2d >= 0.65) & (valid > 0.5)).float()
        s_in = (strip * in_z).amax(dim=(1, 2, 3)).unsqueeze(1)
        s_out = (strip * out_z).amax(dim=(1, 2, 3)).unsqueeze(1)
        return [
            cp_top3, cc_top3, p_gain, c_gain, cp_std_max, cc_std_max, cp_cont, cc_cont,
            s_max, s_top4, s_max - s_mean, s_oconc, s_in, s_out,
        ]

    def _forward_polar_topo(self, defect, valid, v_flat, d_flat, xx, yy, r_map, th_map, glob_ratio, anom, aniso9, h, w):
        b = defect.shape[0]
        if h == self.img_size and w == self.img_size:
            w_pt = self.w_ptopo.to(device=defect.device, dtype=defect.dtype)
        else:
            w_pt = self._build_polar_basis(r_map, th_map, self.polar_r, self.polar_t).to(defect.dtype)
        conn5_ex = F.relu(F.avg_pool2d(anom, 5, stride=1, padding=2)) * defect
        pt_all = (torch.cat([v_flat, d_flat, aniso9.reshape(b, -1), conn5_ex.reshape(b, -1)], dim=0) @ w_pt.t()).float()
        den_pt_raw, num_d, num_aniso, num_conn = pt_all.chunk(4, dim=0)
        den_pt = den_pt_raw.clamp_min(1e-6)
        p_d = (num_d / den_pt).view(b, self.polar_r, self.polar_t)
        p_anom = F.relu(p_d - glob_ratio.view(b, 1, 1))
        p_aniso = (num_aniso / den_pt).view(b, self.polar_r, self.polar_t)
        p_conn = (num_conn / den_pt).view(b, self.polar_r, self.polar_t)
        p_in = torch.stack([p_d, p_anom, p_aniso, p_conn], dim=1)

        h0 = self.ptopo_in(p_in)
        if self.polar_hi:
            h1 = h0 + F.gelu(self.ptopo_bn1(self.ptopo_pw1(self.ptopo_dw1(self._polar_pad(h0, 1, 1)))))
            h1 = F.max_pool2d(h1, kernel_size=2)
            s2 = F.gelu(self.ptopo_bn2(self.ptopo_pw2(self.ptopo_dw2(self._polar_pad(h1, 1, 1)))))
            s2 = s2 + F.gelu(self.ptopo_bn2d(self.ptopo_pw2d(self.ptopo_dw2d(self._polar_pad(s2, 1, 2)))))
            s3 = F.gelu(self.ptopo_bn3(self.ptopo_pw3(self.ptopo_dw3(self._polar_pad(s2, 1, 1)))))
            topo = F.gelu(self.ptopo_head(s3))
        else:
            h1 = h0 + F.gelu(self.ptopo_bn1(self.ptopo_pw1(self.ptopo_dw1(self._polar_pad(h0)))))
            h2 = h1 + F.gelu(self.ptopo_bn2(self.ptopo_pw2(self.ptopo_dw2(self._polar_pad(h1)))))
            topo = F.gelu(self.ptopo_head(h2))

        topo = topo.float()
        topo_c = torch.cat([topo[..., -1:], topo, topo[..., :1]], dim=-1)
        arc3 = F.avg_pool2d(topo_c, kernel_size=(1, 3), stride=1)
        rad3 = F.avg_pool2d(F.pad(topo, (0, 0, 1, 1), mode="constant", value=0.0), kernel_size=(3, 1), stride=1)

        n_r_out = topo.shape[2]
        band_sz = max(n_r_out // 3, 1)
        bands = [(0, band_sz), (band_sz, 2 * band_sz), (2 * band_sz, n_r_out)]
        feats = []
        for s0, s1 in bands:
            band_t = topo[:, :, s0:s1, :]
            feats.append(band_t.amax(dim=(2, 3)))
            feats.append(arc3[:, :, s0:s1, :].amax(dim=(1, 2, 3)).unsqueeze(1))
            feats.append(rad3[:, :, s0:s1, :].amax(dim=(1, 2, 3)).unsqueeze(1))
            if self.polar_hi:
                feats.append(band_t.mean(dim=(1, 2, 3)).unsqueeze(1))
                feats.append(_safe_std(band_t.flatten(1), dim=1, keepdim=True))

        with torch.amp.autocast(device_type=defect.device.type, enabled=False):
            d_sum = d_flat.sum(dim=1, keepdim=True).clamp_min(1.0)
            n5 = F.avg_pool2d(defect, 5, stride=1, padding=2) * 25.0 - defect
            iso_frac = ((defect > 0.5) & (n5 < 3.5)).float().flatten(1).sum(dim=1, keepdim=True) / d_sum
            core_frac = ((defect > 0.5) & (F.avg_pool2d(anom, 7, stride=1, padding=3) > 0.20)).float().flatten(1).sum(dim=1, keepdim=True) / d_sum

            ap = (F.relu(anom) * defect).flatten(1)
            ap_norm = ap / ap.sum(dim=1, keepdim=True).clamp_min(1e-6)
            spatial_conc = (ap_norm * ap_norm).sum(dim=1, keepdim=True) * v_flat.sum(dim=1, keepdim=True).clamp_min(1.0) * 0.01

            mx = (ap_norm * xx.unsqueeze(0)).sum(dim=1, keepdim=True)
            my = (ap_norm * yy.unsqueeze(0)).sum(dim=1, keepdim=True)
            dx = xx.unsqueeze(0) - mx
            dy = yy.unsqueeze(0) - my
            cxx = (ap_norm * dx * dx).sum(dim=1, keepdim=True)
            cyy = (ap_norm * dy * dy).sum(dim=1, keepdim=True)
            cxy = (ap_norm * dx * dy).sum(dim=1, keepdim=True)
            tr = cxx + cyy
            disc = torch.sqrt(((cxx - cyy) ** 2 + 4.0 * cxy * cxy).clamp_min(1e-12))
            lam1 = 0.5 * (tr + disc)
            lam2 = 0.5 * (tr - disc)
            elong = torch.log1p(((lam1 - lam2) / lam2.clamp_min(1e-4)).clamp(min=0.0, max=100.0))
        feats.extend([iso_frac, core_frac, spatial_conc, elong])
        return feats

    def _forward_2d_extras(self, x_f, defect, valid, v_flat, d_flat, w_r, w_sec, r_map, glob_ratio, h, w):
        b = defect.shape[0]
        w_2d = (w_r.unsqueeze(1) * w_sec.unsqueeze(0)).reshape(self.n_rings * self.n_sectors, -1)
        den_2d_raw, num_2d = (torch.cat([v_flat, d_flat], dim=0) @ w_2d.t()).chunk(2, dim=0)
        den_2d = den_2d_raw.clamp_min(1e-6)
        pmap = (num_2d / den_2d).view(b, 1, self.n_rings, self.n_sectors)

        # Circular padding along theta, zero padding along R
        pmap_c = torch.cat([pmap[..., -1:], pmap, pmap[..., :1]], dim=-1)
        pmap_p = F.pad(pmap_c, (0, 0, 1, 1), mode="constant", value=0.0)
        loc_avg = F.avg_pool2d(pmap_p, kernel_size=3, stride=1).squeeze(1)
        loc_max = F.max_pool2d(pmap_p, kernel_size=3, stride=1).squeeze(1)

        band_sz = max(self.n_rings // 3, 1)
        bands = [
            (0, band_sz),
            (band_sz, 2 * band_sz),
            (2 * band_sz, self.n_rings),
        ]
        extras = []
        for s0, s1 in bands:
            a_sub = loc_avg[:, s0:s1, :].reshape(b, -1)
            m_sub = loc_max[:, s0:s1, :].reshape(b, -1)
            a_max = a_sub.max(dim=1, keepdim=True).values
            a_mean = a_sub.mean(dim=1, keepdim=True)
            a_top3 = torch.topk(a_sub, k=min(3, a_sub.shape[1]), dim=1).values.mean(dim=1, keepdim=True)
            a_std = _safe_std(a_sub, dim=1, keepdim=True)
            extras.extend([
                a_max, a_top3, a_std, a_max - a_mean,
                m_sub.max(dim=1, keepdim=True).values,
                _safe_std(m_sub, dim=1, keepdim=True),
            ])

        if not self.aniso_scale and not self.use_2d_lines:
            return extras, None, None

        r_2d = r_map.view(1, 1, h, w)
        in_z = ((r_2d < 0.65) & (valid > 0.5)).float()
        out_z = ((r_2d >= 0.65) & (valid > 0.5)).float()

        if self.aniso_scale:
            anom = (defect - glob_ratio.view(b, 1, 1, 1)) * valid
            s_hat = _estimate_die_scale(x_f)
            w1 = (2.0 - s_hat).clamp(0.0, 1.0)
            w2 = (1.0 - (s_hat - 2.0).abs()).clamp(0.0, 1.0)
            w3 = (s_hat - 2.0).clamp(0.0, 1.0)
            aniso9_out = None
            for ks, param in ((9, self.line_k9), (15, self.line_k15)):
                k_zm = (param - param.mean(dim=(-2, -1), keepdim=True)).to(x_f.dtype)
                half = ks // 2
                anisos, resps = [], []
                for d_rate in (1, 2, 3):
                    r_d = F.conv2d(anom, k_zm, padding=half * d_rate, dilation=d_rate) * valid
                    a_d = (r_d.amax(dim=1, keepdim=True) - r_d.mean(dim=1, keepdim=True)) * valid
                    resps.append(r_d)
                    anisos.append(a_d)
                aniso_b = w1 * anisos[0] + w2 * anisos[1] + w3 * anisos[2]
                resp_b = w1 * resps[0] + w2 * resps[1] + w3 * resps[2]
                if ks == 9:
                    aniso9_out = aniso_b
                a_flat = aniso_b.flatten(1)
                r_max = a_flat.max(dim=1, keepdim=True).values
                r_mean = a_flat.mean(dim=1, keepdim=True)
                pool_top = F.adaptive_max_pool2d(aniso_b, 6).flatten(1)
                r_top6 = torch.topk(pool_top, k=6, dim=1).values.mean(dim=1, keepdim=True)
                o_peaks = resp_b.amax(dim=(2, 3))
                o_conc = o_peaks.max(dim=1, keepdim=True).values - o_peaks.mean(dim=1, keepdim=True)
                in_r = (aniso_b * in_z).amax(dim=(1, 2, 3)).unsqueeze(1)
                in_m = ((aniso_b * in_z).sum(dim=(1, 2, 3)) / in_z.sum(dim=(1, 2, 3)).clamp_min(1.0)).unsqueeze(1)
                out_r = (aniso_b * out_z).amax(dim=(1, 2, 3)).unsqueeze(1)
                out_m = ((aniso_b * out_z).sum(dim=(1, 2, 3)) / out_z.sum(dim=(1, 2, 3)).clamp_min(1.0)).unsqueeze(1)
                extras.extend([r_max, r_top6, r_max - r_mean, o_conc, in_r, in_m, out_r, out_m])
            return extras, anom, aniso9_out

        d_clean = defect * valid
        in_z_sum = in_z.sum(dim=(2, 3))
        out_z_sum = out_z.sum(dim=(2, 3))
        for kernels, pad in ((self.line_k9, 4), (self.line_k5, 2)):
            resp = F.conv2d(d_clean, kernels, padding=pad) * valid
            resp_cmax = resp.amax(dim=1, keepdim=True)
            resp_csum = resp.sum(dim=1, keepdim=True)
            r_max = resp_cmax.amax(dim=(2, 3))
            r_mean = resp_csum.mean(dim=(2, 3)) / float(resp.shape[1])
            if h % 6 == 0 and w % 6 == 0:
                pool_top = F.max_pool2d(resp, kernel_size=(h // 6, w // 6), stride=(h // 6, w // 6)).flatten(1)
            else:
                pool_top = F.adaptive_max_pool2d(resp, 6).flatten(1)
            r_top4 = torch.topk(pool_top, k=4, dim=1).values.mean(dim=1, keepdim=True)
            o_std = _safe_std(resp.amax(dim=(2, 3)), dim=1, keepdim=True)
            in_r = (resp_cmax * in_z).amax(dim=(2, 3))
            in_m = (resp_csum * in_z).sum(dim=(2, 3)) / (in_z_sum * resp.shape[1]).clamp_min(1.0)
            out_r = (resp_cmax * out_z).amax(dim=(2, 3))
            out_m = (resp_csum * out_z).sum(dim=(2, 3)) / (out_z_sum * resp.shape[1]).clamp_min(1.0)
            extras.extend([r_max, r_top4, r_max - r_mean, o_std, in_r, in_m, out_r, out_m])

        return extras, None, None


class SensitivityGatedBlock(nn.Module):
    """Residual SwiGLU (or plain GELU MLP) factor interaction block."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1, gated: bool = True):
        super().__init__()
        self.gated = gated
        self.norm = nn.LayerNorm(dim)
        if gated:
            self.fc_in = nn.Linear(dim, hidden_dim * 2)
        else:
            self.fc_in = nn.Linear(dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.gated:
            a, b = self.fc_in(h).chunk(2, dim=-1)
            h = F.silu(a) * b
        else:
            h = F.gelu(self.fc_in(h))
        return x + self.fc_out(self.drop(h))


class HierarchicalWaferHead(nn.Module):
    """Exact factorized 4-Root -> Within-Root Criterion classification head.

    Roots:
      0 (Clean):               [8: none]
      1 (Radial-Symmetric):    [0: Center, 1: Donut, 3: Edge-Ring]
      2 (Localized-Irregular): [2: Edge-Loc, 4: Loc, 6: Scratch]
      3 (Global-Diffuse):      [5: Random, 7: Near-full]
    """

    ROOT_GROUPS = ((8,), (0, 1, 3), (2, 4, 6), (5, 7))
    CLASS_TO_ROOT = (1, 1, 2, 1, 2, 3, 2, 3, 0)
    CLASS_TO_LOCAL = (0, 1, 0, 2, 1, 0, 2, 1, 0)

    def __init__(self, in_dim: int, hidden: int = 48, dropout: float = 0.1):
        super().__init__()
        self.root_head = nn.Linear(in_dim, 4)
        self.fine_radial = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 3)
        )
        self.fine_local = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 3)
        )
        self.fine_global = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2)
        )
        self.register_buffer("class_to_root", torch.tensor(self.CLASS_TO_ROOT, dtype=torch.long), persistent=False)
        self.register_buffer("class_to_local", torch.tensor(self.CLASS_TO_LOCAL, dtype=torch.long), persistent=False)

    def forward_parts(self, h: torch.Tensor):
        hf = h.float()
        log_p_root = F.log_softmax(self.root_head(hf).float(), dim=-1)
        log_p_rad = F.log_softmax(self.fine_radial(hf).float(), dim=-1)
        log_p_loc = F.log_softmax(self.fine_local(hf).float(), dim=-1)
        log_p_glb = F.log_softmax(self.fine_global(hf).float(), dim=-1)
        cols = [None] * 9
        cols[8] = log_p_root[:, 0]
        for li, ci in enumerate((0, 1, 3)):
            cols[ci] = log_p_root[:, 1] + log_p_rad[:, li]
        for li, ci in enumerate((2, 4, 6)):
            cols[ci] = log_p_root[:, 2] + log_p_loc[:, li]
        for li, ci in enumerate((5, 7)):
            cols[ci] = log_p_root[:, 3] + log_p_glb[:, li]
        log_p_joint = torch.stack(cols, dim=-1)
        return log_p_joint, log_p_root, (log_p_rad, log_p_loc, log_p_glb)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        log_p_joint, _, _ = self.forward_parts(h)
        return log_p_joint

    def hierarchical_loss(
        self, h: torch.Tensor, y: torch.Tensor, within_weight: float = 0.5, label_smoothing: float = 0.0
    ):
        log_p_joint, _, fine_logs = self.forward_parts(h)
        if label_smoothing > 0.0:
            nll = F.cross_entropy(log_p_joint, y, label_smoothing=label_smoothing)
        else:
            nll = F.nll_loss(log_p_joint, y)
        roots = self.class_to_root[y]
        locals_y = self.class_to_local[y]
        within_terms = []
        for r_idx, lp_sub in zip((1, 2, 3), fine_logs):
            m = roots == r_idx
            if m.any():
                within_terms.append(F.nll_loss(lp_sub[m], locals_y[m]))
        if within_terms and within_weight > 0.0:
            loss = nll + within_weight * torch.stack(within_terms).mean()
        else:
            loss = nll
        return loss, log_p_joint


class SPWNet(nn.Module):
    """Sensitivity-Guided Projection Wafer Network."""

    def __init__(
        self,
        num_classes: int = 9,
        img_size: int = 96,
        stem_mode: str = "1d",
        hidden_dim: int = 128,
        n_blocks: int = 3,
        use_gate: bool = True,
        dropout: float = 0.1,
        norm_mode: str = "ln",
        aniso_scale: bool = False,
        curved_radon: bool = False,
        polar_topo: bool = False,
        polar_r: int = 12,
        polar_t: int = 24,
        polar_hi: bool = False,
        curv_ev: bool = False,
        curv_width: str = "base",
        topo_res: bool = False,
        topo_attn: bool = False,
        use_2d_lines: bool = True,
        topo_s1_stride: int = 1,
        topo_in_mode: str = "6ch",
        topo_zone_pool: bool = True,
        topo_pool_topk: int = 1,
        topo_down_pool: str = "max",
        topo_fine_pool: bool = True,
        topo_use_proj: bool = True,
        topo_valid_mask: bool = True,
        topo_zone_mode: str = "3zone",
        topo_zone_stat: str = "max",
        group_ln: bool = False,
        specialist_prune: bool = False,
        hier_head: bool = False,
        hier_hidden: int = 48,
    ):
        super().__init__()
        if norm_mode not in ("ln", "bn"):
            raise ValueError(f"norm_mode must be 'ln' or 'bn', got {norm_mode!r}")
        self.num_classes = num_classes
        self.use_gate = use_gate
        self.norm_mode = norm_mode
        self.group_ln = bool(group_ln)
        self.specialist_prune = bool(specialist_prune)
        self.topo_attn = bool(topo_attn)
        self.hier_head = bool(hier_head)
        self.stem = LearnableGeometricStem(
            img_size=img_size,
            stem_mode=stem_mode,
            aniso_scale=aniso_scale,
            curved_radon=curved_radon,
            polar_topo=polar_topo,
            polar_r=polar_r,
            polar_t=polar_t,
            polar_hi=polar_hi,
            curv_ev=curv_ev,
            curv_width=curv_width,
            topo_res=topo_res,
            topo_attn=self.topo_attn,
            use_2d_lines=use_2d_lines,
            topo_s1_stride=topo_s1_stride,
            topo_in_mode=topo_in_mode,
            topo_zone_pool=topo_zone_pool,
            topo_pool_topk=topo_pool_topk,
            topo_down_pool=topo_down_pool,
            topo_fine_pool=topo_fine_pool,
            topo_use_proj=topo_use_proj,
            topo_valid_mask=topo_valid_mask,
            topo_zone_mode=topo_zone_mode,
            topo_zone_stat=topo_zone_stat,
        )
        k = self.stem.out_dim
        self.in_dim = k
        if self.group_ln and len(self.stem.group_slices) > 1:
            self.group_norms = nn.ModuleList([nn.LayerNorm(e - s) for s, e in self.stem.group_slices])
            self.in_norm = nn.Identity()
        else:
            self.group_norms = None
            self.in_norm = nn.BatchNorm1d(k) if norm_mode == "bn" else nn.LayerNorm(k)

        self.register_buffer("prune_mask", torch.ones(k))
        self.register_buffer("class_sens_ema", torch.ones(num_classes, k))
        self.register_buffer("sensitivity_ema", torch.ones(k))

        if use_gate:
            self.sens_gate = nn.Sequential(
                nn.Linear(k, k),
                nn.SiLU(),
                nn.Linear(k, k),
            )
        else:
            self.sens_gate = None

        if self.specialist_prune:
            self.class_factor_gate = nn.Parameter(torch.zeros(num_classes, k))
            self.class_factor_weight = nn.Parameter(torch.zeros(num_classes, k))
        else:
            self.class_factor_gate = None
            self.class_factor_weight = None

        self.blocks = nn.ModuleList([
            SensitivityGatedBlock(k, hidden_dim, dropout=dropout, gated=use_gate)
            for _ in range(n_blocks)
        ])
        self.head_norm = nn.LayerNorm(k)
        if self.hier_head:
            self.head = HierarchicalWaferHead(k, hidden=hier_hidden, dropout=dropout)
        else:
            self.head = nn.Linear(k, num_classes)

    def _normalized_class_sensitivity(self) -> torch.Tensor:
        row_mean = self.class_sens_ema.mean(dim=1, keepdim=True).clamp_min(1e-8)
        return self.class_sens_ema / row_mean

    def _process_stem_output(self, z_raw: torch.Tensor, retain_grad: bool = False):
        if self.group_norms is not None:
            parts = [norm(z_raw[:, s:e]) for (s, e), norm in zip(self.stem.group_slices, self.group_norms)]
            z_in = torch.cat(parts, dim=1) * self.prune_mask
        else:
            z_in = self.in_norm(z_raw) * self.prune_mask
        if retain_grad and z_in.requires_grad:
            z_in.retain_grad()

        if self.sens_gate is not None:
            g = torch.sigmoid(self.sens_gate(z_in))
            if self.specialist_prune:
                spec_score = self._normalized_class_sensitivity().max(dim=0).values
                s_prior = (spec_score / spec_score.mean().clamp_min(1e-6)).clamp(0.25, 2.5)
            else:
                s_prior = (self.sensitivity_ema / self.sensitivity_ema.mean().clamp_min(1e-6)).clamp(0.25, 2.5)
            h = z_in * g * (0.5 + 0.5 * s_prior)
        else:
            g = None
            h = z_in

        for blk in self.blocks:
            h = blk(h)

        return self.head_norm(h), z_in, g

    def encode_parts(self, x: torch.Tensor, retain_grad: bool = False):
        z_raw = self.stem(x)
        return self._process_stem_output(z_raw, retain_grad=retain_grad)

    def encode_with_spatial(self, x: torch.Tensor):
        z_raw, f12, v12 = self.stem(x, return_spatial=True)
        feat, _, _ = self._process_stem_output(z_raw, retain_grad=False)
        return feat, f12, v12

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feat, _, _ = self.encode_parts(x, retain_grad=False)
        return feat

    def compute_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        criterion,
        return_aux: bool = False,
        within_weight: float = 0.5,
        label_smoothing: float = 0.0,
    ):
        feat, z_in, g = self.encode_parts(x, retain_grad=return_aux)
        if self.hier_head:
            loss, logits = self.head.hierarchical_loss(
                feat, y, within_weight=within_weight, label_smoothing=label_smoothing
            )
        else:
            logits = self.head(feat)
            if self.specialist_prune and self.class_factor_weight is not None:
                sens_norm = self._normalized_class_sensitivity()
                cls_gate = (
                    torch.sigmoid(self.class_factor_gate)
                    * (0.5 + 0.5 * sens_norm.clamp(0.0, 2.5))
                    * self.prune_mask.unsqueeze(0)
                )
                spec_w = cls_gate * self.class_factor_weight
                logits = logits + F.linear(z_in, spec_w) / math.sqrt(self.in_dim)
            loss = criterion(logits, y)
        if return_aux:
            return loss, logits, z_in, g
        return loss, logits

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        feat, z_in, g = self.encode_parts(x, retain_grad=return_aux)
        logits = self.head(feat)
        if not self.hier_head and self.specialist_prune and self.class_factor_weight is not None:
            sens_norm = self._normalized_class_sensitivity()
            cls_gate = (
                torch.sigmoid(self.class_factor_gate)
                * (0.5 + 0.5 * sens_norm.clamp(0.0, 2.5))
                * self.prune_mask.unsqueeze(0)
            )
            spec_w = cls_gate * self.class_factor_weight
            logits = logits + F.linear(z_in, spec_w) / math.sqrt(self.in_dim)
        if return_aux:
            return logits, z_in, g
        return logits

    @torch.no_grad()
    def update_sensitivity(self, z_grad: torch.Tensor, y: torch.Tensor, momentum: float = 0.95):
        """Update class-balanced EMA of factor gradient sensitivity |dLoss/dz_k|."""
        abs_g = z_grad.detach().float().abs()
        for c in torch.unique(y):
            ci = int(c.item())
            m = y == c
            if m.any():
                c_mean = abs_g[m].mean(dim=0)
                self.class_sens_ema[ci].mul_(momentum).add_(c_mean, alpha=1.0 - momentum)
        self.sensitivity_ema.copy_(self.class_sens_ema.mean(dim=0))

    @torch.no_grad()
    def prune_by_sensitivity(self, prune_ratio: float, protect_top_per_class: int = 6):
        """Zero out bottom prune_ratio factors (protecting class specialists when specialist_prune=True)."""
        if prune_ratio <= 0.0:
            return dict(kept=self.active_factor_count(), pruned=0, pruned_names=[])
        k_prune = min(max(int(round(self.in_dim * prune_ratio)), 0), max(self.in_dim - 8, 0))
        if k_prune == 0:
            return dict(kept=self.in_dim, pruned=0, pruned_names=[])

        if self.specialist_prune:
            sens_norm = self._normalized_class_sensitivity()
            spec_score = sens_norm.max(dim=0).values
            protected = set()
            top_k = min(protect_top_per_class, self.in_dim)
            for c in range(self.num_classes):
                inds = torch.topk(sens_norm[c], k=top_k).indices.tolist()
                protected.update(int(i) for i in inds)
            order = [int(i) for i in torch.argsort(spec_score).tolist() if int(i) not in protected]
            prune_idx = torch.tensor(order[:k_prune], device=self.prune_mask.device, dtype=torch.long)
            k_prune = int(prune_idx.numel())
        else:
            order = torch.argsort(self.sensitivity_ema)
            prune_idx = order[:k_prune]

        self.prune_mask.fill_(1.0)
        if k_prune > 0:
            self.prune_mask[prune_idx] = 0.0
        pruned_names = [self.stem.factor_names[int(i)] for i in prune_idx.tolist()]
        return dict(kept=self.active_factor_count(), pruned=k_prune, pruned_names=pruned_names)

    def active_factor_count(self) -> int:
        return int((self.prune_mask > 0.5).sum().item())

    def top_class_factors(self, class_names, top_k: int = 5):
        """Return Top-K sensitivity factors per defect class."""
        sens = self.class_sens_ema.detach().cpu() * self.prune_mask.detach().cpu().unsqueeze(0)
        report = {}
        for idx, cname in enumerate(class_names):
            vals, inds = torch.topk(sens[idx], k=min(top_k, self.in_dim))
            report[cname] = [
                (self.stem.factor_names[int(fi)], float(v))
                for fi, v in zip(inds.tolist(), vals.tolist())
            ]
        return report


class TinyViT(nn.Module):
    """Lightweight pure-PyTorch Vision Transformer baseline for 96x96 wafer maps."""

    def __init__(
        self,
        num_classes: int = 9,
        img_size: int = 96,
        patch_size: int = 8,
        dim: int = 192,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        grid = img_size // patch_size
        n_patches = grid * grid
        self.patch_embed = nn.Conv2d(1, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, 1 + n_patches, dim) * 0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        h = torch.cat([cls, tok], dim=1) + self.pos_emb
        h = self.encoder(self.drop(h))
        return self.head(self.norm(h[:, 0]))
