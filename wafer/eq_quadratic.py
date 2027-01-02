"""Equivalence-Kernel Quadratic Form (EQ-Quadratic) for Global Connected-Component Topology.

Generalizes classical Bilinear/Gram Pooling (F I F^T) by replacing the pixel identity kernel I
with exact global 8-connected component equivalence matrix P_0 and 1-die gap-bridging difference
matrix (P_1 - P_0):

    G_pix   = F I F^T           (pixel-wise Gram, linear in fail count)
    H_0     = F P_0 F^T         (intra-component quadratic form, quadratic in |C_k|)
    Delta_H = F (P_1 - P_0) F^T (cross-gap topological interference between 1-die separated comps)

Key structural properties:
- Dual interference projection: C = 4 non-negative (ReLU) + 4 signed (linear) channels -> 8x8
  symmetric matrices (36 upper-triangular entries, matching WMRNet.feat_dim=36, +2.8K params).
- Scale-invariant signed-log normalization: sign(H) * log(1 + |H| / (tr(G_pix) + 1)).
- Structural empty-wafer safety: fr == 0 -> H_0 == Delta_H == 0 identically, injected AFTER
  LayerNorm(z_rzp) via zero-initialized residual gate gamma.
- Exact parameter parity across ablation modes: "id_only" (K=I), "p0_only" (K=P_0), "p0_dp1".
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import RadialZonePool2d, WMRBody, build_model


@torch.no_grad()
def exact_ccl_8_torch(mask_b1hw: torch.Tensor) -> torch.Tensor:
    """Exact 8-connected component labeling via vectorized Shiloach-Vishkin (CPU & CUDA).

    Args:
        mask_b1hw: (B, 1, H, W) tensor; values > 0.5 are active foreground pixels.
    Returns:
        labels: (B, H*W) long tensor; 0 for background, canonical component root in [1..H*W].
    """
    B, _, H, W = mask_b1hw.shape
    N = H * W
    device = mask_b1hw.device
    active = (mask_b1hw[:, 0] > 0.5).reshape(B, N)
    parent = torch.arange(1, N + 1, device=device, dtype=torch.long).unsqueeze(0).expand(B, N).clone()
    parent = torch.where(active, parent, torch.zeros_like(parent))
    zeros_col = torch.zeros(B, 1, device=device, dtype=torch.long)

    # ceil(log2(N)) <= 12 for 48x48 (and <= 14 for 96x96); terminates early once converged
    max_iters = 14 if N > 4096 else 12
    for _ in range(max_iters):
        prev = parent
        # Float32 holds integers exactly up to 2^24 = 16.7M >> N
        nbr_max = F.max_pool2d(parent.view(B, 1, H, W).float(), kernel_size=3, stride=1, padding=1).long().view(B, N)
        nbr_max = torch.where(active, nbr_max, torch.zeros_like(nbr_max))

        # Hook root(u) -> max(root(u), nbr_max(u))
        parent_pad = torch.cat([zeros_col, parent], dim=1)  # (B, N+1)
        parent_pad.scatter_reduce_(1, parent, nbr_max, reduce="amax", include_self=True)
        parent_pad[:, 0] = 0

        # Update each active pixel to at least its root's new target and nbr_max
        parent = torch.maximum(parent_pad.gather(1, parent), nbr_max)
        parent = torch.where(active, parent, torch.zeros_like(parent))

        # Pointer jumping (path compression) x2
        for _ in range(2):
            parent_pad = torch.cat([zeros_col, parent], dim=1)
            parent = parent_pad.gather(1, parent)

        if torch.equal(parent, prev):
            break
    return parent


def _component_quadratic_form(f_bcn: torch.Tensor, labels_bn: torch.Tensor) -> torch.Tensor:
    """Compute F P F^T = sum_k s_k s_k^T in O(B*N*C) without forming N x N matrix.

    Args:
        f_bcn: (B, C, N) masked feature tensor (zero on background pixels).
        labels_bn: (B, N) long tensor in [0..N], 0 = background.
    Returns:
        H: (B, C, C) symmetric PSD matrix sum_{k > 0} s_k s_k^T.
    """
    B, C, N = f_bcn.shape
    # Sum features per component root in (B, C, N+1) using scatter_add_
    # Index 0 accumulates background (which is already 0 in f_bcn), then slice [:, :, 1:]
    comp_sums = torch.zeros(B, C, N + 1, device=f_bcn.device, dtype=f_bcn.dtype)
    idx = labels_bn.unsqueeze(1).expand(B, C, N)
    comp_sums.scatter_add_(2, idx, f_bcn)
    S = comp_sums[:, :, 1:]  # (B, C, N) — non-zero only at component roots
    return torch.bmm(S, S.transpose(1, 2))  # (B, C, C)


class EQQuadraticBranch(nn.Module):
    """Equivalence-Kernel Quadratic Form branch (F P_0 F^T and F (P_1 - P_0) F^T).

    Modes:
      - "p0_dp1"      : [triu(H_0), triu(Delta_H)]  (72->out_dim, Stage 1 preserved)
      - "p0_only"     : [triu(H_0), 0]              (72->out_dim, Stage 1 preserved)
      - "id_only"     : [triu(G_pix), 0]            (72->out_dim, Stage 1 preserved)
      - "p0_compact"  : triu(H_0)                   (36->out_dim, zero dead weights)
      - "id_compact"  : triu(G_pix)                 (36->out_dim, exact parity with p0_compact)
      - "p0_minus_id" : triu(H_0 - G_pix)           (36->out_dim, strict non-local kernel P_0 - I)
    """

    def __init__(self, in_ch: int = 24, proj_ch: int = 8, out_dim: int = 36, mode: str = "p0_dp1"):
        super().__init__()
        if proj_ch % 2 != 0:
            raise ValueError(f"proj_ch must be even (got {proj_ch})")
        if mode not in ("p0_dp1", "p0_only", "id_only", "p0_compact", "id_compact", "p0_minus_id"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.in_ch = int(in_ch)
        self.proj_ch = int(proj_ch)
        self.half_ch = self.proj_ch // 2
        self.out_dim = int(out_dim)
        self.mode = mode
        self.is_compact = mode in ("p0_compact", "id_compact", "p0_minus_id")

        self.proj_conv = nn.Conv2d(self.in_ch, self.proj_ch, kernel_size=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(self.proj_ch)

        triu_idx = torch.triu_indices(self.proj_ch, self.proj_ch)
        self.register_buffer("triu_r", triu_idx[0], persistent=False)
        self.register_buffer("triu_c", triu_idx[1], persistent=False)
        n_triu = int(triu_idx.shape[1])  # 36 for proj_ch=8
        in_lin = n_triu if self.is_compact else (2 * n_triu)
        self.out_proj = nn.Linear(in_lin, self.out_dim, bias=False)
        self.gamma = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _signed_log_norm(mat: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        scaled = mat / denom
        return torch.sign(scaled) * torch.log1p(scaled.abs())

    def _upper_tri(self, mat: torch.Tensor) -> torch.Tensor:
        return mat[:, self.triu_r, self.triu_c]

    def forward(self, h1: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        """Args: h1 (B, 24, 48, 48), x_in (B, 1, 96, 96) in {0, 0.5, 1.0}."""
        B, _, H, W = h1.shape
        # Exact 48x48 failing-die mask matching Stage-1 resolution
        fail96 = (x_in[:, :1] > 0.75).to(h1.dtype)
        fail48 = F.max_pool2d(fail96, kernel_size=2)  # (B, 1, 48, 48) in {0, 1}

        # Dual interference projection: 4 non-negative (ReLU) + 4 signed (linear)
        z = self.proj_bn(self.proj_conv(h1))
        z_pos = F.relu(z[:, : self.half_ch])
        z_sgn = z[:, self.half_ch :]
        f_map = torch.cat([z_pos, z_sgn], dim=1) * fail48  # exact 0 on non-failing dies

        # Compute quadratic forms strictly outside AMP fp16 (torch.bmm inside autocast downcasts
        # fp32 -> fp16, overflowing 65,504 when a large component has |C_k|^2 ~ 360,000!).
        with torch.amp.autocast(device_type=h1.device.type, enabled=False):
            f_bcn = f_map.float().flatten(2)  # (B, C, N)
            g_pix = torch.bmm(f_bcn, f_bcn.transpose(1, 2))  # (B, C, C)
            tr_g = g_pix.diagonal(dim1=1, dim2=2).sum(dim=1).view(B, 1, 1)
            denom = tr_g + 1.0  # exact 1.0 on empty wafers -> zero/1 = 0

            if self.mode in ("id_only", "id_compact"):
                g_norm = self._signed_log_norm(g_pix, denom)
                u0 = self._upper_tri(g_norm)
                u1 = None if self.is_compact else torch.zeros_like(u0)
            else:
                lab0 = exact_ccl_8_torch(fail48)
                h0 = _component_quadratic_form(f_bcn, lab0)
                if self.mode == "p0_minus_id":
                    h0_norm = self._signed_log_norm(h0 - g_pix, denom)
                    u0 = self._upper_tri(h0_norm)
                    u1 = None
                else:
                    h0_norm = self._signed_log_norm(h0, denom)
                    u0 = self._upper_tri(h0_norm)
                    if self.mode in ("p0_only", "p0_compact"):
                        u1 = None if self.is_compact else torch.zeros_like(u0)
                    else:
                        # 1-die gap-bridged partition P_1 (exact 8-CC of 1-step dilated mask, restricted to M)
                        dil48 = F.max_pool2d(fail48, kernel_size=3, stride=1, padding=1)
                        lab1_dil = exact_ccl_8_torch(dil48)
                        lab1 = torch.where(fail48.view(B, -1) > 0.5, lab1_dil, torch.zeros_like(lab1_dil))
                        h1_mat = _component_quadratic_form(f_bcn, lab1)
                        delta_h = h1_mat - h0
                        dh_norm = self._signed_log_norm(delta_h, denom)
                        u1 = self._upper_tri(dh_norm)

        feat = (u0 if u1 is None else torch.cat([u0, u1], dim=1)).to(h1.dtype)
        return self.gamma * self.out_proj(feat)


class CtrlGeomBranch(nn.Module):
    """Matched-parameter handcrafted binary 8-CC control (fail_rate, log_max_comp, log_aspect).

    100% vectorized on GPU/CPU (zero Python loops over batch), exact zero on empty wafers (fr==0),
    injected at the exact same spot as EQQuadraticBranch (after LayerNorm(z_rzp), gamma=0 init).
    Params: 3*36+36 + 36*36 + 1 = +1,441 (matches p0_compact's +1,505 within 64 params).
    """

    def __init__(self, out_dim: int = 36, hidden_dim: int = 36):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim, bias=False),
        )
        self.gamma = nn.Parameter(torch.zeros(()))
        y48 = torch.linspace(-1.0, 1.0, 48)
        yy, xx = torch.meshgrid(y48, y48, indexing="ij")
        self.register_buffer("yy_flat", yy.reshape(1, -1), persistent=False)
        self.register_buffer("xx_flat", xx.reshape(1, -1), persistent=False)

    @torch.no_grad()
    def _extract_ctrl_geom(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x_in.shape[0]
        fail96 = (x_in[:, :1] > 0.75).float()
        valid96 = (x_in[:, :1] > 0.25).float()
        fail_rate = fail96.sum(dim=(1, 2, 3)) / (valid96.sum(dim=(1, 2, 3)) + 1e-6)

        fail48 = F.max_pool2d(fail96, kernel_size=2)  # (B, 1, 48, 48)
        flat_f = fail48.view(B, -1)  # (B, N)
        N = flat_f.shape[1]
        has_fail = (flat_f.sum(dim=1) > 0.5).float()  # (B,)

        lab0 = exact_ccl_8_torch(fail48)  # (B, N) in 0..N
        counts = torch.zeros(B, N + 1, device=x_in.device, dtype=torch.float32)
        counts.scatter_add_(1, lab0, flat_f)
        counts[:, 0] = 0.0
        max_comp, best_root = counts.max(dim=1)  # (B,), (B,)

        # Largest-component spatial covariance (vectorized across batch)
        m1 = ((lab0 == best_root.unsqueeze(1)) & (best_root.unsqueeze(1) > 0)).float()  # (B, N)
        mc = m1.sum(dim=1).clamp(min=1.0)
        yy = self.yy_flat.to(device=x_in.device, dtype=torch.float32)
        xx = self.xx_flat.to(device=x_in.device, dtype=torch.float32)
        my = (m1 * yy).sum(dim=1) / mc
        mx = (m1 * xx).sum(dim=1) / mc
        yc = yy - my.unsqueeze(1)
        xc = xx - mx.unsqueeze(1)
        syy = (m1 * yc * yc).sum(dim=1) / mc
        sxx = (m1 * xc * xc).sum(dim=1) / mc
        syx = (m1 * yc * xc).sum(dim=1) / mc
        tr = syy + sxx
        disc = torch.sqrt(((syy - sxx) ** 2 + 4.0 * syx * syx).clamp(min=0.0))
        l1 = (0.5 * (tr + disc)).clamp(min=1e-6)
        l2 = (0.5 * (tr - disc)).clamp(min=1e-6)
        aspect = torch.where(max_comp >= 3.0, torch.sqrt(l1 / l2).clamp(1.0, 30.0), torch.ones_like(max_comp))

        # Bounded scale matching signed-log range
        feats = torch.stack(
            [fail_rate, torch.log1p(max_comp) / 6.0, torch.log1p(aspect) / 3.5],
            dim=1,
        )  # (B, 3)
        return feats * has_fail.unsqueeze(1), has_fail.unsqueeze(1)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
            feats, has_fail = self._extract_ctrl_geom(x_in)
        out = self.mlp(feats.to(x_in.dtype)) * has_fail.to(x_in.dtype)
        return self.gamma * out


class WMRCtrlGeomNet(nn.Module):
    """WMRNet (wmr131k_rzp) augmented with CtrlGeomBranch (100% checkpoint-compatible)."""

    def __init__(self, num_classes: int = 9, in_ch: int = 1, out_dim: int = 36):
        super().__init__()
        self.body = WMRBody(in_ch=in_ch)
        self.zpool = RadialZonePool2d(72, out_dim=out_dim)
        self.feat_dim = int(out_dim)
        self.norm = nn.LayerNorm(self.feat_dim)
        self.fc = nn.Linear(self.feat_dim, num_classes)
        self.ctrl_branch = CtrlGeomBranch(out_dim=self.feat_dim, hidden_dim=36)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        f6, _, _, _ = self.body(x_in)
        z_rzp = self.norm(self.zpool(f6, x_in))
        z_ctrl = self.ctrl_branch(x_in)
        return self.fc(z_rzp + z_ctrl)


class WMREQNet(nn.Module):
    """WMRNet (wmr131k_rzp) augmented with EQQuadraticBranch (100% checkpoint-compatible)."""

    def __init__(self, num_classes: int = 9, in_ch: int = 1, out_dim: int = 36, eq_mode: str = "p0_dp1"):
        super().__init__()
        self.body = WMRBody(in_ch=in_ch)
        self.zpool = RadialZonePool2d(72, out_dim=out_dim)
        self.feat_dim = int(out_dim)
        self.norm = nn.LayerNorm(self.feat_dim)
        self.fc = nn.Linear(self.feat_dim, num_classes)
        self.eq_branch = EQQuadraticBranch(in_ch=24, proj_ch=8, out_dim=self.feat_dim, mode=eq_mode)

    def _forward_body_with_h1(self, x_in: torch.Tensor):
        b = self.body
        valid = (x_in[:, :1] > 0.25).to(x_in.dtype)
        v48 = F.max_pool2d(valid, 2)
        h1 = F.gelu(b.s1_b1(b.s1_c1(x_in)))
        h1 = F.gelu(b.s1_b2(b.s1_c2(h1))) * v48

        res2 = b.s2_b2(b.s2_c2(F.gelu(b.s2_b1(b.s2_c1(h1)))))
        h2 = F.avg_pool2d(F.gelu(res2 + b.s2_sb(b.s2_skip(h1))) * v48, 2)
        v24 = F.max_pool2d(v48, 2)

        res3 = b.s3_b2(b.s3_c2(F.gelu(b.s3_b1(b.s3_c1(h2)))))
        f12 = F.avg_pool2d(F.gelu(res3 + b.s3_sb(b.s3_skip(h2))) * v24, 2)
        v12 = F.max_pool2d(v24, 2)

        res4 = b.s4_b2(b.s4_c2(F.gelu(b.s4_b1(b.s4_c1(f12)))))
        f6 = F.avg_pool2d(F.gelu(res4 + b.s4_sb(b.s4_skip(f12))) * v12, 2)
        return h1, f6

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        h1, f6 = self._forward_body_with_h1(x_in)
        z_rzp = self.norm(self.zpool(f6, x_in))
        z_eq = self.eq_branch(h1, x_in)
        return self.fc(z_rzp + z_eq)


class ResNet18EQNet(nn.Module):
    """Standard ResNet-18 augmented with EQQuadraticBranch tapped at pre-maxpool 48x48 (conv1+bn1+relu).

    Preserves 100% checkpoint compatibility on self.backbone (fc stays Linear(512, num_classes)),
    adds +18,961 params (+0.17% of 11.18M) with gamma=0 init and exact zero output on empty wafers.
    """

    def __init__(self, num_classes: int = 9, in_ch: int = 1, eq_mode: str = "p0_compact", proj_ch: int = 8):
        super().__init__()
        self.backbone = build_model("resnet18", num_classes=num_classes, in_ch=in_ch)
        self.feat_dim = int(self.backbone.fc.in_features)
        self.eq_branch = EQQuadraticBranch(in_ch=64, proj_ch=proj_ch, out_dim=self.feat_dim, mode=eq_mode)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        h1 = b.relu(b.bn1(b.conv1(x_in)))  # (B, 64, 48, 48) pre-maxpool
        h = b.maxpool(h1)
        h = b.layer1(h)
        h = b.layer2(h)
        h = b.layer3(h)
        h = b.layer4(h)
        z_bb = torch.flatten(b.avgpool(h), 1)
        z_eq = self.eq_branch(h1, x_in)
        return b.fc(z_bb + z_eq)


class ResNet18CtrlGeomNet(nn.Module):
    """Standard ResNet-18 augmented with matched-parameter handcrafted CtrlGeomBranch (+18,577 params)."""

    def __init__(self, num_classes: int = 9, in_ch: int = 1, hidden_dim: int = 36):
        super().__init__()
        self.backbone = build_model("resnet18", num_classes=num_classes, in_ch=in_ch)
        self.feat_dim = int(self.backbone.fc.in_features)
        self.ctrl_branch = CtrlGeomBranch(out_dim=self.feat_dim, hidden_dim=hidden_dim)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        b = self.backbone
        h = b.maxpool(b.relu(b.bn1(b.conv1(x_in))))
        h = b.layer1(h)
        h = b.layer2(h)
        h = b.layer3(h)
        h = b.layer4(h)
        z_bb = torch.flatten(b.avgpool(h), 1)
        z_ctrl = self.ctrl_branch(x_in)
        return b.fc(z_bb + z_ctrl)


class DecoupledEQBranch(nn.Module):
    """Backbone-agnostic, zero-interference EQ-Quadratic logit residual module (+2,981 params).

    Uses its own lightweight 2-layer valid-masked 48x48 stem (zero gradient flow into backbone conv1/s1)
    and projects triu(H) (36-dim) directly to num_classes logits via bias=False linear layer * gamma
    (gamma=0 init, exact 0.0 on empty wafers fr==0).
    """

    def __init__(self, num_classes: int = 9, in_ch: int = 1, stem_ch: int = 16, proj_ch: int = 8, eq_mode: str = "p0_compact"):
        super().__init__()
        self.s1_c1 = nn.Conv2d(in_ch, stem_ch, kernel_size=3, stride=2, padding=1, bias=False)
        self.s1_b1 = nn.BatchNorm2d(stem_ch)
        self.s1_c2 = nn.Conv2d(stem_ch, stem_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.s1_b2 = nn.BatchNorm2d(stem_ch)
        self.eq = EQQuadraticBranch(in_ch=stem_ch, proj_ch=proj_ch, out_dim=num_classes, mode=eq_mode)

    @property
    def gamma(self) -> nn.Parameter:
        return self.eq.gamma

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        valid = (x_in[:, :1] > 0.25).to(x_in.dtype)
        v48 = F.max_pool2d(valid, kernel_size=2)
        h1 = F.gelu(self.s1_b1(self.s1_c1(x_in)))
        h1 = F.gelu(self.s1_b2(self.s1_c2(h1))) * v48
        return self.eq(h1, x_in)


class DecoupledEQWrapper(nn.Module):
    """Wraps ANY classifier backbone with DecoupledEQBranch without altering backbone weights or fc."""

    def __init__(self, backbone: nn.Module, num_classes: int = 9, in_ch: int = 1, eq_mode: str = "p0_compact"):
        super().__init__()
        self.backbone = backbone
        self.eq_branch = DecoupledEQBranch(num_classes=num_classes, in_ch=in_ch, stem_ch=16, proj_ch=8, eq_mode=eq_mode)

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        return self.backbone(x_in) + self.eq_branch(x_in)
