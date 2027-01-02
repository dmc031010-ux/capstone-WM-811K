"""GPU-accelerated Section 6 Gate Probe for 10 Genuinely Novel (0% Prior-Art) Ideas.

Protocol (strictly following /wafer-map-knowledge & Claude Opus 5.6 R1/R2 consensus):
- NEVER touches Val or Test splits! Uses ONLY held-out labeled train wafers
  (ds.train minus 5% labeled subset for each seed s in {0, 1, 2}).
- Groups identical maps into the same CV fold so duplicate twins never leak across folds.
- Evaluates 3 comparisons on 2-fold grouped CV per seed:
    (1) Saved 0.87 CNN logits alone (wmr131k_rzp_diegrid_best.pt)
    (2) CNN logits + simple geometry controls (fail_rate, log_max_comp, aspect_ratio)
    (3) CNN logits + Novel Idea #k alone (for each of the 10 novel ideas)
- Reports BOTH:
    - Target A: none vs ANY defect (71% error axis) — AUROC, AUPRC, FP@matched recall
    - Target B: none vs Scratch — AUPRC, none->Scratch FP reduction @ matched CNN recall
    - Target C: Standalone AUROC on CNN boundary/hard wafers (where CNN is uncertain/wrong)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)

from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K

SCRATCH_IDX = CLASSES.index("Scratch")
NONE_IDX = CLASSES.index("none")


# ---------------------------------------------------------------------------
# Precomputed GPU lookup tables & scan orders
# ---------------------------------------------------------------------------
def _build_3x3_bridge_lut(device):
    """256-entry LUT: 1 if removing center disconnects its 8-neighbors in 3x3."""
    # Neighbor offsets in order: (-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)
    coords = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    adj = [[] for _ in range(8)]
    for i in range(8):
        for j in range(8):
            if i != j and max(abs(coords[i][0] - coords[j][0]), abs(coords[i][1] - coords[j][1])) <= 1:
                adj[i].append(j)
    lut = np.zeros(256, dtype=np.float32)
    for mask in range(256):
        nodes = [i for i in range(8) if (mask >> i) & 1]
        if len(nodes) < 2:
            continue
        # BFS among active neighbors
        seen = {nodes[0]}
        q = [nodes[0]]
        while q:
            u = q.pop()
            for v in adj[u]:
                if ((mask >> v) & 1) and v not in seen:
                    seen.add(v)
                    q.append(v)
        if len(seen) < len(nodes):
            lut[mask] = 1.0
    return torch.from_numpy(lut).to(device)


def _build_scan_orders(H=48):
    """4 scan orders over HxH grid: Spiral, Z-order Morton, Row-major, Col-major."""
    yy, xx = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
    # Row-major
    row_ord = np.arange(H * H, dtype=np.int64)
    # Col-major
    col_ord = (xx * H + yy).T.ravel().astype(np.int64)
    # Spiral (by radius then angle from center)
    cy, cx = (H - 1) / 2.0, (H - 1) / 2.0
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    tt = np.arctan2(yy - cy, xx - cx)
    # Quantize radius to ~24 rings so spiral sweeps ring by ring
    r_bin = np.round(rr * 1.0).astype(np.int64)
    spiral_key = r_bin * 10000.0 + (tt + math.pi) * 1000.0
    spiral_ord = np.argsort(spiral_key.ravel()).astype(np.int64)
    # Z-order Morton
    def part1by1(n):
        n = (n | (n << 8)) & 0x00FF00FF
        n = (n | (n << 4)) & 0x0F0F0F0F
        n = (n | (n << 2)) & 0x33333333
        n = (n | (n << 1)) & 0x55555555
        return n
    morton_key = part1by1(xx.ravel()) | (part1by1(yy.ravel()) << 1)
    morton_ord = np.argsort(morton_key).astype(np.int64)
    return {
        "spiral": torch.from_numpy(spiral_ord),
        "morton": torch.from_numpy(morton_ord),
        "row": torch.from_numpy(row_ord),
        "col": torch.from_numpy(col_ord),
    }


def _build_rossby_grid(H=48, omega_strength=1.2, device="cpu"):
    """Differential-rotation zonal shear sampling grid for F.grid_sample."""
    y = torch.linspace(-1.0, 1.0, H, device=device)
    x = torch.linspace(-1.0, 1.0, H, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(xx * xx + yy * yy)
    theta = torch.atan2(yy, xx)
    # Differential angular shift proportional to r (shears radial-crossing defects)
    dtheta = omega_strength * r
    theta_new = theta + dtheta
    x_new = r * torch.cos(theta_new)
    y_new = r * torch.sin(theta_new)
    return torch.stack([x_new, y_new], dim=-1).unsqueeze(0)  # (1, H, H, 2)


class NovelFeatureExtractorGPU:
    """Computes simple geometry controls + all 10 genuinely novel features on GPU."""

    def __init__(self, device, H=48):
        self.device = device
        self.H = H
        # Precompute 2^10 Ryser bitmasks for #191 exact 10x10 Permanent
        M = 10
        self.M_perm = M
        masks = torch.arange(1, 1 << M, device=device, dtype=torch.long)
        bits = ((masks.unsqueeze(1) >> torch.arange(M, device=device)) & 1).float()  # (1023, 10)
        popcnt = bits.sum(dim=1)
        signs = torch.where(((M - popcnt).long() % 2) == 0, 1.0, -1.0)
        self.ryser_bits = bits  # (1023, 10)
        self.ryser_signs = signs  # (1023,)

        # Precompute 3x3 bridge LUT for #192 Conway Temperature
        self.bridge_lut = _build_3x3_bridge_lut(device)
        # 3x3 bit-encoding kernel for 8 neighbors
        k_bits = torch.tensor(
            [[1.0, 2.0, 4.0], [8.0, 0.0, 16.0], [32.0, 64.0, 128.0]],
            device=device,
        ).view(1, 1, 3, 3)
        self.k_bits = k_bits

        # Precompute 4 directional collinearity kernels for #209 CRISPR PAM_collinear
        k_dir = torch.zeros(4, 1, 3, 3, device=device)
        k_dir[0, 0, 1, 0] = k_dir[0, 0, 1, 2] = 1.0  # horizontal
        k_dir[1, 0, 0, 1] = k_dir[1, 0, 2, 1] = 1.0  # vertical
        k_dir[2, 0, 0, 0] = k_dir[2, 0, 2, 2] = 1.0  # diag1
        k_dir[3, 0, 0, 2] = k_dir[3, 0, 2, 0] = 1.0  # diag2
        self.k_dir = k_dir
        self.k_3x3 = torch.ones(1, 1, 3, 3, device=device)
        self.k_3x3[0, 0, 1, 1] = 0.0
        self.k_5x5 = torch.ones(1, 1, 5, 5, device=device)

        # Gaussian smoothing kernel for #183 Okubo-Weiss & #181 Rossby
        g1 = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=device)
        g2 = torch.outer(g1, g1)
        self.k_gauss = (g2 / g2.sum()).view(1, 1, 5, 5)
        self.k_dx = torch.tensor([[-0.5, 0.0, 0.5]], device=device).view(1, 1, 1, 3)
        self.k_dy = torch.tensor([[-0.5], [0.0], [0.5]], device=device).view(1, 1, 3, 1)

        # Rossby shear grid for #181
        self.rossby_grid = _build_rossby_grid(H, omega_strength=1.2, device=device)

        # Scan orders for #214 CPU Branch Predictor
        self.scan_orders = {k: v.to(device) for k, v in _build_scan_orders(H).items()}

        # Polar sector mask (16 angular sectors) for #201 Non-Hermitian EP
        y = torch.linspace(-1.0, 1.0, H, device=device)
        x = torch.linspace(-1.0, 1.0, H, device=device)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        theta = (torch.atan2(yy, xx) + math.pi) / (2.0 * math.pi)  # [0, 1)
        sec = (theta * 16.0).long().clamp(0, 15)
        self.sector_oh = F.one_hot(sec.view(-1), 16).float().to(device)  # (H*H, 16)
        # Non-Hermitian ring hopping base matrix (tuned near EP: J_fwd=1.0, J_bwd=0.05)
        S_fwd = torch.roll(torch.eye(16, device=device), shifts=1, dims=1)
        S_bwd = torch.roll(torch.eye(16, device=device), shifts=-1, dims=1)
        self.H_nh_base = (1.0 * S_fwd + 0.05 * S_bwd).to(torch.complex64)

        # Coordinate grid for sampling (#38 Gromov, #191 Permanent, controls)
        self.coords_flat = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (H*H, 2)

    @torch.no_grad()
    def _downsample_fail_valid(self, x96):
        """x96: (B, 1, 96, 96) float in {0, 1, 2} -> fail48, valid48 (B, 1, 48, 48)."""
        fail96 = (x96 > 1.5).float()
        valid96 = (x96 > 0.5).float()
        # Max-pool preserves 1-die thin Scratch when going 96->48!
        fail48 = F.max_pool2d(fail96, 2)
        valid48 = F.max_pool2d(valid96, 2)
        return fail48, valid48, fail96, valid96

    @torch.no_grad()
    def _controls_gpu(self, fail48, valid48, fail96, valid96):
        """Simple geometry controls: fail_rate, log_max_comp (via GPU label prop), aspect_ratio."""
        B, _, H, W = fail48.shape
        fail_rate = fail96.sum(dim=(1, 2, 3)) / (valid96.sum(dim=(1, 2, 3)) + 1e-6)

        # GPU connected-component labeling via iterative max-pooling over unique pixel IDs
        ids = torch.arange(1, H * W + 1, device=self.device, dtype=torch.float32).view(1, 1, H, W)
        labels = ids * fail48  # (B, 1, H, W)
        for _ in range(28):
            labels = F.max_pool2d(labels, 3, stride=1, padding=1) * fail48

        # Estimate largest component size & PCA aspect ratio per wafer
        flat_lab = labels.view(B, -1).long()  # (B, H*W)
        max_comp = torch.zeros(B, device=self.device)
        aspect = torch.ones(B, device=self.device)
        for b in range(B):
            nz = flat_lab[b] > 0
            if nz.sum() < 2:
                max_comp[b] = nz.sum().float()
                continue
            vals, counts = torch.unique(flat_lab[b][nz], return_counts=True)
            k = torch.argmax(counts)
            mc = counts[k].float()
            max_comp[b] = mc
            if mc >= 3:
                pts = self.coords_flat[flat_lab[b] == vals[k]]
                pts = pts - pts.mean(dim=0, keepdim=True)
                cov = (pts.T @ pts) / mc
                ev = torch.linalg.eigvalsh(cov).clamp(min=1e-6)
                aspect[b] = torch.sqrt(ev[-1] / ev[0]).clamp(max=30.0)
        return {
            "ctrl_fail_rate": fail_rate,
            "ctrl_log_max_comp": torch.log1p(max_comp),
            "ctrl_aspect": torch.log1p(aspect),
        }

    @torch.no_grad()
    def _sample_k_points(self, fail48, K):
        """Sample up to K failing-die coordinates per wafer (deterministic stride over active dies)."""
        B, _, H, W = fail48.shape
        flat = fail48.view(B, -1)  # (B, H*W)
        pts = torch.zeros(B, K, 2, device=self.device)
        valid_cnt = torch.zeros(B, device=self.device)
        for b in range(B):
            idx = torch.nonzero(flat[b] > 0.5, as_tuple=False).squeeze(1)
            n = idx.numel()
            valid_cnt[b] = float(min(n, K))
            if n == 0:
                continue
            if n <= K:
                sel = idx
                pts[b, :n] = self.coords_flat[sel]
            else:
                # Deterministic evenly spaced indices (fast, repeatable)
                step = torch.linspace(0, n - 1, K, device=self.device).long()
                pts[b] = self.coords_flat[idx[step]]
        return pts, valid_cnt

    @torch.no_grad()
    def _feat_38_gromov(self, fail48):
        """#38 Gromov delta-hyperbolicity on K=28 sampled failing dies via GPU min-plus squaring."""
        K = 28
        pts, vcnt = self._sample_k_points(fail48, K)
        B = pts.shape[0]
        # Pairwise Euclidean distance
        dist = torch.cdist(pts, pts)  # (B, K, K)
        # Mask invalid points
        idx_k = torch.arange(K, device=self.device).unsqueeze(0)
        vmask = idx_k < vcnt.unsqueeze(1)  # (B, K)
        pair_ok = vmask.unsqueeze(2) & vmask.unsqueeze(1)

        # Build thresholded adjacency graph (connect points within 0.22 in [-1,1]^2 ~ 5 cells)
        INF = 1e4
        D = torch.where((dist <= 0.22) & pair_ok, dist, torch.full_like(dist, INF))
        eye = torch.eye(K, device=self.device).bool().unsqueeze(0)
        D = torch.where(eye & pair_ok, torch.zeros_like(D), D)

        # 5 iterations of tropical min-plus squaring: D = min_k (D_ik + D_kj)
        for _ in range(5):
            D = torch.minimum(D, (D.unsqueeze(3) + D.unsqueeze(1)).min(dim=2).values)

        # Sample 128 deterministic 4-tuples (a,b,c,d) for Gromov 4-point condition
        gen = torch.Generator(device=self.device)
        gen.manual_seed(38)
        quads = torch.randint(0, K, (128, 4), generator=gen, device=self.device)
        a, b, c, d = quads[:, 0], quads[:, 1], quads[:, 2], quads[:, 3]
        s1 = D[:, a, b] + D[:, c, d]
        s2 = D[:, a, c] + D[:, b, d]
        s3 = D[:, a, d] + D[:, b, c]
        S = torch.stack([s1, s2, s3], dim=-1)  # (B, 128, 3)
        S_sorted, _ = torch.sort(S, dim=-1, descending=True)
        finite_q = (S_sorted[..., 0] < INF * 0.5)
        delta_q = torch.where(finite_q, 0.5 * (S_sorted[..., 0] - S_sorted[..., 1]), torch.zeros_like(S_sorted[..., 0]))
        max_delta = delta_q.max(dim=1).values
        finite_d = torch.where(D < INF * 0.5, D, torch.zeros_like(D))
        diam = finite_d.amax(dim=(1, 2)).clamp(min=1e-4)
        gromov_hat = (max_delta / diam).clamp(0.0, 0.5)
        diam_over_sqrtv = diam / torch.sqrt(vcnt.clamp(min=1.0))
        return {
            "f38_gromov_delta": gromov_hat,
            "f38_diam_sqrtv": diam_over_sqrtv,
        }

    @torch.no_grad()
    def _feat_39_kingman(self, fail48):
        """#39 Kingman Coalescent: multi-scale morphological coalescing lineage decay N(t)."""
        # Approximate coalescing lineages by counting distinct connected basins under radius t=1,2,4,8
        B = fail48.shape[0]
        cur = fail48.clone()
        n0 = cur.sum(dim=(1, 2, 3)).clamp(min=1.0)
        # Measure active boundary/cluster survival across dilations t=1,2,4,8
        ratios = []
        for ksz in (3, 5, 9, 15):
            dil = F.max_pool2d(cur, ksz, stride=1, padding=ksz // 2)
            # Area expansion factor: 1D line expands ~O(r), 2D isolated dust expands ~O(r^2), blob ~O(1)
            area = dil.sum(dim=(1, 2, 3)).clamp(min=1.0)
            ratios.append(torch.log(area / n0))
        # Log-log expansion slope (1D Scratch ~ 1.0, 2D dust ~ 1.8, compact blob ~ 0.3)
        r1, r2, r3, r4 = ratios
        slope_early = r2 - r1
        slope_late = r4 - r2
        return {
            "f39_kingman_early": slope_early,
            "f39_kingman_late": slope_late,
        }

    @torch.no_grad()
    def _feat_183_okubo_weiss(self, fail48):
        """#183 Okubo-Weiss W = s_n^2 + s_s^2 - omega^2 on smoothed streamfunction."""
        rho = F.conv2d(fail48, self.k_gauss, padding=2)
        rho = F.conv2d(rho, self.k_gauss, padding=2)
        # Streamfunction velocity u = -d(rho)/dy, v = d(rho)/dx
        u = -F.conv2d(rho, self.k_dy, padding=(1, 0))
        v = F.conv2d(rho, self.k_dx, padding=(0, 1))
        ux = F.conv2d(u, self.k_dx, padding=(0, 1))
        uy = F.conv2d(u, self.k_dy, padding=(1, 0))
        vx = F.conv2d(v, self.k_dx, padding=(0, 1))
        vy = F.conv2d(v, self.k_dy, padding=(1, 0))
        sn = ux - vy
        ss = vx + uy
        om = vx - uy
        W = sn * sn + ss * ss - om * om
        w_pos = F.relu(W)
        w_neg = F.relu(-W)
        mask = (rho > 0.05).float()
        denom = mask.sum(dim=(1, 2, 3)).clamp(min=1.0)
        pos_sum = (w_pos * mask).sum(dim=(1, 2, 3))
        neg_sum = (w_neg * mask).sum(dim=(1, 2, 3))
        ow_log_ratio = torch.log((pos_sum + 1e-6) / (neg_sum + 1e-6))
        ow_pos_frac = ((W > 0).float() * mask).sum(dim=(1, 2, 3)) / denom
        return {
            "f183_ow_log_ratio": ow_log_ratio,
            "f183_ow_pos_frac": ow_pos_frac,
        }

    @torch.no_grad()
    def _feat_191_perm_det(self, fail48):
        """#191 Exact 10x10 Gaussian Kernel Permanent (GPU Ryser) vs Determinant ratio."""
        M = self.M_perm
        pts, vcnt = self._sample_k_points(fail48, M)
        B = pts.shape[0]
        dist2 = torch.cdist(pts, pts).pow(2)  # (B, M, M)
        K = torch.exp(-dist2 / (2.0 * 0.25 * 0.25))  # sigma=0.25
        # Zero out unused rows/cols -> set diagonal 1 so det/perm stay well-defined
        idx_m = torch.arange(M, device=self.device).unsqueeze(0)
        vm = (idx_m < vcnt.unsqueeze(1)).float()  # (B, M)
        eye = torch.eye(M, device=self.device).unsqueeze(0)
        K = K * (vm.unsqueeze(2) * vm.unsqueeze(1)) + eye * (1.0 - vm.unsqueeze(1))

        # Exact Ryser permanent: sum_{S != empty} (-1)^{M-|S|} prod_i (sum_{j in S} K_ij)
        # K: (B, M, M), ryser_bits.T: (M, 1023) -> row_sums: (B, M, 1023)
        row_sums = torch.matmul(K, self.ryser_bits.T)  # (B, M, 1023)
        prods = row_sums.prod(dim=1)  # (B, 1023)
        perm = (prods * self.ryser_signs.unsqueeze(0)).sum(dim=1).abs().clamp(min=1e-12)
        _, logabsdet = torch.linalg.slogdet(K + 1e-4 * eye)
        ratio = torch.log(perm) - logabsdet
        ratio = torch.where(vcnt >= 4, ratio, torch.zeros_like(ratio))
        return {
            "f191_perm_det_ratio": ratio.clamp(-5.0, 50.0),
        }

    @torch.no_grad()
    def _feat_186_ant_pheromone(self, fail48):
        """#186 Ant-Colony Pheromone Evaporation Phase Transition critical survival."""
        B = fail48.shape[0]
        surv_curves = []
        # Sweep 5 evaporation rates
        for rho in (0.15, 0.30, 0.45, 0.60, 0.75):
            P = fail48.clone()
            for _ in range(10):
                # Distance-2 stigmergy deposit from nearby failing dies
                nbr = F.conv2d(P, self.k_5x5, padding=2) / 6.0
                P = ((1.0 - rho) * P + 0.5 * nbr * fail48).clamp(0.0, 1.0)
            surv = P.sum(dim=(1, 2, 3)) / (fail48.sum(dim=(1, 2, 3)) + 1e-5)
            surv_curves.append(surv)
        S = torch.stack(surv_curves, dim=1)  # (B, 5)
        rho_c_auc = S.mean(dim=1)
        rho_cliff = S[:, 0] - S[:, -1]
        return {
            "f186_ant_rho_auc": rho_c_auc,
            "f186_ant_cliff": rho_cliff,
        }

    @torch.no_grad()
    def _feat_201_nonhermitian_ep(self, fail48):
        """#201 Non-Hermitian Exceptional Point (EP) eigenvalue splitting on 16-sector ring."""
        B = fail48.shape[0]
        # Project wafer onto 16 angular sectors
        flat = fail48.view(B, -1)
        sec_counts = torch.matmul(flat, self.sector_oh)  # (B, 16)
        sec_norm = sec_counts / (sec_counts.mean(dim=1, keepdim=True) + 1e-4) - 1.0
        # Perturbed non-Hermitian Hamiltonian: H = H_base + 0.25 * diag(sec_norm)
        diag_pert = torch.diag_embed(0.25 * sec_norm.to(torch.complex64))
        H = self.H_nh_base.unsqueeze(0) + diag_pert  # (B, 16, 16)
        eigs = torch.linalg.eigvals(H)  # (B, 16) complex
        re_spread = eigs.real.std(dim=1)
        im_spread = eigs.imag.std(dim=1)
        rad_spread = eigs.abs().std(dim=1)
        return {
            "f201_nh_rad_spread": rad_spread,
            "f201_nh_im_spread": im_spread,
        }

    @torch.no_grad()
    def _feat_209_crispr_pam(self, fail48):
        """#209 CRISPR-Cas9 PAM_collinear vs PAM_blob extinction asymmetry."""
        init = fail48.sum(dim=(1, 2, 3)).clamp(min=1.0)
        # Drive 1: PAM_collinear (erodes dies that have a collinear pair)
        S_col = fail48.clone()
        for _ in range(10):
            dir_cnt = F.conv2d(S_col, self.k_dir, padding=1)  # (B, 4, H, W)
            is_col = (dir_cnt.amax(dim=1, keepdim=True) >= 1.5).float()
            # Keep only non-collinear dies
            S_col = S_col * (1.0 - is_col)
        ext_col = 1.0 - S_col.sum(dim=(1, 2, 3)) / init

        # Drive 2: PAM_blob (erodes dies with >= 5 failing 8-neighbors)
        S_blob = fail48.clone()
        for _ in range(10):
            nbr = F.conv2d(S_blob, self.k_3x3, padding=1)
            is_blob = (nbr >= 4.5).float()
            S_blob = S_blob * (1.0 - is_blob)
        ext_blob = 1.0 - S_blob.sum(dim=(1, 2, 3)) / init

        return {
            "f209_crispr_col": ext_col,
            "f209_crispr_blob": ext_blob,
            "f209_crispr_asym": ext_col - ext_blob,
        }

    @torch.no_grad()
    def _feat_214_branch_predictor(self, fail48):
        """#214 CPU 2-bit/Markov-1 Branch Predictor 4-scan misprediction & storm kurtosis."""
        B = fail48.shape[0]
        flat = fail48.view(B, -1)  # (B, H*W)
        mis_rates = {}
        spiral_kurt = None
        for name, ord_idx in self.scan_orders.items():
            seq = flat[:, ord_idx]  # (B, L)
            # 1-bit + 2-step hysteresis predictor proxy (predicts next bit == majority of prev 2)
            # Misprediction event m_t = |seq_t - seq_{t-1}| (transition storm)
            trans = (seq[:, 1:] != seq[:, :-1]).float()  # (B, L-1)
            mis_rates[name] = trans.mean(dim=1)
            if name == "spiral":
                # Windowed misprediction storm burstiness (48-die windows -> 48 windows)
                L_trim = (trans.shape[1] // 48) * 48
                win = trans[:, :L_trim].view(B, -1, 48).mean(dim=2)  # (B, ~48)
                mu = win.mean(dim=1, keepdim=True)
                sd = win.std(dim=1, keepdim=True).clamp(min=1e-5)
                kurt = (((win - mu) / sd).pow(4).mean(dim=1)).clamp(max=50.0)
                spiral_kurt = torch.log1p(kurt)
        scan_asym = mis_rates["spiral"] - 0.5 * (mis_rates["row"] + mis_rates["col"])
        return {
            "f214_bp_spiral_mis": mis_rates["spiral"],
            "f214_bp_spiral_kurt": spiral_kurt,
            "f214_bp_scan_asym": scan_asym,
        }

    @torch.no_grad()
    def _feat_181_rossby(self, fail48):
        """#181 Rossby-Wave differential-rotation PV filament lengthening rate."""
        B = fail48.shape[0]
        rho0 = F.conv2d(fail48, self.k_gauss, padding=2)
        grid = self.rossby_grid.expand(B, -1, -1, -1)
        rho1 = F.grid_sample(rho0, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

        def grad_norm(z):
            gx = F.conv2d(z, self.k_dx, padding=(0, 1))
            gy = F.conv2d(z, self.k_dy, padding=(1, 0))
            return torch.sqrt(gx * gx + gy * gy + 1e-8).sum(dim=(1, 2, 3))

        g0 = grad_norm(rho0).clamp(min=1e-4)
        g1 = grad_norm(rho1)
        stretch = (g1 / g0).clamp(0.0, 5.0)
        l1_diff = (rho1 - rho0).abs().sum(dim=(1, 2, 3)) / (rho0.sum(dim=(1, 2, 3)) + 1e-4)
        return {
            "f181_rossby_stretch": stretch,
            "f181_rossby_diff": l1_diff,
        }

    @torch.no_grad()
    def _feat_192_conway_temp(self, fail48):
        """#192 Conway Combinatorial Game Cooling Temperature (exact 3x3 bridge-die criticality)."""
        mask_code = F.conv2d(fail48, self.k_bits, padding=1).long().clamp(0, 255)
        is_bridge = self.bridge_lut[mask_code] * fail48  # (B, 1, H, W)
        nbr = F.conv2d(fail48, self.k_3x3, padding=1)
        is_deg2 = ((nbr >= 1.5) & (nbr <= 2.5)).float() * fail48
        tot = fail48.sum(dim=(1, 2, 3)).clamp(min=1.0)
        bridge_frac = is_bridge.sum(dim=(1, 2, 3)) / tot
        hot_bridge_cnt = torch.log1p((is_bridge * is_deg2).sum(dim=(1, 2, 3)))
        return {
            "f192_conway_bridge_frac": bridge_frac,
            "f192_conway_hot_cnt": hot_bridge_cnt,
        }

    @torch.no_grad()
    def extract_batch(self, x96):
        fail48, valid48, fail96, valid96 = self._downsample_fail_valid(x96)
        out = {}
        out.update(self._controls_gpu(fail48, valid48, fail96, valid96))
        out.update(self._feat_38_gromov(fail48))
        out.update(self._feat_39_kingman(fail48))
        out.update(self._feat_183_okubo_weiss(fail48))
        out.update(self._feat_191_perm_det(fail48))
        out.update(self._feat_186_ant_pheromone(fail48))
        out.update(self._feat_201_nonhermitian_ep(fail48))
        out.update(self._feat_209_crispr_pam(fail48))
        out.update(self._feat_214_branch_predictor(fail48))
        out.update(self._feat_181_rossby(fail48))
        out.update(self._feat_192_conway_temp(fail48))
        return out


# ---------------------------------------------------------------------------
# Grouped 2-fold CV logistic regression gate (pure NumPy/PyTorch on GPU)
# ---------------------------------------------------------------------------
def auroc_np(y_true, scores):
    order = np.argsort(scores)
    y = y_true[order]
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc_np(y_true, scores):
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = y.sum()
    if n_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * y).sum() / n_pos)


def fp_at_recall(y_true, scores, target_recall):
    order = np.argsort(-scores)
    y = y_true[order]
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0
    need_tp = max(1, int(math.ceil(target_recall * n_pos)))
    tp = np.cumsum(y)
    idx = int(np.searchsorted(tp, need_tp))
    idx = min(idx, len(y) - 1)
    fp = int((1 - y[:idx + 1]).sum())
    return fp


def fit_eval_logreg_2fold(X, y, fold_ids, device):
    """Fast GPU L2-regularized logistic regression with 2-fold grouped CV."""
    oof = np.zeros(len(y), dtype=np.float64)
    for f in (0, 1):
        tr = fold_ids != f
        va = fold_ids == f
        mu = X[tr].mean(axis=0, keepdims=True)
        sd = X[tr].std(axis=0, keepdims=True) + 1e-6
        Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(device)
        ytr = torch.from_numpy(y[tr].astype(np.float32)).to(device)
        Xva = torch.from_numpy(((X[va] - mu) / sd).astype(np.float32)).to(device)

        w = torch.zeros(Xtr.shape[1], device=device, requires_grad=True)
        b = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = Xtr @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, ytr) + 1e-3 * (w * w).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            oof[va] = (Xva @ w + b).cpu().numpy()
    return oof


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--ckpt_root", default=r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid")
    p.add_argument("--out_dir", default=os.path.dirname(os.path.abspath(__file__)))
    p.add_argument("--n_none", type=int, default=15000, help="Number of held-out none wafers per seed")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--smoke", action="store_true", help="CPU/GPU fast smoke test on 64 wafers")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    print(f"[probe] device={device} smoke={args.smoke}", flush=True)
    t0 = time.time()
    ds = WM811K(args.cache, size=96, split_seed=0)
    extractor = NovelFeatureExtractorGPU(device, H=48)

    # Feature groups (10 novel ideas + controls)
    FEATURE_GROUPS = {
        "ctrl_geom": ["ctrl_fail_rate", "ctrl_log_max_comp", "ctrl_aspect"],
        "novel_38_gromov": ["f38_gromov_delta", "f38_diam_sqrtv"],
        "novel_39_kingman": ["f39_kingman_early", "f39_kingman_late"],
        "novel_183_okubo_weiss": ["f183_ow_log_ratio", "f183_ow_pos_frac"],
        "novel_191_perm_det": ["f191_perm_det_ratio"],
        "novel_186_ant_rho": ["f186_ant_rho_auc", "f186_ant_cliff"],
        "novel_201_nh_ep": ["f201_nh_rad_spread", "f201_nh_im_spread"],
        "novel_209_crispr": ["f209_crispr_col", "f209_crispr_blob", "f209_crispr_asym"],
        "novel_214_branch_pred": ["f214_bp_spiral_mis", "f214_bp_spiral_kurt", "f214_bp_scan_asym"],
        "novel_181_rossby": ["f181_rossby_stretch", "f181_rossby_diff"],
        "novel_192_conway": ["f192_conway_bridge_frac", "f192_conway_hot_cnt"],
    }

    if args.smoke:
        idx = ds.train[:64]
        x = ds.fetch(idx, device)
        feats = extractor.extract_batch(x)
        for k, v in feats.items():
            assert v.shape == (64,), f"{k} bad shape {v.shape}"
            assert torch.isfinite(v).all(), f"{k} has non-finite values"
        print(f"[smoke OK] {len(feats)} features verified finite on {device} in {time.time()-t0:.2f}s", flush=True)
        return

    # Build a single shared pool of held-out train wafers that excludes 5% labeled of ALL 3 seeds
    # (so we extract the 10 novel features ONCE and evaluate cleanly on all 3 seeds with 0 leakage!)
    excl = set()
    for s in (0, 1, 2):
        excl.update(ds.labeled_subset(0.05, seed=s).tolist())
    pool = np.array([i for i in ds.train if i not in excl], dtype=np.int64)
    y_pool = ds.labels[pool]
    defect_idx = pool[y_pool != NONE_IDX]
    none_all = pool[y_pool == NONE_IDX]
    rng = np.random.default_rng(2026)
    none_sub = rng.choice(none_all, size=min(args.n_none, len(none_all)), replace=False)
    eval_idx = np.concatenate([defect_idx, none_sub])
    eval_y = ds.labels[eval_idx]
    print(f"[probe] held-out pool: {len(eval_idx)} wafers (defects={len(defect_idx)}, "
          f"Scratch={(eval_y == SCRATCH_IDX).sum()}, none={len(none_sub)})", flush=True)

    # Group identical maps into same CV fold (twin-safe!)
    hashes = [hashlib.md5(ds.packed[i].tobytes()).digest()[0] & 1 for i in eval_idx]
    fold_ids = np.array(hashes, dtype=np.int64)

    # Step 1: Extract all 10 novel features + controls ONCE on GPU
    t_feat = time.time()
    feat_lists = {}
    for i in range(0, len(eval_idx), args.batch_size):
        b_idx = eval_idx[i:i + args.batch_size]
        x = ds.fetch(b_idx, device)
        bf = extractor.extract_batch(x)
        for k, v in bf.items():
            feat_lists.setdefault(k, []).append(v.cpu().numpy())
    feats_np = {k: np.concatenate(v, axis=0).astype(np.float64) for k, v in feat_lists.items()}
    print(f"[probe] extracted {len(feats_np)} features for {len(eval_idx)} wafers in {time.time()-t_feat:.1f}s", flush=True)

    # Step 2: Evaluate against ALL 3 SEEDS of wmr131k_rzp_diegrid_best.pt
    all_seed_results = {}
    for s in (0, 1, 2):
        ckpt_path = os.path.join(args.ckpt_root, f"seed{s}", "wmr131k_rzp_diegrid_best.pt")
        model = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[seed{s}] loaded {os.path.basename(ckpt_path)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        model.eval()

        logits_list = []
        with torch.no_grad():
            for i in range(0, len(eval_idx), 512):
                x = ds.fetch(eval_idx[i:i + 512], device)
                x_in = wm.to_input(x)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    lg = model(x_in)
                logits_list.append(lg.float().cpu().numpy())
        cnn_logits = np.concatenate(logits_list, axis=0).astype(np.float64)

        # Target A: none (0) vs ANY defect (1) — 71% error axis
        y_any = (eval_y != NONE_IDX).astype(np.int64)
        # Target B: none (0) vs Scratch (1) — subset of none + Scratch
        sc_mask = (eval_y == NONE_IDX) | (eval_y == SCRATCH_IDX)
        y_sc = (eval_y[sc_mask] == SCRATCH_IDX).astype(np.int64)
        fold_sc = fold_ids[sc_mask]
        cnn_sc_logits = cnn_logits[sc_mask]

        # CNN base recall on Scratch (using argmax)
        cnn_pred_sc = (cnn_logits.argmax(axis=1)[sc_mask] == SCRATCH_IDX)
        base_sc_recall = float((cnn_pred_sc & (y_sc == 1)).sum() / max(1, y_sc.sum()))

        # Hard boundary subset for Target C: wafers where CNN defect prob is in [0.1, 0.9]
        probs = np.exp(cnn_logits - cnn_logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        p_def = 1.0 - probs[:, NONE_IDX]
        hard_mask = (p_def >= 0.10) & (p_def <= 0.90)

        # Base logistic regression on CNN logits alone
        oof_any_base = fit_eval_logreg_2fold(cnn_logits, y_any, fold_ids, device)
        oof_sc_base = fit_eval_logreg_2fold(cnn_sc_logits, y_sc, fold_sc, device)

        base_res = {
            "any_auroc": auroc_np(y_any, oof_any_base),
            "any_auprc": auprc_np(y_any, oof_any_base),
            "any_fp_r90": fp_at_recall(y_any, oof_any_base, 0.90),
            "any_fp_r95": fp_at_recall(y_any, oof_any_base, 0.95),
            "sc_auroc": auroc_np(y_sc, oof_sc_base),
            "sc_auprc": auprc_np(y_sc, oof_sc_base),
            "sc_fp_matched": fp_at_recall(y_sc, oof_sc_base, base_sc_recall),
            "base_sc_recall": base_sc_recall,
            "n_hard": int(hard_mask.sum()),
        }

        group_res = {"BASE_CNN_ONLY": base_res}
        for gname, cols in FEATURE_GROUPS.items():
            Fg = np.stack([feats_np[c] for c in cols], axis=1)
            Fg = np.nan_to_num(Fg, nan=0.0, posinf=0.0, neginf=0.0)
            oof_any = fit_eval_logreg_2fold(np.concatenate([cnn_logits, Fg], axis=1), y_any, fold_ids, device)
            oof_sc = fit_eval_logreg_2fold(np.concatenate([cnn_sc_logits, Fg[sc_mask]], axis=1), y_sc, fold_sc, device)
            # Standalone AUROC on all & hard boundary wafers
            oof_stand_any = fit_eval_logreg_2fold(Fg, y_any, fold_ids, device)
            hard_auroc = auroc_np(y_any[hard_mask], oof_stand_any[hard_mask]) if hard_mask.sum() > 20 else 0.5
            group_res[gname] = {
                "any_auroc": auroc_np(y_any, oof_any),
                "any_auprc": auprc_np(y_any, oof_any),
                "any_fp_r90": fp_at_recall(y_any, oof_any, 0.90),
                "any_fp_r95": fp_at_recall(y_any, oof_any, 0.95),
                "sc_auroc": auroc_np(y_sc, oof_sc),
                "sc_auprc": auprc_np(y_sc, oof_sc),
                "sc_fp_matched": fp_at_recall(y_sc, oof_sc, base_sc_recall),
                "stand_any_auroc": auroc_np(y_any, oof_stand_any),
                "stand_hard_auroc": hard_auroc,
            }
        all_seed_results[f"seed{s}"] = group_res

    # Aggregate 3-seed mean & delta vs BASE_CNN_ONLY
    summary = {}
    for gname in ["BASE_CNN_ONLY"] + list(FEATURE_GROUPS.keys()):
        keys = [k for k in all_seed_results["seed0"][gname].keys() if isinstance(all_seed_results["seed0"][gname][k], (int, float))]
        summary[gname] = {}
        for k in keys:
            vals = [all_seed_results[f"seed{s}"][gname][k] for s in (0, 1, 2)]
            summary[gname][k + "_mean"] = float(np.mean(vals))
            summary[gname][k + "_std"] = float(np.std(vals))
            if gname != "BASE_CNN_ONLY" and k in all_seed_results["seed0"]["BASE_CNN_ONLY"]:
                bvals = [all_seed_results[f"seed{s}"]["BASE_CNN_ONLY"][k] for s in (0, 1, 2)]
                deltas = [v - bv for v, bv in zip(vals, bvals)]
                summary[gname][k + "_delta_mean"] = float(np.mean(deltas))
                summary[gname][k + "_wins"] = int(sum(d < 0 if "fp" in k else d > 0 for d in deltas))

    out_json = os.path.join(args.out_dir, "probe_novel_10_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": time.time() - t0, "summary": summary, "per_seed": all_seed_results}, f, indent=2)
    print(f"\n[DONE] Saved {out_json} in {time.time()-t0:.1f}s", flush=True)

    # Print crisp summary table
    print("\n=== 3-SEED SUMMARY (Held-out Train, Val/Test untouched) ===")
    print(f"{'Group':24s} | {'AnyAUPRC':8s} {'dAUPRC':8s} | {'AnyFP95':7s} {'dFP95':7s} | {'ScAUPRC':8s} {'ScFP':6s} {'dScFP':7s} | {'StandAUC':8s} {'HardAUC':7s}")
    b = summary["BASE_CNN_ONLY"]
    print(f"{'BASE_CNN_ONLY':24s} | {b['any_auprc_mean']:.5f}  {'---':>8s} | {b['any_fp_r95_mean']:7.1f} {'---':>7s} | {b['sc_auprc_mean']:.5f}  {b['sc_fp_matched_mean']:6.1f} {'---':>7s} | {'---':>8s} {'---':>7s}")
    for gname in FEATURE_GROUPS.keys():
        r = summary[gname]
        print(f"{gname:24s} | {r['any_auprc_mean']:.5f}  {r['any_auprc_delta_mean']:+8.5f} | "
              f"{r['any_fp_r95_mean']:7.1f} {r['any_fp_r95_delta_mean']:+7.1f} | "
              f"{r['sc_auprc_mean']:.5f}  {r['sc_fp_matched_mean']:6.1f} {r['sc_fp_matched_delta_mean']:+7.1f} | "
              f"{r['stand_any_auroc_mean']:.4f}   {r['stand_hard_auroc_mean']:.4f}")


if __name__ == "__main__":
    main()
