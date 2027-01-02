"""Within-Wafer Blindspot Systematic-vs-Random Fail Decomposition (C4-Equivariant Noise2Void for Wafer Maps).

Physical principle:
  Observed wafer fail map F = F_sys (systematic defect) U F_rand (i.i.d. random background yield loss).
  - Random background fails are spatially independent of surrounding dies given the wafer's own fail rate p_bg.
  - Systematic defects (Scratch, Loc, Center, Edge-Loc, Edge-Ring, Donut) are spatially predictable from
    surrounding dies at distance >= shift (default shift=4 px, strictly hiding any single upsampled die
    in 96x96 space, even on coarse d=533 wafers where 1 die ~ 3.5x3.5 px).

Architecture (C4BlindspotNet):
  - 4 shared-weight strictly-causal vertical half-plane branches applied to rot90(k=0,1,2,3),
    shifted downward by `shift` px (mathematically zero leakage from the (2*shift-1)x(2*shift-1) center box),
    rotated back, and fused symmetrically (mean + max) -> 100% C4 rotation-equivariant by construction.
  - Predicts per-pixel log-odds residual Delta(i,j) added to logit(p_bg), trained with valid-mask-only BCE
    on unlabeled wafers (zero pseudo-labels, zero class bias).
  - Bayes-optimal solution: Delta*(i,j) = 0 on i.i.d. random noise at ANY fail rate, and Delta*(i,j) > 0
    strictly on spatially coherent systematic defects.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit

NONE_IDX = CLASSES.index("none")
SCRATCH_IDX = CLASSES.index("Scratch")


class CausalDownConv2d(nn.Module):
    """3x3 conv with top-only vertical padding (pad_top=2*dil, pad_bottom=0), never looking below row y."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        self.dil = int(dilation)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=0, dilation=self.dil, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.dil
        # pad = (left, right, top, bottom)
        xp = F.pad(x, (d, d, 2 * d, 0), mode="constant", value=0.0)
        return F.gelu(self.bn(self.conv(xp)))


class C4BlindspotNet(nn.Module):
    """C4-equivariant 4-branch shifted half-plane Blindspot CNN with exact (2*shift-1)^2 hole.

    When radial_bins > 1 (v2), computes per-wafer concentric radial baseline fail-rate p_bg(r) across
    `radial_bins` rings (computed strictly from the wafer's own valid mask). This removes the normal
    outer-edge fail-rate rim artifact (~18% edge vs ~6% interior on none wafers) so Delta*(i,j) = 0
    everywhere on normal wafers including the outer rim, leaving only localized/curvilinear defects.
    """

    def __init__(self, width: int = 24, shift: int = 4, radial_bins: int = 1):
        super().__init__()
        self.shift = int(shift)
        self.radial_bins = int(radial_bins)
        self.c1 = CausalDownConv2d(2, width, dilation=1)
        self.c2 = CausalDownConv2d(width, width, dilation=1)
        self.c3 = CausalDownConv2d(width, width, dilation=2)
        self.c4 = CausalDownConv2d(width, width, dilation=2)
        # Symmetric fusion across 4 directions: cat([mean_4, max_4]) -> 2*width
        self.head = nn.Sequential(
            nn.Conv2d(2 * width, width, kernel_size=1, bias=False),
            nn.BatchNorm2d(width),
            nn.GELU(),
            nn.Conv2d(width, 1, kernel_size=1, bias=True),
        )
        # Initialize final head near zero so initial prediction equals wafer baseline p_bg(r)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        # Precompute C4-symmetric concentric radius grid on 96x96
        yy = torch.linspace(-1.0, 1.0, 96).view(1, 1, 96, 1)
        xx = torch.linspace(-1.0, 1.0, 96).view(1, 1, 1, 96)
        rr = torch.sqrt(xx * xx + yy * yy)  # symmetric under all D4 rotations & flips
        self.register_buffer("rr_grid", rr, persistent=False)

    @staticmethod
    def _shift_down(x: torch.Tensor, s: int) -> torch.Tensor:
        if s <= 0:
            return x
        return F.pad(x[:, :, :-s, :], (0, 0, s, 0), mode="constant", value=0.0)

    def _causal_branch(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(x)
        h = h + self.c2(h)
        h = h + self.c3(h)
        h = h + self.c4(h)
        return self._shift_down(h, self.shift)

    def _compute_baseline_pbg(self, valid: torch.Tensor, fail: torch.Tensor) -> torch.Tensor:
        """Compute per-pixel baseline fail rate p_bg(r): scalar if radial_bins==1, else K concentric rings."""
        n_valid = valid.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        p_glob = (fail.sum(dim=(2, 3), keepdim=True) / n_valid).clamp(1e-4, 1.0 - 1e-4)
        if self.radial_bins <= 1:
            return p_glob.expand_as(valid)

        # Normalize radius by each wafer's max valid radius so small/large apertures align cleanly
        rr = self.rr_grid.to(dtype=valid.dtype, device=valid.device)
        r_max = (rr * valid).amax(dim=(2, 3), keepdim=True).clamp_min(1e-3)
        r_norm = (rr / r_max).clamp(0.0, 0.9999)
        bin_idx = torch.floor(r_norm * self.radial_bins).long()  # (B, 1, H, W) in 0..K-1

        p_map = torch.zeros_like(valid)
        # Empirical Bayes shrinkage toward wafer global p_glob (pseudo-count m=16 px) for tiny inner rings
        prior_m = 16.0
        for b in range(self.radial_bins):
            mb = (bin_idx == b).to(valid.dtype) * valid
            nb = mb.sum(dim=(2, 3), keepdim=True)
            fb = (fail * mb).sum(dim=(2, 3), keepdim=True)
            pb = ((fb + prior_m * p_glob) / (nb + prior_m)).clamp(1e-4, 1.0 - 1e-4)
            p_map = p_map + pb * mb
        return torch.where(valid > 0.5, p_map, p_glob.expand_as(valid))

    def forward(self, raw_x: torch.Tensor):
        """raw_x: (B, 1, H, W) float in {0, 1, 2}. Returns (delta, logit_bg, valid, fail, p_bg)."""
        valid = (raw_x > 0.5).to(raw_x.dtype)
        fail = (raw_x > 1.5).to(raw_x.dtype)
        p_bg = self._compute_baseline_pbg(valid, fail)
        logit_bg = torch.log(p_bg / (1.0 - p_bg))
        f_cent = (fail - p_bg) * valid
        inp = torch.cat([valid, f_cent], dim=1)  # (B, 2, H, W)

        feats = []
        for k in range(4):
            xr = torch.rot90(inp, k, dims=(-2, -1)) if k > 0 else inp
            hr = self._causal_branch(xr)
            h = torch.rot90(hr, -k, dims=(-2, -1)) if k > 0 else hr
            feats.append(h)

        stacked = torch.stack(feats, dim=0)  # (4, B, C, H, W)
        f_mean = stacked.mean(dim=0)
        f_max = stacked.amax(dim=0)
        delta = self.head(torch.cat([f_mean, f_max], dim=1)) * valid
        # Strictly zero out delta on empty wafers (fail_sum == 0) for exact empty-wafer invariance
        non_empty = (fail.sum(dim=(2, 3), keepdim=True) > 0.5).to(delta.dtype)
        delta = delta * non_empty
        return delta, logit_bg, valid, fail, p_bg

    def systematic_channel(self, raw_x: torch.Tensor) -> torch.Tensor:
        """Return bounded systematic excess channel in [-1, 1], strictly 0 outside wafer and on empty wafers."""
        delta, _, valid, _, _ = self.forward(raw_x)
        return torch.tanh(delta * 0.5) * valid


def blindspot_bce_loss(delta, logit_bg, valid, fail):
    """Valid-mask-only BCE loss + baseline random-noise BCE for logging SNR gain."""
    logits = logit_bg + delta
    bce_map = F.binary_cross_entropy_with_logits(logits, fail, reduction="none")
    loss = (bce_map * valid).sum() / valid.sum().clamp_min(1.0)
    with torch.no_grad():
        base_map = F.binary_cross_entropy_with_logits(logit_bg.expand_as(fail), fail, reduction="none")
        base_loss = (base_map * valid).sum() / valid.sum().clamp_min(1.0)
    return loss, base_loss


def run_smoke_test(args):
    """Verify: 1) exact zero blindspot leakage inside (2*shift-1)^2 hole, 2) C4 equivariance, 3) empty-wafer=0, 4) finite grads."""
    print("=== CPU SMOKE TEST (C4BlindspotNet) ===")
    torch.manual_seed(0)
    m = C4BlindspotNet(width=args.width, shift=args.shift, radial_bins=args.radial_bins)
    m.eval()

    # 1. Exact blindspot zero-leakage test at center (48, 48)
    x = torch.ones(1, 1, 96, 96)
    x[:, :, 0:4, :] = 0.0
    x[:, :, :, 0:4] = 0.0
    # Put non-zero random head weights temporarily to test exact architectural blindspot
    with torch.no_grad():
        m.head[-1].weight.normal_(0, 0.1)
        m.head[-1].bias.zero_()
        # Set several fails far away so p_bg is non-zero
        x[0, 0, 10:20, 10:20] = 2.0
        # Perturb inside the 7x7 box around (48, 48) while keeping total fail count fixed (swap a pass/fail inside hole)
        x1 = x.clone()
        x2 = x.clone()
        x1[0, 0, 48, 48] = 2.0
        x1[0, 0, 46, 46] = 1.0
        x2[0, 0, 48, 48] = 1.0
        x2[0, 0, 46, 46] = 2.0
        d1 = m(x1)[0][0, 0, 48, 48].item()
        d2 = m(x2)[0][0, 0, 48, 48].item()
        assert abs(d1 - d2) < 1e-6, f"BLINDSPOT LEAKAGE DETECTED: d1={d1}, d2={d2}"
        print(f"  Zero-leakage in {2*args.shift-1}x{2*args.shift-1} hole: OK (|d1-d2|={abs(d1-d2):.2e})")

        # 2. Exact C4 rotation equivariance test
        xr = torch.rot90(x1, 1, dims=(-2, -1))
        out_orig = torch.rot90(m(x1)[0], 1, dims=(-2, -1))
        out_rot = m(xr)[0]
        c4_diff = (out_orig - out_rot).abs().max().item()
        assert c4_diff < 1e-5, f"C4 equivariance broken: max_diff={c4_diff}"
        print(f"  Exact C4 rotation equivariance: OK (max_diff={c4_diff:.2e})")

        # 3. Empty-wafer zero output test
        x_empty = torch.ones(2, 1, 96, 96)
        x_empty[:, :, :5, :] = 0.0
        d_empty = m(x_empty)[0].abs().max().item()
        assert d_empty == 0.0, f"Empty wafer non-zero: {d_empty}"
        print(f"  Empty-wafer exact zero output: OK (max={d_empty:.1f})")

    # 4. Forward/backward gradient check
    m.train()
    x_tr = torch.randint(1, 3, (8, 1, 96, 96)).float()
    delta, logit_bg, valid, fail, _ = m(x_tr)
    loss, base_loss = blindspot_bce_loss(delta, logit_bg, valid, fail)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    gn = max(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
    assert gn > 0.0, "Zero gradients!"
    params = sum(p.numel() for p in m.parameters())
    print(f"  Train step OK: params={params:,}, loss={loss.item():.4f} (base={base_loss.item():.4f}), max_grad={gn:.4f}")
    print("=== SMOKE TEST PASSED ===")


def train_blindspot(args):
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    ds = WM811K(args.cache, size=96, split_seed=0)
    fr_all = np.load(args.fail_ratio)

    # Use existing 100K random unlabeled subset (filtered to FR > 0.005 so empty wafers don't dilute BCE)
    sub_path = os.path.join(args.cache, "ver3", "ssl_subset_random.npy")
    if os.path.exists(sub_path):
        unlab = np.load(sub_path)
    else:
        rng0 = np.random.default_rng(0)
        unlab = rng0.choice(ds.unlabeled, size=min(100_000, len(ds.unlabeled)), replace=False)
    unlab = unlab[fr_all[unlab] > 0.005]
    if args.max_wafers > 0 and len(unlab) > args.max_wafers:
        unlab = np.random.default_rng(args.seed).choice(unlab, size=args.max_wafers, replace=False)
    unlab = np.sort(unlab)
    # Preload compact packed buffer (~57 MB for 25K wafers) into RAM to eliminate random HDD seeks
    packed_ram = np.array(ds.packed[unlab], copy=True)
    print(f"[Blindspot Train] Preloaded {len(unlab):,} non-empty unlabeled wafers ({packed_ram.nbytes/1e6:.1f} MB) | width={args.width} shift={args.shift} ep={args.epochs}", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = C4BlindspotNet(width=args.width, shift=args.shift, radial_bins=args.radial_bins).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_ep = len(unlab) // args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_ep))
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    os.makedirs(args.out_dir, exist_ok=True)
    r_tag = f"_r{args.radial_bins}" if args.radial_bins > 1 else ""
    ckpt_path = os.path.join(args.out_dir, f"blindspot_w{args.width}_s{args.shift}{r_tag}_e{args.epochs}.pt")
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    use_amp = device.type == "cuda"

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(unlab))
        tot_loss, tot_base = 0.0, 0.0
        for st in range(steps_per_ep):
            sub_p = perm[st * args.batch_size : (st + 1) * args.batch_size]
            p_t = torch.from_numpy(packed_ram[sub_p]).to(device, non_blocking=True)
            x = unpack2bit(p_t)
            # Random hflip (C4 rotations are already exact by architecture)
            flip = torch.rand(len(sub_p), device=device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                delta, logit_bg, valid, fail, _ = model(x)
                loss, base_loss = blindspot_bce_loss(delta, logit_bg, valid, fail)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += float(loss.item())
            tot_base += float(base_loss.item())

        avg_l = tot_loss / steps_per_ep
        avg_b = tot_base / steps_per_ep
        gain = avg_b - avg_l
        print(
            f"  ep={ep:02d}/{args.epochs} bce={avg_l:.5f} base_bce={avg_b:.5f} "
            f"info_gain={gain:+.5f} nats ({time.time()-t0:.1f}s)",
            flush=True,
        )

    payload = {"state_dict": model.state_dict(), "width": args.width, "shift": args.shift, "radial_bins": args.radial_bins, "params": params}
    torch.save(payload, ckpt_path)
    latest_path = os.path.join(args.out_dir, f"blindspot_w{args.width}_s{args.shift}{r_tag}_latest.pt")
    torch.save(payload, latest_path)
    print(f"[Saved] {ckpt_path} ({params:,} params, {time.time()-t0:.1f}s)", flush=True)
    return ckpt_path


def _load_font(size=12):
    for name in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


@torch.no_grad()
def eval_snr_and_visualize(args, ckpt_path: str):
    """Evaluate zero-label Blindspot SNR on all 17,295 Val wafers + render before/after sheet on high-FR FNs."""
    device = torch.device(args.device)
    ds = WM811K(args.cache, size=96, split_seed=0)
    dies_all = np.load(args.dies)[:, 2]
    fr_all = np.load(args.fail_ratio)

    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = C4BlindspotNet(width=ck["width"], shift=ck["shift"], radial_bins=ck.get("radial_bins", 1)).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()

    val_idx = ds.val
    y_val = ds.labels[val_idx]
    n = len(val_idx)
    bs = 512

    # Compute zero-label systematic scores per wafer
    score_top32 = np.zeros(n, dtype=np.float32)      # mean of top-32 positive delta on fail pixels
    score_pos_sum = np.zeros(n, dtype=np.float32)    # mean positive excess delta on fail pixels
    score_max = np.zeros(n, dtype=np.float32)        # max delta on fail pixels

    use_amp = device.type == "cuda"
    for i in range(0, n, bs):
        sub = val_idx[i : i + bs]
        x = ds.fetch(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            delta, _, valid, fail, _ = model(x)
        # Positive systematic excess strictly on fail pixels
        d_fail = F.relu(delta.float()) * fail.float()
        flat = d_fail.flatten(1)
        topk = torch.topk(flat, k=32, dim=1).values.mean(dim=1)
        score_top32[i : i + bs] = topk.cpu().numpy()
        score_pos_sum[i : i + bs] = (flat.sum(dim=1) / valid.float().flatten(1).sum(dim=1).clamp_min(1.0)).cpu().numpy()
        score_max[i : i + bs] = flat.amax(dim=1).cpu().numpy()

    is_def = (y_val != NONE_IDX).astype(np.int32)
    is_sc = y_val == SCRATCH_IDX
    is_none = y_val == NONE_IDX

    print("\n=== ZERO-LABEL BLINDSPOT SYSTEMATIC SCORE AUROC ON VAL (N=17,295) ===")
    for name, sc in [("Top32 ReLU(Delta) on fails", score_top32), ("Mean ReLU(Delta)/valid", score_pos_sum), ("Max Delta on fails", score_max)]:
        auc_all = roc_auc_score(is_def, sc)
        m_sc_n = is_sc | is_none
        auc_sc = roc_auc_score((y_val[m_sc_n] == SCRATCH_IDX).astype(int), sc[m_sc_n])
        print(f"  {name:28s} | Defect vs none AUROC = {auc_all:.4f} | Scratch vs none AUROC = {auc_sc:.4f}")

    # Check specifically on the 3-seed ensemble FN vs TN and High-FR FN!
    npz_path = r"C:\Users\HoMe\AppData\Roaming\orca\agy-sessions\a199de6b93e9ff9ec5f0b0b7a8aa726b\brain\382bca7e-b82b-44c7-ba8f-4a679c161a41\scratch\val_error_dissection.npz"
    if os.path.exists(npz_path):
        ed = np.load(npz_path)
        ens_prob = ed["ens_prob"]
        ens_pred = ens_prob.argmax(axis=1)
        fn_votes = ed["fn_votes"]
        p_none = ens_prob[:, NONE_IDX]

        fn_m = (y_val != NONE_IDX) & (ens_pred == NONE_IDX)
        tn_m = (y_val == NONE_IDX) & (ens_pred == NONE_IDX)
        m_fn_tn = fn_m | tn_m
        auc_fn_tn = roc_auc_score(fn_m[m_fn_tn].astype(int), score_top32[m_fn_tn])
        # High-FR (>12%) subset of FN vs TN
        hi_fr = fr_all[val_idx] >= 0.12
        m_hi = m_fn_tn & hi_fr
        auc_hi = roc_auc_score(fn_m[m_hi].astype(int), score_top32[m_hi])
        print(f"\n  On CNN-predicted 'none' (FN={fn_m.sum()} vs TN={tn_m.sum()}):")
        print(f"    Blindspot Top32 AUROC (all FN vs TN)        : {auc_fn_tn:.4f}")
        print(f"    Blindspot Top32 AUROC (High-FR>=12% FN vs TN): {auc_hi:.4f} (FN={(fn_m&hi_fr).sum()}, TN={(tn_m&hi_fr).sum()})")

        # Render side-by-side visual contact sheet of 12 top high-FR 3/3 FN wafers: Raw vs Blindspot Systematic Map
        fn3_hi = np.nonzero((fn_votes == 3) & (fr_all[val_idx] >= 0.10))[0]
        fn3_hi = fn3_hi[np.argsort(-p_none[fn3_hi])][:12]
        x_vis = ds.fetch(val_idx[fn3_hi], device)
        delta_vis = model(x_vis)[0].cpu().numpy()  # (12, 1, 96, 96)
        raw_vis = x_vis.cpu().numpy()

        # Build 4x6 grid (12 pairs: left=Raw, right=Blindspot ReLU(Delta)*fail heatmap)
        palette = np.array([[30, 30, 30], [43, 140, 190], [255, 234, 0]], dtype=np.uint8)
        scale = 2
        w_tile = 96 * scale
        pad = 10
        title_h = 34
        top_h = 34
        ncols = 6  # 3 pairs per row
        nrows = 4
        canvas = Image.new("RGB", (ncols * (w_tile + pad) + pad, nrows * (w_tile + title_h + pad) + top_h + pad), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        f_t = _load_font(11)
        f_s = _load_font(15)
        draw.text((pad, 8), "Blindspot Denoising on High-FR 3/3 Unanimous FN: Left=Raw Wafer, Right=Blindspot Excess ReLU(Delta)", fill=(0, 0, 0), font=f_s)

        for idx_k, vi in enumerate(fn3_hi):
            r = idx_k // 3
            c_pair = (idx_k % 3) * 2
            # Left tile: Raw
            x0 = pad + c_pair * (w_tile + pad)
            y0 = top_h + r * (w_tile + title_h + pad)
            gi = val_idx[vi]
            draw.multiline_text((x0, y0), f"RAW T:{CLASSES[y_val[vi]]}\nd={dies_all[gi]} FR={fr_all[gi]*100:.1f}%", fill=(0, 0, 0), font=f_t)
            rgb_raw = palette[np.clip(raw_vis[idx_k, 0].astype(int), 0, 2)]
            canvas.paste(Image.fromarray(rgb_raw).resize((w_tile, w_tile), Image.NEAREST), (x0, y0 + title_h))

            # Right tile: Blindspot heatmap (0=dark bg, valid=navy, positive delta=hot yellow/red)
            x1 = pad + (c_pair + 1) * (w_tile + pad)
            draw.multiline_text((x1, y0), f"BLINDSPOT Top32={score_top32[vi]:.2f}\nP(N)={p_none[vi]:.2f}", fill=(0, 0, 0), font=f_t)
            dv = np.clip(delta_vis[idx_k, 0], 0.0, 3.0) / 3.0
            valid_m = raw_vis[idx_k, 0] > 0.5
            hm = np.zeros((96, 96, 3), dtype=np.uint8)
            hm[~valid_m] = [30, 30, 30]
            # Smooth blue->red->yellow colormap on valid pixels
            hm[valid_m, 0] = np.clip(dv[valid_m] * 2.0, 0, 1) * 255
            hm[valid_m, 1] = np.clip((dv[valid_m] - 0.35) * 1.54, 0, 1) * 255
            hm[valid_m, 2] = np.clip((1.0 - dv[valid_m] * 1.5), 0, 1) * 120 + 20
            canvas.paste(Image.fromarray(hm).resize((w_tile, w_tile), Image.NEAREST), (x1, y0 + title_h))

        r_tag = f"_r{ck.get('radial_bins', 1)}" if ck.get("radial_bins", 1) > 1 else ""
        sheet_path = os.path.join(args.out_dir, f"sheet_blindspot_denoising{r_tag}.png")
        canvas.save(sheet_path)
        print(f"  Rendered denoising contact sheet: {sheet_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="C4-Equivariant Within-Wafer Blindspot Decomposition")
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--shift", type=int, default=4)
    p.add_argument("--radial_bins", type=int, default=1)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--max_wafers", type=int, default=25000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--fail_ratio", default=r"F:\umm_export\umm_records\wafer_cache\fail_ratio.npy")
    p.add_argument("--out_dir", default=r"F:\umm_export\capstone-WM-811K\results\blindspot_decompose")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke_test", action="store_true")
    p.add_argument("--eval_only", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test(a)
        return

    if a.eval_only:
        assert a.ckpt and os.path.exists(a.ckpt), f"Missing --ckpt: {a.ckpt}"
        eval_snr_and_visualize(a, a.ckpt)
        return

    ckpt_path = train_blindspot(a)
    eval_snr_and_visualize(a, ckpt_path)


if __name__ == "__main__":
    main()
