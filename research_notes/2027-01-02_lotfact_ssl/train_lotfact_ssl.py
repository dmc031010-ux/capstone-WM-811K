"""LotFact-SSL Pretrainer: Lot-Factorization & Polarity-Split Same-Lot Twin SSL.

Single-wafer encoder training from strictly-unlabeled intact lots (m >= 8).
ZERO hand-drawn synthetic defects, ZERO labels during pretraining.
Does NOT modify wafer/models.py; wraps untouched wmr131k_rzp or resnet18.

Loss = 1.0 * L_twin + 2.0 * L_sys + 1.5 * L_spor
  - L_sys  : masked BCE predicting leave-one-out sibling map p_sib_24
  - L_spor : masked 0.5*BCE(pos_weight=4) + 0.5*SoftDice predicting max-pooled sporadic innovation mask
  - L_twin : self NT-Xent + consistent-sibling NT-Xent (0.5) + divergent-sibling hinge repulsion (2.0, in denom) + VICReg var (0.1)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
for _p in (ROOT, PEAKMEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wafer.data import NUM_CLASSES, unpack2bit
from wafer.engine import set_seed
from wafer.models import build_model, to_input

try:
    from peakmem import cap, peak
except Exception:
    def cap(_gb):
        return None
    def peak():
        return (0.0, 0.0)

DEFAULT_DATA_DIR = r"F:\umm_export\umm_models\wafer_cache\lotfact_ssl"
DEFAULT_OUT_DIR = r"F:\umm_export\capstone-WM-811K\results\lotfact_ssl"


def apply_d4(x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Apply per-sample D4 group element g in {0..7} to (B, C, H, W).
    g = 4 * flip + k, where flip in {0,1} (horizontal flip) and k in {0,1,2,3} (rot90 count).
    Works identically on both 96x96 wafer maps and 24x24 spatial targets!
    """
    out = x.clone()
    flip = g >= 4
    if flip.any():
        out[flip] = out[flip].flip(-1)
    k = g % 4
    for kv in (1, 2, 3):
        m = k == kv
        if m.any():
            out[m] = torch.rot90(out[m], k=kv, dims=(-2, -1))
    return out


class LotFactWrapper(nn.Module):
    """Non-invasive wrapper around wmr131k_rzp or resnet18."""

    def __init__(self, arch: str):
        super().__init__()
        self.arch = arch
        self.encoder = build_model(arch, NUM_CLASSES, in_ch=1)
        if arch == "wmr131k_rzp":
            self.dec = nn.Sequential(
                nn.Conv2d(72 + 56, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Upsample(size=(24, 24), mode="bilinear", align_corners=False),
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 2, 1),
            )
            self.proj = nn.Sequential(
                nn.Linear(36, 128, bias=False),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Linear(128, 128),
            )
            self.glob_head = nn.Linear(36, 5)
        elif arch == "resnet18":
            self.fpn_p4 = nn.Conv2d(512, 128, 1, bias=False)
            self.fpn_p3 = nn.Conv2d(256, 128, 1, bias=False)
            self.dec = nn.Sequential(
                nn.Conv2d(128, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Upsample(size=(12, 12), mode="bilinear", align_corners=False),
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Upsample(size=(24, 24), mode="bilinear", align_corners=False),
                nn.Conv2d(32, 2, 1),
            )
            self.proj = nn.Sequential(
                nn.Linear(512, 512, bias=False),
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Linear(512, 128),
            )
            self.glob_head = nn.Linear(512, 5)
        else:
            raise ValueError(f"Unsupported arch: {arch!r}")

    def forward(self, x_in: torch.Tensor, need_dec: bool = True) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if self.arch == "wmr131k_rzp":
            f6, f12, _, _ = self.encoder.body(x_in)
            h = self.encoder.norm(self.encoder.zpool(f6, x_in))
            p = self.proj(h)
            if not need_dec:
                return p, None, None
            s12 = torch.cat([F.interpolate(f6, size=(12, 12), mode="bilinear", align_corners=False), f12], dim=1)
            logits24 = self.dec(s12)
            g_logits = self.glob_head(h)
            return p, logits24, g_logits
        else:
            e = self.encoder
            t = e.maxpool(e.relu(e.bn1(e.conv1(x_in))))
            t = e.layer1(t)
            f12 = e.layer2(t)
            f6 = e.layer3(f12)
            f3 = e.layer4(f6)
            h = torch.flatten(e.avgpool(f3), 1)
            p = self.proj(h)
            if not need_dec:
                return p, None, None
            u6 = F.interpolate(self.fpn_p4(f3), size=(6, 6), mode="bilinear", align_corners=False) + self.fpn_p3(f6)
            logits24 = self.dec(u6)
            g_logits = self.glob_head(h)
            return p, logits24, g_logits


_ZONE_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _get_radial_zones_24(device: torch.device) -> torch.Tensor:
    key = (str(device), 24)
    z = _ZONE_CACHE.get(key)
    if z is None:
        coords = (torch.arange(24, device=device, dtype=torch.float32) + 0.5) / 12.0 - 1.0
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        r = torch.sqrt(xx * xx + yy * yy)
        z = torch.stack([
            (r < 0.45).float(),
            ((r >= 0.45) & (r < 0.78)).float(),
            (r >= 0.78).float(),
        ], dim=0).unsqueeze(0)  # (1, 3, 24, 24)
        _ZONE_CACHE[key] = z
    return z


def compute_lotfact_loss(
    p_a1: torch.Tensor,
    p_a2: torch.Tensor,
    p_b1: torch.Tensor,
    dec_a1: torch.Tensor,
    dec_b1: torch.Tensor,
    g_a1: torch.Tensor,
    g_b1: torch.Tensor,
    x_a1: torch.Tensor,
    x_b1: torch.Tensor,
    psib_a: torch.Tensor,
    minnov_a: torch.Tensor,
    psib_b: torch.Tensor,
    minnov_b: torch.Tensor,
    is_thin_a: torch.Tensor,
    ptype: torch.Tensor,
    tau: float = 0.2,
    w_twin: float = 1.0,
    w_sys: float = 2.0,
    w_spor: float = 1.5,
    w_glob: float = 1.0,
    w_sib_pos: float = 0.5,
    w_div: float = 2.0,
    w_var: float = 0.1,
    pos_weight_spor: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    # Cast all loss calculations to fp32 for AMP stability
    p_a1 = p_a1.float()
    p_a2 = p_a2.float()
    p_b1 = p_b1.float()
    dec_a1 = dec_a1.float()
    dec_b1 = dec_b1.float()
    g_a1 = g_a1.float()
    g_b1 = g_b1.float()
    is_thin_a = is_thin_a.float()
    B = p_a1.shape[0]
    dev = p_a1.device
    zones = _get_radial_zones_24(dev)

    # 1. L_sys, L_spor & L_glob on both a1 and b1
    def spatial_and_glob_losses(dec, g_logits, x_in, psib, minnov, is_thin):
        v24 = (F.max_pool2d((x_in.float() > 0.25).float(), 4) > 0.5).float()
        v_sum = v24.sum().clamp_min(1.0)
        ls = dec[:, 0:1]
        lp = dec[:, 1:2]
        tgt_s = psib.float()
        tgt_p = minnov.float()

        bce_s = F.binary_cross_entropy_with_logits(ls, tgt_s, reduction="none")
        l_sys = (bce_s * v24).sum() / v_sum

        pw = torch.tensor(pos_weight_spor, device=dev, dtype=torch.float32)
        bce_p = F.binary_cross_entropy_with_logits(lp, tgt_p, pos_weight=pw, reduction="none")
        l_bce_p = (bce_p * v24).sum() / v_sum

        prob_p = torch.sigmoid(lp) * v24
        pos_mask = (tgt_p * v24).sum(dim=(1, 2, 3)) > 0.5
        if pos_mask.any():
            pr = prob_p[pos_mask]
            tg = (tgt_p * v24)[pos_mask]
            inter = (pr * tg).sum(dim=(1, 2, 3))
            denom = pr.sum(dim=(1, 2, 3)) + tg.sum(dim=(1, 2, 3)) + 1e-5
            l_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
        else:
            l_dice = prob_p.sum() * 0.0
        l_spor = 0.5 * l_bce_p + 0.5 * l_dice

        # Global lot-attribute head attached directly to global embedding h (layer4 / zpool)
        has_spor = pos_mask.float()
        l_has_spor = F.binary_cross_entropy_with_logits(g_logits[:, 0], has_spor)
        pw_thin = torch.tensor(2.0, device=dev, dtype=torch.float32)
        l_is_thin = F.binary_cross_entropy_with_logits(g_logits[:, 1], is_thin, pos_weight=pw_thin)
        zv = zones * v24  # (B, 3, 24, 24)
        z_den = zv.sum(dim=(2, 3)).clamp_min(1.0)
        psib_3z = (tgt_s * zv).sum(dim=(2, 3)) / z_den
        z_valid = (zv.sum(dim=(2, 3)) > 0.5).float()
        l_3zone = (F.binary_cross_entropy_with_logits(g_logits[:, 2:5], psib_3z, reduction="none") * z_valid).sum() / z_valid.sum().clamp_min(1.0)
        l_glob = 0.5 * l_has_spor + 0.5 * l_is_thin + 1.0 * l_3zone
        return l_sys, l_spor, l_glob

    is_thin_b = torch.zeros_like(is_thin_a)
    sys_a, spor_a, glob_a = spatial_and_glob_losses(dec_a1, g_a1, x_a1, psib_a, minnov_a, is_thin_a)
    sys_b, spor_b, glob_b = spatial_and_glob_losses(dec_b1, g_b1, x_b1, psib_b, minnov_b, is_thin_b)
    l_sys = 0.5 * (sys_a + sys_b)
    l_spor = 0.5 * (spor_a + spor_b)
    l_glob = 0.5 * (glob_a + glob_b)

    # 2. L_twin: Polarity-split same-lot contrastive + VICReg variance guard
    z_a1 = F.normalize(p_a1, dim=1)
    z_a2 = F.normalize(p_a2, dim=1)
    z_b1 = F.normalize(p_b1, dim=1)

    is_div = (ptype == 1)
    is_sib_pos = (ptype >= 2)

    # Self NT-Xent (symmetric), explicitly appending the same-lot divergent hard negative into z_a1's denominator
    logits_12 = (z_a1 @ z_a2.T) / tau  # (B, B)
    logits_21 = logits_12.T
    labels_self = torch.arange(B, device=dev)
    cos_ab = (z_a1 * z_b1).sum(dim=1)  # (B,)
    # Mask non-divergent pairs with -1e4 so only ptype==1 enters the hard-negative denom slot
    div_logit_col = torch.where(is_div, cos_ab / tau, torch.full_like(cos_ab, -1e4)).unsqueeze(1)
    logits_12_ext = torch.cat([logits_12, div_logit_col], dim=1)
    l_self = 0.5 * (
        F.cross_entropy(logits_12_ext, labels_self)
        + F.cross_entropy(logits_21, labels_self)
    )

    # Consistent-sibling NT-Xent (Stratum 2 & 3 only)
    if is_sib_pos.any():
        logits_ab = (z_a1[is_sib_pos] @ z_b1.T) / tau  # (Ns, B)
        tgt_ab = torch.nonzero(is_sib_pos, as_tuple=False).squeeze(1)
        l_sib_pos = F.cross_entropy(logits_ab, tgt_ab)
        cos_pos_sib = float(cos_ab[is_sib_pos].mean().item())
    else:
        l_sib_pos = z_a1.sum() * 0.0
        cos_pos_sib = 0.0

    # Divergent hard-negative repulsion (Stratum 1 only, margin=0.0)
    if is_div.any():
        l_div = F.relu(cos_ab[is_div] - 0.0).pow(2).mean()
        cos_div_neg = float(cos_ab[is_div].mean().item())
    else:
        l_div = z_a1.sum() * 0.0
        cos_div_neg = 0.0

    # VICReg variance guard on pre-normalized projector outputs
    std_a1 = torch.sqrt(p_a1.var(dim=0, unbiased=False) + 1e-4)
    std_a2 = torch.sqrt(p_a2.var(dim=0, unbiased=False) + 1e-4)
    std_b1 = torch.sqrt(p_b1.var(dim=0, unbiased=False) + 1e-4)
    l_var = (F.relu(1.0 - std_a1).mean() + F.relu(1.0 - std_a2).mean() + F.relu(1.0 - std_b1).mean()) / 3.0

    l_twin = l_self + w_sib_pos * l_sib_pos + w_div * l_div + w_var * l_var
    total = w_twin * l_twin + w_sys * l_sys + w_spor * l_spor + w_glob * l_glob

    stats = {
        "loss": float(total.item()),
        "l_twin": float(l_twin.item()),
        "l_self": float(l_self.item()),
        "l_sib_pos": float(l_sib_pos.item()),
        "l_div": float(l_div.item()),
        "l_var": float(l_var.item()),
        "l_sys": float(l_sys.item()),
        "l_spor": float(l_spor.item()),
        "l_glob": float(l_glob.item()),
        "cos_pos_self": float((z_a1 * z_a2).sum(dim=1).mean().item()),
        "cos_pos_sib": cos_pos_sib,
        "cos_div_neg": cos_div_neg,
        "z_std": float(std_a1.mean().item()),
    }
    return total, stats


def make_scheduler(opt, total_steps: int, warmup_steps: int):
    def lr_lam(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)


def run_smoke(arch: str, data_dir: str, prefix: str):
    print(f"[smoke] testing arch={arch} on CPU...", flush=True)
    set_seed(0)
    dev = torch.device("cpu")
    model = LotFactWrapper(arch).to(dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    ap_path = os.path.join(data_dir, f"{prefix}_anchor_packed.npy")
    use_real = os.path.exists(ap_path)
    if use_real:
        ap = np.load(ap_path, mmap_mode="r")
        bp = np.load(os.path.join(data_dir, f"{prefix}_pair_packed.npy"), mmap_mode="r")
        aps = np.load(os.path.join(data_dir, f"{prefix}_anchor_psib.npy"), mmap_mode="r")
        amn = np.load(os.path.join(data_dir, f"{prefix}_anchor_minnov.npy"), mmap_mode="r")
        bps = np.load(os.path.join(data_dir, f"{prefix}_pair_psib.npy"), mmap_mode="r")
        bmn = np.load(os.path.join(data_dir, f"{prefix}_pair_minnov.npy"), mmap_mode="r")
        pt = np.load(os.path.join(data_dir, f"{prefix}_pair_type.npy"))
        thin_path = os.path.join(data_dir, f"{prefix}_anchor_is_thin.npy")
        thin_arr = np.load(thin_path) if os.path.exists(thin_path) else np.zeros_like(pt)
        idx = np.arange(16)
        xa_raw = to_input(unpack2bit(torch.from_numpy(np.array(ap[idx], copy=True))))
        xb_raw = to_input(unpack2bit(torch.from_numpy(np.array(bp[idx], copy=True))))
        psib_a = torch.from_numpy(np.array(aps[idx], copy=True)).unsqueeze(1).float() / 255.0
        minn_a = torch.from_numpy(np.array(amn[idx], copy=True)).unsqueeze(1).float()
        psib_b = torch.from_numpy(np.array(bps[idx], copy=True)).unsqueeze(1).float() / 255.0
        minn_b = torch.from_numpy(np.array(bmn[idx], copy=True)).unsqueeze(1).float()
        is_thin_a = torch.from_numpy(thin_arr[idx].astype(np.float32))
        ptype = torch.from_numpy(pt[idx].astype(np.int64))
    else:
        B = 16
        xa_raw = to_input(torch.randint(0, 3, (B, 1, 96, 96)).float())
        xb_raw = to_input(torch.randint(0, 3, (B, 1, 96, 96)).float())
        psib_a = torch.rand(B, 1, 24, 24)
        minn_a = (torch.rand(B, 1, 24, 24) < 0.05).float()
        psib_b = torch.rand(B, 1, 24, 24)
        minn_b = (torch.rand(B, 1, 24, 24) < 0.05).float()
        is_thin_a = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=torch.float32)
        ptype = torch.tensor([1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], dtype=torch.long)

    for step in range(2):
        g1 = torch.randint(0, 8, (len(ptype),))
        g2 = torch.randint(0, 8, (len(ptype),))
        g3 = torch.randint(0, 8, (len(ptype),))
        xa1 = apply_d4(xa_raw, g1)
        xa2 = apply_d4(xa_raw, g2)
        xb1 = apply_d4(xb_raw, g3)
        psa1 = apply_d4(psib_a, g1)
        mna1 = apply_d4(minn_a, g1)
        psb1 = apply_d4(psib_b, g3)
        mnb1 = apply_d4(minn_b, g3)

        p_a1, d_a1, g_a1 = model(xa1, need_dec=True)
        p_a2, _, _ = model(xa2, need_dec=False)
        p_b1, d_b1, g_b1 = model(xb1, need_dec=True)
        assert p_a1.shape == (len(ptype), 128)
        assert d_a1.shape == (len(ptype), 2, 24, 24)
        assert g_a1.shape == (len(ptype), 5) and g_b1.shape == (len(ptype), 5)
        loss, st = compute_lotfact_loss(
            p_a1, p_a2, p_b1, d_a1, d_b1, g_a1, g_b1, xa1, xb1, psa1, mna1, psb1, mnb1, is_thin_a, ptype
        )
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            zero_enc = [
                n for n, p in model.encoder.named_parameters()
                if not n.startswith("fc.") and (p.grad is None or float(p.grad.abs().sum()) == 0.0)
            ]
            assert not zero_enc, f"Zero gradients on encoder params: {zero_enc}"
        opt.step()
        print(f"  step={step+1} real={use_real} {st}", flush=True)

    # Check clean encoder save/reload parity
    sd = {k: v.cpu() for k, v in model.encoder.state_dict().items() if not k.startswith("fc.")}
    fresh = build_model(arch, NUM_CLASSES, in_ch=1)
    res = fresh.load_state_dict(sd, strict=False)
    print(f"  reload check: missing={res.missing_keys} unexpected={res.unexpected_keys}", flush=True)
    assert set(res.missing_keys) == {"fc.weight", "fc.bias"} and not res.unexpected_keys
    print(f"[smoke] PASS arch={arch} params_enc={sum(p.numel() for p in model.encoder.parameters()):,} "
          f"params_total={sum(p.numel() for p in model.parameters()):,}", flush=True)


def train(args):
    if args.ram_cap_gb > 0:
        cap(args.ram_cap_gb)
    set_seed(args.seed)
    dev = torch.device(args.device)
    use_amp = (dev.type == "cuda")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    save_epochs = set()
    if args.save_epochs:
        save_epochs = {int(tok.strip()) for tok in args.save_epochs.split(",") if tok.strip()}
    save_epochs.add(args.epochs)

    pfx = os.path.join(args.data_dir, args.prefix)
    # Keep dataset arrays mmap'd to avoid extra RAM spikes; total size ~690 MB
    ap = np.load(f"{pfx}_anchor_packed.npy", mmap_mode="r")
    bp = np.load(f"{pfx}_pair_packed.npy", mmap_mode="r")
    aps = np.load(f"{pfx}_anchor_psib.npy", mmap_mode="r")
    amn = np.load(f"{pfx}_anchor_minnov.npy", mmap_mode="r")
    bps = np.load(f"{pfx}_pair_psib.npy", mmap_mode="r")
    bmn = np.load(f"{pfx}_pair_minnov.npy", mmap_mode="r")
    pt = np.load(f"{pfx}_pair_type.npy")
    thin_path = f"{pfx}_anchor_is_thin.npy"
    thin_arr = np.load(thin_path) if os.path.exists(thin_path) else np.zeros_like(pt)
    if not os.path.exists(thin_path):
        print(f"[warn] {thin_path} not found, defaulting anchor_is_thin to zeros", flush=True)
    N = len(pt)
    B = args.batch_size
    steps = N // B

    model = LotFactWrapper(args.arch).to(dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = make_scheduler(opt, total_steps=args.epochs * steps, warmup_steps=args.warmup_epochs * steps)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tag = args.tag or f"lotfact_{args.arch}_s{args.seed}"
    ckpt_path = os.path.join(args.ckpt_dir, f"{tag}_e{args.epochs}.pt")
    log_path = os.path.join(args.out_dir, f"{tag}_train_log.jsonl")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    print(
        f"=== [LotFact-SSL] tag={tag} arch={args.arch} N={N:,} B={B} steps/ep={steps} "
        f"epochs={args.epochs} lr={args.lr} amp={args.amp_dtype} cl={args.channels_last} "
        f"save_ep={sorted(save_epochs)} seed={args.seed} dev={dev} ===",
        flush=True,
    )
    rng = np.random.default_rng(args.seed + 1000)
    t0 = time.time()
    history = []

    def _save_encoder(path: str):
        enc_sd = {k: v.detach().contiguous().cpu() for k, v in model.encoder.state_dict().items() if not k.startswith("fc.")}
        torch.save(enc_sd, path)
        print(f"  [ckpt] saved contiguous encoder -> {path}", flush=True)

    with open(log_path, "w", encoding="utf-8") as log_fh:
        for ep in range(1, args.epochs + 1):
            model.train()
            ep_t0 = time.time()
            perm = rng.permutation(N)
            acc = {}
            for st_i in range(steps):
                idx = perm[st_i * B:(st_i + 1) * B]
                xa_np = np.array(ap[idx], copy=True)
                xb_np = np.array(bp[idx], copy=True)
                aps_np = np.array(aps[idx], copy=True)
                amn_np = np.array(amn[idx], copy=True)
                bps_np = np.array(bps[idx], copy=True)
                bmn_np = np.array(bmn[idx], copy=True)
                pt_np = pt[idx].astype(np.int64)
                thin_np = thin_arr[idx].astype(np.float32)

                with torch.no_grad():
                    xa_raw = to_input(unpack2bit(torch.from_numpy(xa_np).to(dev, non_blocking=True)))
                    xb_raw = to_input(unpack2bit(torch.from_numpy(xb_np).to(dev, non_blocking=True)))
                    psib_a = torch.from_numpy(aps_np).to(dev, non_blocking=True).unsqueeze(1).float() / 255.0
                    minn_a = torch.from_numpy(amn_np).to(dev, non_blocking=True).unsqueeze(1).float()
                    psib_b = torch.from_numpy(bps_np).to(dev, non_blocking=True).unsqueeze(1).float() / 255.0
                    minn_b = torch.from_numpy(bmn_np).to(dev, non_blocking=True).unsqueeze(1).float()
                    is_thin_a = torch.from_numpy(thin_np).to(dev, non_blocking=True)
                    ptype = torch.from_numpy(pt_np).to(dev, non_blocking=True)

                    g1 = torch.randint(0, 8, (B,), device=dev)
                    g2 = torch.randint(0, 8, (B,), device=dev)
                    g3 = torch.randint(0, 8, (B,), device=dev)
                    xa1 = apply_d4(xa_raw, g1)
                    xa2 = apply_d4(xa_raw, g2)
                    xb1 = apply_d4(xb_raw, g3)
                    if args.channels_last:
                        xa1 = xa1.to(memory_format=torch.channels_last)
                        xa2 = xa2.to(memory_format=torch.channels_last)
                        xb1 = xb1.to(memory_format=torch.channels_last)
                    psa1 = apply_d4(psib_a, g1)
                    mna1 = apply_d4(minn_a, g1)
                    psb1 = apply_d4(psib_b, g3)
                    mnb1 = apply_d4(minn_b, g3)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    p_a1, d_a1, g_a1 = model(xa1, need_dec=True)
                    p_a2, _, _ = model(xa2, need_dec=False)
                    p_b1, d_b1, g_b1 = model(xb1, need_dec=True)
                loss, stats = compute_lotfact_loss(
                    p_a1, p_a2, p_b1, d_a1, d_b1, g_a1, g_b1, xa1, xb1, psa1, mna1, psb1, mnb1, is_thin_a, ptype,
                    tau=args.tau, w_twin=args.w_twin, w_sys=args.w_sys, w_spor=args.w_spor,
                    w_glob=args.w_glob, w_sib_pos=args.w_sib_pos, w_div=args.w_div, w_var=args.w_var,
                    pos_weight_spor=args.pos_weight_spor,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep={ep} step={st_i}: {stats}")

                if use_scaler:
                    scaler.scale(loss).backward()
                    scale_before = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= scale_before:
                        sched.step()
                else:
                    loss.backward()
                    opt.step()
                    sched.step()

                for k, v in stats.items():
                    acc[k] = acc.get(k, 0.0) + v

            row = {"ep": ep, "sec": round(time.time() - ep_t0, 1), "lr": round(opt.param_groups[0]["lr"], 6)}
            for k, v in acc.items():
                row[k] = round(v / steps, 4)
            history.append(row)
            log_fh.write(json.dumps(row) + "\n")
            log_fh.flush()

            if ep == 1 or ep == 2 or ep % 5 == 0 or ep == args.epochs or ep in save_epochs:
                print(
                    f"  ep={ep:02d}/{args.epochs} ({row['sec']:4.1f}s) "
                    f"loss={row['loss']:.4f} twin={row['l_twin']:.3f} sys={row['l_sys']:.4f} spor={row['l_spor']:.4f} "
                    f"glob={row['l_glob']:.4f} cos_s={row['cos_pos_self']:.3f} cos_p={row['cos_pos_sib']:.3f} "
                    f"cos_n={row['cos_div_neg']:.3f} zstd={row['z_std']:.3f} peak={peak()[0]:.2f}GB",
                    flush=True,
                )
            if ep in save_epochs:
                ep_path = os.path.join(args.ckpt_dir, f"{tag}_e{ep}.pt")
                _save_encoder(ep_path)

    meta_path = os.path.join(args.out_dir, f"{tag}_train_summary.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "tag": tag,
                "arch": args.arch,
                "seed": args.seed,
                "prefix": args.prefix,
                "epochs": args.epochs,
                "batch_size": B,
                "amp_dtype": args.amp_dtype,
                "channels_last": bool(args.channels_last),
                "save_epochs": sorted(save_epochs),
                "ckpt_path": ckpt_path,
                "elapsed_sec": round(time.time() - t0, 1),
                "peak_ram_gb": round(peak()[0], 3),
                "final_ep": history[-1],
                "ep2": history[1] if len(history) >= 2 else None,
            },
            fh,
            indent=2,
        )
    print(f"[DONE] saved encoder -> {ckpt_path} ({time.time() - t0:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["wmr131k_rzp", "resnet18"], required=True)
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--prefix", default="lotfact_100k_s0")
    p.add_argument("--ckpt_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--amp_dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--channels_last", action="store_true")
    p.add_argument("--save_epochs", default="")
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--w_twin", type=float, default=1.0)
    p.add_argument("--w_sys", type=float, default=2.0)
    p.add_argument("--w_spor", type=float, default=1.5)
    p.add_argument("--w_glob", type=float, default=1.0)
    p.add_argument("--w_sib_pos", type=float, default=0.5)
    p.add_argument("--w_div", type=float, default=2.0)
    p.add_argument("--w_var", type=float, default=0.1)
    p.add_argument("--pos_weight_spor", type=float, default=4.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ram_cap_gb", type=float, default=3.5)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        run_smoke(args.arch, args.data_dir, args.prefix)
    else:
        train(args)


if __name__ == "__main__":
    main()
