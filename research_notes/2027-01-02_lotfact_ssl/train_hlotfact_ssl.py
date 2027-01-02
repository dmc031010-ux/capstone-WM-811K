"""H-LotFact (LotFact-SSL v3) Pretrainer: Hierarchical Product-Lot-Wafer Factorization.

Single-wafer encoder training from strictly-unlabeled intact lots (m >= 8).
ZERO hand-drawn synthetic defects, ZERO labels during pretraining, ZERO sibling NT-Xent.
Does NOT modify wafer/models.py; wraps untouched resnet18 or wmr131k_rzp.

Spatial decoder targets (4, 24, 24):
  ch0: p_lot_24      (L_plot,     w=1.5, masked BCE)
  ch1: delta_lot_24  (L_dlot,     w=2.0, masked BCE)
  ch2: m_spor_lot_24 (L_spor_lot, w=1.5, masked 0.5*BCE(pw=4)+0.5*SoftDice)
  ch3: m_exc_prod_24 (L_exc_prod, w=1.5, masked 0.5*BCE(pw=3)+0.5*SoftDice)

Global head (13 dims attached directly to global embedding h):
  g0: has_spor_lot (0.3), g1: is_thin_lot (0.3, pw=2), g2: has_exc_prod (0.3), g3: is_lot_sys (0.3),
  g4:7: p_lot_3z (0.5), g7:10: delta_lot_3z (0.8), g10:13: self_exc_3z (0.8)  [L_glob w=1.5]

Optional lightweight D4 self-contrastive (--w_self > 0, default 0.0):
  Symmetric NT-Xent (tau=0.2) + 0.1 * VICReg variance on independent D4 views of SAME wafer.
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


class HLotFactWrapper(nn.Module):
    """Non-invasive hierarchical factorization wrapper (no fpn_p2 shortcut on ResNet18)."""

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
                nn.Conv2d(32, 4, 1),
            )
            self.glob_head = nn.Linear(36, 13)
            self.proj = nn.Sequential(
                nn.Linear(36, 128, bias=False),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Linear(128, 128),
            )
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
                nn.Conv2d(32, 4, 1),
            )
            self.glob_head = nn.Linear(512, 13)
            self.proj = nn.Sequential(
                nn.Linear(512, 512, bias=False),
                nn.BatchNorm1d(512),
                nn.GELU(),
                nn.Linear(512, 128),
            )
        else:
            raise ValueError(f"Unsupported arch: {arch!r}")

    def forward(
        self,
        x_in: torch.Tensor,
        need_dec: bool = True,
        need_proj: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if self.arch == "wmr131k_rzp":
            f6, f12, _, _ = self.encoder.body(x_in)
            h = self.encoder.norm(self.encoder.zpool(f6, x_in))
            p = self.proj(h) if need_proj else None
            if not need_dec:
                return p, None, None
            s12 = torch.cat([F.interpolate(f6, size=(12, 12), mode="bilinear", align_corners=False), f12], dim=1)
            return p, self.dec(s12), self.glob_head(h)
        else:
            e = self.encoder
            t = e.maxpool(e.relu(e.bn1(e.conv1(x_in))))
            t = e.layer1(t)
            f12 = e.layer2(t)
            f6 = e.layer3(f12)
            f3 = e.layer4(f6)
            h = torch.flatten(e.avgpool(f3), 1)
            p = self.proj(h) if need_proj else None
            if not need_dec:
                return p, None, None
            u6 = F.interpolate(self.fpn_p4(f3), size=(6, 6), mode="bilinear", align_corners=False) + self.fpn_p3(f6)
            return p, self.dec(u6), self.glob_head(h)


_ZONE_CACHE: dict[str, torch.Tensor] = {}


def _get_radial_zones_24(device: torch.device) -> torch.Tensor:
    key = str(device)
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


def _masked_bce_dice(logit: torch.Tensor, target: torch.Tensor, v24: torch.Tensor, pos_weight: float) -> tuple[torch.Tensor, torch.Tensor]:
    dev = logit.device
    v_sum = v24.sum().clamp_min(1.0)
    pw = torch.tensor(pos_weight, device=dev, dtype=torch.float32)
    l_bce = (F.binary_cross_entropy_with_logits(logit, target, pos_weight=pw, reduction="none") * v24).sum() / v_sum
    prob = torch.sigmoid(logit) * v24
    pos_mask = (target * v24).sum(dim=(1, 2, 3)) > 0.5
    if pos_mask.any():
        pr = prob[pos_mask]
        tg = (target * v24)[pos_mask]
        inter = (pr * tg).sum(dim=(1, 2, 3))
        denom = pr.sum(dim=(1, 2, 3)) + tg.sum(dim=(1, 2, 3)) + 1e-5
        l_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    else:
        l_dice = prob.sum() * 0.0
    return 0.5 * l_bce + 0.5 * l_dice, pos_mask.float()


def compute_hlotfact_loss(
    dec: torch.Tensor,
    g_logits: torch.Tensor,
    x_in: torch.Tensor,
    tgt4: torch.Tensor,
    aux_flags: torch.Tensor,
    self_exc_3z: torch.Tensor,
    p_a1: torch.Tensor | None = None,
    p_a2: torch.Tensor | None = None,
    w_plot: float = 1.5,
    w_dlot: float = 2.0,
    w_spor_lot: float = 1.5,
    w_exc_prod: float = 1.5,
    w_glob: float = 1.5,
    w_self: float = 0.0,
    tau: float = 0.2,
    w_var: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    dec = dec.float()
    g_logits = g_logits.float()
    tgt4 = tgt4.float()
    aux_flags = aux_flags.float()
    self_exc_3z = self_exc_3z.float()
    dev = dec.device

    v24 = (F.max_pool2d((x_in.float() > 0.25).float(), 4) > 0.5).float()
    v_sum = v24.sum().clamp_min(1.0)
    zones = _get_radial_zones_24(dev)

    t_plot = tgt4[:, 0:1]
    t_dlot = tgt4[:, 1:2]
    t_spor = tgt4[:, 2:3]
    t_exc = tgt4[:, 3:4]

    l_plot = (F.binary_cross_entropy_with_logits(dec[:, 0:1], t_plot, reduction="none") * v24).sum() / v_sum
    l_dlot = (F.binary_cross_entropy_with_logits(dec[:, 1:2], t_dlot, reduction="none") * v24).sum() / v_sum
    l_spor_lot, has_spor_lot = _masked_bce_dice(dec[:, 2:3], t_spor, v24, pos_weight=4.0)
    l_exc_prod, has_exc_prod = _masked_bce_dice(dec[:, 3:4], t_exc, v24, pos_weight=3.0)

    is_thin_lot = aux_flags[:, 0]
    is_lot_sys = aux_flags[:, 1]
    zv = zones * v24
    z_den = zv.sum(dim=(2, 3)).clamp_min(1.0)
    z_valid = (zv.sum(dim=(2, 3)) > 0.5).float()
    zv_sum = z_valid.sum().clamp_min(1.0)
    plot_3z = (t_plot * zv).sum(dim=(2, 3)) / z_den
    dlot_3z = (t_dlot * zv).sum(dim=(2, 3)) / z_den

    pw_thin = torch.tensor(2.0, device=dev, dtype=torch.float32)
    l_g_spor = F.binary_cross_entropy_with_logits(g_logits[:, 0], has_spor_lot)
    l_g_thin = F.binary_cross_entropy_with_logits(g_logits[:, 1], is_thin_lot, pos_weight=pw_thin)
    l_g_exc = F.binary_cross_entropy_with_logits(g_logits[:, 2], has_exc_prod)
    l_g_sys = F.binary_cross_entropy_with_logits(g_logits[:, 3], is_lot_sys)
    l_g_p3z = (F.binary_cross_entropy_with_logits(g_logits[:, 4:7], plot_3z, reduction="none") * z_valid).sum() / zv_sum
    l_g_d3z = (F.binary_cross_entropy_with_logits(g_logits[:, 7:10], dlot_3z, reduction="none") * z_valid).sum() / zv_sum
    l_g_s3z = (F.binary_cross_entropy_with_logits(g_logits[:, 10:13], self_exc_3z, reduction="none") * z_valid).sum() / zv_sum
    l_glob = (
        0.3 * l_g_spor + 0.3 * l_g_thin + 0.3 * l_g_exc + 0.3 * l_g_sys
        + 0.5 * l_g_p3z + 0.8 * l_g_d3z + 0.8 * l_g_s3z
    )

    total = w_plot * l_plot + w_dlot * l_dlot + w_spor_lot * l_spor_lot + w_exc_prod * l_exc_prod + w_glob * l_glob
    l_self_val = 0.0
    cos_self_val = 0.0
    z_std_val = 0.0

    if w_self > 0.0 and p_a1 is not None and p_a2 is not None:
        pa1 = p_a1.float()
        pa2 = p_a2.float()
        z1 = F.normalize(pa1, dim=1)
        z2 = F.normalize(pa2, dim=1)
        B = z1.shape[0]
        logits = (z1 @ z2.T) / tau
        lab = torch.arange(B, device=dev)
        l_ntx = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
        std1 = torch.sqrt(pa1.var(dim=0, unbiased=False) + 1e-4)
        std2 = torch.sqrt(pa2.var(dim=0, unbiased=False) + 1e-4)
        l_var = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())
        l_self = l_ntx + w_var * l_var
        total = total + w_self * l_self
        l_self_val = float(l_self.item())
        cos_self_val = float((z1 * z2).sum(dim=1).mean().item())
        z_std_val = float(std1.mean().item())

    return total, {
        "loss": float(total.item()),
        "l_plot": float(l_plot.item()),
        "l_dlot": float(l_dlot.item()),
        "l_spor_lot": float(l_spor_lot.item()),
        "l_exc_prod": float(l_exc_prod.item()),
        "l_glob": float(l_glob.item()),
        "l_self": l_self_val,
        "cos_pos_self": cos_self_val,
        "z_std": z_std_val,
    }


def make_scheduler(opt, total_steps: int, warmup_steps: int):
    def lr_lam(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lam)


def run_smoke(arch: str):
    for w_self in (0.0, 0.25):
        print(f"[smoke] arch={arch} w_self={w_self} on CPU...", flush=True)
        set_seed(0)
        dev = torch.device("cpu")
        model = HLotFactWrapper(arch).to(dev)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        B = 16
        x_raw = to_input(torch.randint(0, 3, (B, 1, 96, 96)).float())
        tgt4 = torch.cat([
            torch.rand(B, 2, 24, 24),
            (torch.rand(B, 2, 24, 24) < 0.08).float(),
        ], dim=1)
        aux = torch.randint(0, 2, (B, 2)).float()
        se3z = torch.rand(B, 3)

        g1 = torch.randint(0, 8, (B,))
        x1 = apply_d4(x_raw, g1)
        t1 = apply_d4(tgt4, g1)
        need_p = (w_self > 0.0)
        p1, d1, gl1 = model(x1, need_dec=True, need_proj=need_p)
        assert d1.shape == (B, 4, 24, 24), d1.shape
        assert gl1.shape == (B, 13), gl1.shape
        p2 = None
        if need_p:
            g2 = torch.randint(0, 8, (B,))
            p2, _, _ = model(apply_d4(x_raw, g2), need_dec=False, need_proj=True)
            assert p1.shape == (B, 128) and p2.shape == (B, 128)
        else:
            assert p1 is None

        loss, st = compute_hlotfact_loss(d1, gl1, x1, t1, aux, se3z, p1, p2, w_self=w_self)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        zero_enc = [
            n for n, p in model.encoder.named_parameters()
            if not n.startswith("fc.") and (p.grad is None or float(p.grad.abs().sum()) == 0.0)
        ]
        assert not zero_enc, f"Zero grads on encoder params (w_self={w_self}): {zero_enc}"
        opt.step()

        sd = {k: v.cpu() for k, v in model.encoder.state_dict().items() if not k.startswith("fc.")}
        fresh = build_model(arch, NUM_CLASSES, in_ch=1)
        res = fresh.load_state_dict(sd, strict=False)
        assert set(res.missing_keys) == {"fc.weight", "fc.bias"} and not res.unexpected_keys, res
        print(f"  PASS w_self={w_self} stats={st} reload_missing={res.missing_keys}", flush=True)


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
    pk = np.load(f"{pfx}_packed.npy", mmap_mode="r")
    tg = np.load(f"{pfx}_targets.npy", mmap_mode="r")
    af = np.load(f"{pfx}_aux_flags.npy")
    se = np.load(f"{pfx}_self_exc_3z.npy")
    N = len(af)
    B = args.batch_size
    steps = N // B
    need_self = (args.w_self > 0.0)

    model = HLotFactWrapper(args.arch).to(dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = make_scheduler(opt, total_steps=args.epochs * steps, warmup_steps=args.warmup_epochs * steps)
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    tag = args.tag or f"hlotfact_v3_{args.arch}_s{args.seed}"
    ckpt_path = os.path.join(args.ckpt_dir, f"{tag}_e{args.epochs}.pt")
    log_path = os.path.join(args.out_dir, f"{tag}_train_log.jsonl")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    print(
        f"=== [H-LotFact v3] tag={tag} arch={args.arch} N={N:,} B={B} steps/ep={steps} "
        f"epochs={args.epochs} w_self={args.w_self} amp={args.amp_dtype} cl={args.channels_last} "
        f"save_ep={sorted(save_epochs)} seed={args.seed} ===",
        flush=True,
    )
    rng = np.random.default_rng(args.seed + 2000)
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
                x_np = np.array(pk[idx], copy=True)
                t_np = np.array(tg[idx], copy=True)
                a_np = af[idx].astype(np.float32)
                s_np = se[idx].astype(np.float32)

                with torch.no_grad():
                    x_raw = to_input(unpack2bit(torch.from_numpy(x_np).to(dev, non_blocking=True)))
                    tgt4 = torch.from_numpy(t_np).to(dev, non_blocking=True).float()
                    tgt4[:, 0:2] = tgt4[:, 0:2] / 255.0
                    aux = torch.from_numpy(a_np).to(dev, non_blocking=True)
                    se3z = torch.from_numpy(s_np).to(dev, non_blocking=True)

                    g1 = torch.randint(0, 8, (B,), device=dev)
                    x1 = apply_d4(x_raw, g1)
                    t1 = apply_d4(tgt4, g1)
                    if args.channels_last:
                        x1 = x1.to(memory_format=torch.channels_last)
                    if need_self:
                        g2 = torch.randint(0, 8, (B,), device=dev)
                        x2 = apply_d4(x_raw, g2)
                        if args.channels_last:
                            x2 = x2.to(memory_format=torch.channels_last)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    p1, d1, gl1 = model(x1, need_dec=True, need_proj=need_self)
                    p2 = None
                    if need_self:
                        p2, _, _ = model(x2, need_dec=False, need_proj=True)
                loss, stats = compute_hlotfact_loss(
                    d1, gl1, x1, t1, aux, se3z, p1, p2,
                    w_plot=args.w_plot, w_dlot=args.w_dlot, w_spor_lot=args.w_spor_lot,
                    w_exc_prod=args.w_exc_prod, w_glob=args.w_glob, w_self=args.w_self,
                    tau=args.tau, w_var=args.w_var,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep={ep} step={st_i}: {stats}")

                if use_scaler:
                    scaler.scale(loss).backward()
                    sb = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= sb:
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
                extra = f" self={row['l_self']:.3f} cos_s={row['cos_pos_self']:.3f} zstd={row['z_std']:.3f}" if need_self else ""
                print(
                    f"  ep={ep:02d}/{args.epochs} ({row['sec']:4.1f}s) "
                    f"loss={row['loss']:.4f} plot={row['l_plot']:.4f} dlot={row['l_dlot']:.4f} "
                    f"spor={row['l_spor_lot']:.4f} exc={row['l_exc_prod']:.4f} glob={row['l_glob']:.4f}"
                    f"{extra} peak={peak()[0]:.2f}GB",
                    flush=True,
                )
            if ep in save_epochs:
                _save_encoder(os.path.join(args.ckpt_dir, f"{tag}_e{ep}.pt"))

    meta_path = os.path.join(args.out_dir, f"{tag}_train_summary.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "tag": tag,
                "arch": args.arch,
                "seed": args.seed,
                "prefix": args.prefix,
                "N": int(N),
                "epochs": args.epochs,
                "batch_size": B,
                "w_self": args.w_self,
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
    p.add_argument("--prefix", default="hlotfact_v3_200k_s0")
    p.add_argument("--ckpt_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--amp_dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--channels_last", action="store_true")
    p.add_argument("--save_epochs", default="10,20,30")
    p.add_argument("--w_plot", type=float, default=1.5)
    p.add_argument("--w_dlot", type=float, default=2.0)
    p.add_argument("--w_spor_lot", type=float, default=1.5)
    p.add_argument("--w_exc_prod", type=float, default=1.5)
    p.add_argument("--w_glob", type=float, default=1.5)
    p.add_argument("--w_self", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--w_var", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ram_cap_gb", type=float, default=3.5)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        run_smoke(args.arch)
    else:
        train(args)


if __name__ == "__main__":
    main()
