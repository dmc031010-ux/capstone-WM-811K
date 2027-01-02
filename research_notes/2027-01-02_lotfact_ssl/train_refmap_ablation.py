"""Step 1 Reference-Map Ablation Trainer: Self vs Prod vs Lot (identical 1-ch mask + has/thin objective).

Single changed variable: --arm in {self, prod, lot}, selecting channel {0, 1, 2} from refmap_100k_s0.
Identical 100K uniform random unlabeled wafers, identical ResNet18 encoder + FPN(layer3+layer4) 1-ch decoder
+ 2-dim glob_head(has_mask, is_thin), identical optimizer/schedule/D4 augmentation.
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
for _p in (ROOT, HERE, PEAKMEM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wafer.data import NUM_CLASSES, unpack2bit
from wafer.engine import set_seed
from wafer.models import build_model, to_input
from train_hlotfact_ssl import DEFAULT_DATA_DIR, DEFAULT_OUT_DIR, apply_d4, make_scheduler

try:
    from peakmem import cap, peak
except Exception:
    def cap(_gb):
        return None
    def peak():
        return (0.0, 0.0)

ARM_TO_CH = {"self": 0, "prod": 1, "lot": 2}


class RefMapWrapper(nn.Module):
    def __init__(self, arch: str = "resnet18"):
        super().__init__()
        self.arch = arch
        self.encoder = build_model(arch, NUM_CLASSES, in_ch=1)
        if arch == "resnet18":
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
                nn.Conv2d(32, 1, 1),
            )
            self.glob_head = nn.Linear(512, 2)
        else:
            raise ValueError(arch)

    def forward(self, x_in: torch.Tensor):
        e = self.encoder
        t = e.maxpool(e.relu(e.bn1(e.conv1(x_in))))
        t = e.layer1(t)
        f12 = e.layer2(t)
        f6 = e.layer3(f12)
        f3 = e.layer4(f6)
        h = torch.flatten(e.avgpool(f3), 1)
        u6 = F.interpolate(self.fpn_p4(f3), size=(6, 6), mode="bilinear", align_corners=False) + self.fpn_p3(f6)
        return self.dec(u6), self.glob_head(h)


def compute_loss(dec: torch.Tensor, g_logits: torch.Tensor, x_in: torch.Tensor, tgt1: torch.Tensor, is_thin: torch.Tensor):
    dec = dec.float()
    g_logits = g_logits.float()
    tgt1 = tgt1.float()
    is_thin = is_thin.float()
    dev = dec.device

    v24 = (F.max_pool2d((x_in.float() > 0.25).float(), 4) > 0.5).float()
    v_sum = v24.sum().clamp_min(1.0)
    pw = torch.tensor(4.0, device=dev, dtype=torch.float32)
    l_bce = (F.binary_cross_entropy_with_logits(dec, tgt1, pos_weight=pw, reduction="none") * v24).sum() / v_sum

    prob = torch.sigmoid(dec) * v24
    pos_mask = (tgt1 * v24).sum(dim=(1, 2, 3)) > 0.5
    if pos_mask.any():
        pr = prob[pos_mask]
        tg = (tgt1 * v24)[pos_mask]
        inter = (pr * tg).sum(dim=(1, 2, 3))
        denom = pr.sum(dim=(1, 2, 3)) + tg.sum(dim=(1, 2, 3)) + 1e-5
        l_dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    else:
        l_dice = prob.sum() * 0.0
    l_mask = 0.5 * l_bce + 0.5 * l_dice

    has_mask = pos_mask.float()
    pw_thin = torch.tensor(2.0, device=dev, dtype=torch.float32)
    l_has = F.binary_cross_entropy_with_logits(g_logits[:, 0], has_mask)
    l_thin = F.binary_cross_entropy_with_logits(g_logits[:, 1], is_thin, pos_weight=pw_thin)
    l_glob = 0.5 * l_has + 0.5 * l_thin

    total = 1.5 * l_mask + 1.0 * l_glob
    return total, {
        "loss": float(total.item()),
        "l_mask": float(l_mask.item()),
        "l_glob": float(l_glob.item()),
        "pos_frac": float(has_mask.mean().item()),
    }


def run_smoke(arch: str):
    print(f"[smoke] RefMapWrapper arch={arch} on CPU...", flush=True)
    set_seed(0)
    m = RefMapWrapper(arch)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    B = 16
    x = to_input(torch.randint(0, 3, (B, 1, 96, 96)).float())
    t = (torch.rand(B, 1, 24, 24) < 0.08).float()
    th = torch.randint(0, 2, (B,)).float()
    dec, gl = m(x)
    assert dec.shape == (B, 1, 24, 24) and gl.shape == (B, 2)
    loss, st = compute_loss(dec, gl, x, t, th)
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    zero_enc = [n for n, p in m.encoder.named_parameters() if not n.startswith("fc.") and (p.grad is None or float(p.grad.abs().sum()) == 0.0)]
    assert not zero_enc, f"Zero encoder grads: {zero_enc}"
    opt.step()
    sd = {k: v.cpu() for k, v in m.encoder.state_dict().items() if not k.startswith("fc.")}
    fresh = build_model(arch, NUM_CLASSES, in_ch=1)
    res = fresh.load_state_dict(sd, strict=False)
    assert set(res.missing_keys) == {"fc.weight", "fc.bias"} and not res.unexpected_keys, res
    print(f"[smoke] PASS stats={st} reload_missing={res.missing_keys}", flush=True)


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

    ch = ARM_TO_CH[args.arm]
    pfx = os.path.join(args.data_dir, args.prefix)
    pk = np.load(f"{pfx}_packed.npy", mmap_mode="r")
    ms = np.load(f"{pfx}_masks.npy", mmap_mode="r")
    th_all = np.load(f"{pfx}_thin.npy")[:, ch].copy()
    N = len(th_all)
    B = args.batch_size
    steps = N // B

    model = RefMapWrapper(args.arch).to(dev)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = make_scheduler(opt, total_steps=args.epochs * steps, warmup_steps=args.warmup_epochs * steps)

    tag = args.tag or f"refmap_{args.arm}_{args.arch}_s{args.seed}"
    save_epochs = set()
    if args.save_epochs:
        save_epochs = {int(tok.strip()) for tok in args.save_epochs.split(",") if tok.strip()}
    save_epochs.add(args.epochs)
    ckpt_path = os.path.join(args.ckpt_dir, f"{tag}_e{args.epochs}.pt")
    log_path = os.path.join(args.out_dir, f"{tag}_train_log.jsonl")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"=== [RefMap Ablation] arm={args.arm} (ch={ch}) tag={tag} N={N:,} B={B} steps/ep={steps} ep={args.epochs} seed={args.seed} ===", flush=True)
    rng = np.random.default_rng(args.seed + 3000)
    t0 = time.time()
    history = []

    with open(log_path, "w", encoding="utf-8") as log_fh:
        for ep in range(1, args.epochs + 1):
            model.train()
            ep_t0 = time.time()
            perm = rng.permutation(N)
            acc = {}
            for st_i in range(steps):
                idx = perm[st_i * B:(st_i + 1) * B]
                x_np = np.array(pk[idx], copy=True)
                m_np = np.array(ms[idx, ch], copy=True)
                t_np = th_all[idx].astype(np.float32)

                with torch.no_grad():
                    x_raw = to_input(unpack2bit(torch.from_numpy(x_np).to(dev, non_blocking=True)))
                    m_raw = torch.from_numpy(m_np).to(dev, non_blocking=True).unsqueeze(1).float()
                    is_thin = torch.from_numpy(t_np).to(dev, non_blocking=True)
                    g1 = torch.randint(0, 8, (B,), device=dev)
                    x1 = apply_d4(x_raw, g1)
                    m1 = apply_d4(m_raw, g1)
                    if args.channels_last:
                        x1 = x1.to(memory_format=torch.channels_last)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    dec, gl = model(x1)
                loss, stats = compute_loss(dec, gl, x1, m1, is_thin)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at ep={ep} step={st_i}: {stats}")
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
            if ep in (1, 2, 3, 5, args.epochs) or ep in save_epochs:
                print(
                    f"  ep={ep:02d}/{args.epochs} ({row['sec']:4.1f}s) "
                    f"loss={row['loss']:.4f} mask={row['l_mask']:.4f} glob={row['l_glob']:.4f} "
                    f"pos={row['pos_frac']:.3f} peak={peak()[0]:.2f}GB",
                    flush=True,
                )
            if ep in save_epochs:
                ep_p = os.path.join(args.ckpt_dir, f"{tag}_e{ep}.pt")
                enc_sd = {k: v.detach().contiguous().cpu() for k, v in model.encoder.state_dict().items() if not k.startswith("fc.")}
                torch.save(enc_sd, ep_p)
                print(f"  [ckpt] saved -> {ep_p}", flush=True)

    with open(os.path.join(args.out_dir, f"{tag}_train_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "tag": tag, "arm": args.arm, "arch": args.arch, "seed": args.seed,
                "prefix": args.prefix, "N": int(N), "epochs": args.epochs, "batch_size": B,
                "ckpt_path": ckpt_path, "elapsed_sec": round(time.time() - t0, 1),
                "peak_ram_gb": round(peak()[0], 3), "final_ep": history[-1],
            },
            fh, indent=2,
        )
    print(f"[DONE] saved -> {ckpt_path} ({time.time()-t0:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["resnet18"], default="resnet18")
    p.add_argument("--arm", choices=["self", "prod", "lot"], default="lot")
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--prefix", default="refmap_100k_s0")
    p.add_argument("--ckpt_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--amp_dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--channels_last", action="store_true")
    p.add_argument("--save_epochs", default="")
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
