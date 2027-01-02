"""Shared helpers for novel unlabeled SSL Gate 1 experiments (Die-RG & Simple-Point).

Self-contained (zero imports from scripts/) so it syncs cleanly to Colab T4.
Strictly avoids eager loading of wm811k_96_packed.npy locally (always mmap_mode='r').
"""
import gzip
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wafer import die_grid as G
from wafer import models as wmodels
from wafer.data import NUM_CLASSES, unpack2bit
from wafer.engine import set_seed

if os.name == "nt":
    _PEAKMEM_DIR = os.path.join(ROOT, "research_notes", "2027-01-01_반쪽끼리_알아보기")
    if _PEAKMEM_DIR not in sys.path:
        sys.path.insert(0, _PEAKMEM_DIR)
    from peakmem import cap, peak  # noqa: F401
else:
    def cap(_gb):
        return None

    def peak():
        return (0.0, 0.0)

S = G.S  # 96
PROFILE = (1.75, 0.89, 0.73, 0.72, 0.68, 0.69, 0.71, 0.75, 0.90, 2.10, 0.83)


class MmapSizedWM811K:
    """Memory-mapped WM811K loader (never eagerly loads the 1.87 GB packed file)."""

    def __init__(self, cache, dies, size=96, split_seed=0):
        self.size = size
        self.packed = np.load(os.path.join(cache, f"wm811k_{size}_packed.npy"), mmap_mode="r")
        self.labels = np.load(os.path.join(cache, "wm811k_labels.npy"))
        self.hw = torch.from_numpy(np.load(dies)[:, :2].copy())
        assert len(self.hw) == len(self.packed) == len(self.labels)
        self.unlabeled = np.nonzero(self.labels < 0)[0]
        self.train, self.val, self.test = self._split(split_seed)
        self.last_hw = None

    def _split(self, seed):
        rng = np.random.default_rng(seed)
        tr, va, te = [], [], []
        for c in range(NUM_CLASSES):
            idx = rng.permutation(np.nonzero(self.labels == c)[0])
            n_tr = int(round(0.8 * len(idx)))
            n_va = int(round(0.1 * len(idx)))
            tr.append(idx[:n_tr])
            va.append(idx[n_tr:n_tr + n_va])
            te.append(idx[n_tr + n_va:])
        return np.concatenate(tr), np.concatenate(va), np.concatenate(te)

    def labeled_subset(self, frac, seed=0):
        if frac >= 1.0:
            return self.train
        rng = np.random.default_rng(seed)
        out = []
        for c in range(NUM_CLASSES):
            idx = rng.permutation(self.train[self.labels[self.train] == c])
            out.append(idx[:max(1, int(round(frac * len(idx))))])
        return np.concatenate(out)

    def fetch(self, idx, device):
        ix = np.asarray(idx)
        self.last_hw = self.hw[ix].to(device)
        arr = np.array(self.packed[ix], copy=True)
        return unpack2bit(torch.from_numpy(arr).to(device))


class StagedSubsetDataset:
    """Compact gzipped 100K subset loader for Colab T4 runs."""

    def __init__(self, stage_dir, prefix="rg_s0", size=96):
        self.size = size
        p_path = os.path.join(stage_dir, f"packed_{prefix}.bin.gz")
        h_path = os.path.join(stage_dir, f"hw_{prefix}.bin.gz")
        with gzip.open(p_path, "rb") as fh:
            self.packed = np.frombuffer(fh.read(), dtype=np.uint8).copy().reshape(-1, size, size // 4)
        with gzip.open(h_path, "rb") as fh:
            self.hw = torch.from_numpy(np.frombuffer(fh.read(), dtype=np.int64).copy().reshape(-1, 2))
        assert len(self.packed) == len(self.hw)
        self.indices = np.arange(len(self.hw), dtype=np.int64)
        self.last_hw = None

    def fetch(self, idx, device):
        ix = np.asarray(idx)
        self.last_hw = self.hw[ix].to(device)
        return unpack2bit(torch.from_numpy(self.packed[ix]).to(device))


def load_staged_y5(stage_dir, seed=0):
    """Load staged y5 evaluation wafers & metadata from gzipped files."""
    p_path = os.path.join(stage_dir, f"packed_y5_eval_s{seed}.bin.gz")
    m_path = os.path.join(stage_dir, f"meta_y5_eval_s{seed}.bin.gz")
    with gzip.open(p_path, "rb") as fh:
        packed_all = np.frombuffer(fh.read(), dtype=np.uint8).copy().reshape(-1, S, S // 4)
    with gzip.open(m_path, "rt", encoding="utf-8") as fh:
        meta = json.load(fh)
    n = len(meta["u_lab"])
    assert len(packed_all) == 2 * n
    return (
        packed_all[:n],
        packed_all[n:],
        np.asarray(meta["u_lab"], dtype=np.int64),
        np.asarray(meta["e_lab"], dtype=np.int64),
        np.asarray(meta["y5_blob"], dtype=np.float64),
    )


def center_grid(x, hw):
    """Extract active top-left (h, w) die grid as (B, 96, 96) float with {0,1,2}."""
    b, dev = len(x), x.device
    i = torch.arange(S, device=dev) * 2 + 1
    r = (i * S) // (2 * hw[:, :1])
    c = (i * S) // (2 * hw[:, 1:])
    idx = torch.arange(S, device=dev)
    in_r = (idx[None, :] < hw[:, :1]) & (r < S)
    in_c = (idx[None, :] < hw[:, 1:]) & (c < S)
    ok = in_r[:, :, None] & in_c[:, None, :]
    bi = torch.arange(b, device=dev)[:, None, None]
    vals = x[bi, 0, r.clamp(max=S - 1)[:, :, None], c.clamp(max=S - 1)[:, None, :]]
    return vals * ok.float()


def separate_struct(fail_mask):
    """Exact vectorized 8-connected CC >= 3 separator on (B, 96, 96) bool tensor."""
    f = fail_mask.float().unsqueeze(1)
    k3 = torch.ones((1, 1, 3, 3), device=fail_mask.device, dtype=f.dtype)
    nb = F.conv2d(f, k3, padding=1) - f
    branch = (f > 0.5) & (nb >= 1.5)
    near_branch = F.conv2d(branch.float(), k3, padding=1) > 0.5
    struct = ((f > 0.5) & (branch | near_branch)).squeeze(1)
    bg = fail_mask & (~struct)
    return struct, bg


def rad_chance(counts, avail, hw):
    """Vectorized Gumbel-top-k radial resampling of `counts` dies within `avail`."""
    b, dev = len(avail), avail.device
    yy, xx = G._coords(hw)
    prof = torch.tensor(PROFILE, device=dev, dtype=torch.float32).log()
    rad_bin = ((yy ** 2 + xx ** 2).sqrt() * 10).long().clamp(max=10)
    lw = prof[rad_bin]
    u = torch.rand(b, S, S, device=dev).clamp(1e-7, 1.0 - 1e-7)
    g = -torch.log(-torch.log(u))
    score = torch.where(avail, lw + g, torch.full_like(g, -1e9)).flatten(1)
    order = score.argsort(1, descending=True)
    rank = torch.empty_like(order)
    ar = torch.arange(S * S, device=dev).unsqueeze(0).expand(b, S * S)
    rank.scatter_(1, order, ar)
    cnt = counts.long().clamp(min=0)[:, None]
    return (rank < cnt).view_as(avail) & avail


def render_from_cells(fail_cells, ok_cells, hw):
    """Render die-grid binary fail/ok masks to (B, 1, 96, 96) with values {0,1,2}."""
    ok_px = G.to_pixels(ok_cells, hw)
    fail_px = G.to_pixels(fail_cells, hw) & ok_px
    return torch.where(ok_px, 1.0 + fail_px.float(), torch.zeros_like(ok_px, dtype=torch.float32)).unsqueeze(1)


def _count_components(bits, offsets):
    seen = set()
    n = 0
    for p in bits:
        if p in seen:
            continue
        n += 1
        stack = [p]
        seen.add(p)
        while stack:
            cur = stack.pop()
            cr, cc = cur
            for dr, dc in offsets:
                nxt = (cr + dr, cc + dc)
                if nxt in bits and nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return n


def build_simple_point_luts(device):
    """Build exact 256-entry (8, 4) digital topology lookup tables."""
    coords = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2)]
    n4_set = {(0, 1), (1, 0), (1, 2), (2, 1)}
    off8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    off4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    simple = torch.zeros(256, dtype=torch.bool)
    bridge = torch.zeros(256, dtype=torch.bool)

    for mask in range(256):
        ones = set()
        zeros = set()
        for bit, rc in enumerate(coords):
            if (mask >> bit) & 1:
                ones.add(rc)
            else:
                zeros.add(rc)
        t8 = _count_components(ones, off8)
        seen = set()
        t4 = 0
        for p in zeros:
            if p in seen:
                continue
            comp = []
            stack = [p]
            seen.add(p)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                cr, cc = cur
                for dr, dc in off4:
                    nxt = (cr + dr, cc + dc)
                    if nxt in zeros and nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if any(q in n4_set for q in comp):
                t4 += 1
        nb8 = len(ones)
        simple[mask] = (t8 == 1) and (t4 == 1) and (nb8 >= 2)
        bridge[mask] = (t8 >= 2) or (t4 >= 2)

    bit_kernel = torch.tensor(
        [[[[1.0, 2.0, 4.0], [8.0, 0.0, 16.0], [32.0, 64.0, 128.0]]]],
        dtype=torch.float32,
        device=device,
    )
    return simple.to(device), bridge.to(device), bit_kernel


def build_rzp_encoder(device):
    """Exact wmr131k_rzp encoder matching scripts/run_wafer_recl.py."""
    wmodels.USE_SA = False
    wmodels.SOFT_STEM = False
    wmodels.POOL_MODE = None
    wmodels.INPUT_DILATE = 0
    wmodels.IMAGENET = False
    enc = wmodels.build_model("wmr131k_rzp", 9)
    enc.fc = nn.Identity()
    return enc.to(device)


def build_projector(device):
    """Exact HybridSSLHeads projector (36 -> 256 -> 128)."""
    return nn.Sequential(
        nn.Linear(36, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Linear(256, 128),
    ).to(device)


def make_scheduler(opt, total_steps, warmup_steps):
    """Exact warmup + cosine scheduler matching run_spwnet_v2_tournament._make_scheduler."""
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    def _lr_lam(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * (step / max(1, warmup_steps))
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)


def _select_amp_dtype(device):
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def _make_scaler(enabled):
    if hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def compute_vicreg_twin_loss(enc, proj, v_all, valid, b_pair, temp=0.2, use_amp=False, amp_dtype=torch.float32):
    """Exact VICReg + 1-term Twin Margin loss matching run_hybrid_ssl (use_cmv=False)."""
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
        feat_all = enc(v_all)
        u_all = proj(feat_all).float()

    u_hn, u_plus, u_cb, u_pb = u_all.chunk(4, dim=0)
    u_a = torch.cat([u_hn, u_plus], dim=0)
    u_b = torch.cat([u_cb, u_pb], dim=0)
    l_inv = F.mse_loss(u_a, u_b)
    std_a = torch.sqrt(u_a.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
    std_b = torch.sqrt(u_b.var(dim=0, unbiased=False).clamp_min(0.0) + 1e-4)
    l_var = 0.5 * (F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean())
    n_emb, d_emb = u_a.shape
    ua_c = u_a - u_a.mean(dim=0, keepdim=True)
    ub_c = u_b - u_b.mean(dim=0, keepdim=True)
    cov_a = (ua_c.T @ ua_c) / max(n_emb - 1, 1)
    cov_b = (ub_c.T @ ub_c) / max(n_emb - 1, 1)
    l_cov = 0.5 * (
        (cov_a.pow(2).sum() - cov_a.diagonal().pow(2).sum())
        + (cov_b.pow(2).sum() - cov_b.diagonal().pow(2).sum())
    ) / d_emb

    z_hn = F.normalize(u_hn, dim=1, eps=1e-6)
    z_plus = F.normalize(u_plus, dim=1, eps=1e-6)
    z_cb = F.normalize(u_cb, dim=1, eps=1e-6)
    z_pb = F.normalize(u_pb, dim=1, eps=1e-6)
    pos_1 = (z_hn * z_cb).sum(dim=1)
    pos_2 = (z_plus * z_pb).sum(dim=1)
    neg_base = (z_hn * z_plus).sum(dim=1)
    twin_vec = F.softplus((neg_base - 0.5 * (pos_1 + pos_2)) / temp)
    l_twin = twin_vec[valid].mean() if valid.any() else twin_vec.mean() * 0.0

    loss = (l_inv + l_var + 0.04 * l_cov) + l_twin
    with torch.no_grad():
        ah1 = (pos_1 > (z_hn * z_pb).sum(dim=1)).float().mean()
        ah2 = (pos_2 > (z_plus * z_cb).sum(dim=1)).float().mean()
        acc_hard = float(0.5 * (ah1 + ah2))
    return loss, {
        "loss": float(loss.item()),
        "inv": float(l_inv.item()),
        "var": float(l_var.item()),
        "cov": float(l_cov.item()),
        "twin": float(l_twin.item()),
        "acc_hard": acc_hard,
    }


def pretrain_vicreg_twin(
    ds, sub, batch_fn, tag, seed, device, out_ckpt,
    ssl_epochs=50, batch_size=128, lr=1e-3, wd=1e-4, temp=0.2, grad_clip=1.0, no_resume=False,
):
    """Self-contained SSL pretraining loop matching run_hybrid_ssl.pretrain_hybrid."""
    set_seed(seed)
    enc = build_rzp_encoder(device)
    proj = build_projector(device)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = max(1, len(sub) // (2 * batch_size))
    total_steps = max(1, steps * ssl_epochs)
    sched = make_scheduler(opt, total_steps, min(5 * steps, total_steps // 5))

    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = _make_scaler(use_amp and amp_dtype == torch.float16)

    ckpt_path = out_ckpt + ".ckpt"
    start_ep = 1
    if os.path.exists(ckpt_path) and not no_resume:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        enc.load_state_dict(ck["enc"])
        proj.load_state_dict(ck["proj"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if scaler.is_enabled() and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        print(f"--- Resuming {tag} from ep {start_ep}/{ssl_epochs} ---", flush=True)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(sub)
    cursor = 0
    for _ in range((start_ep - 1) * steps):
        if cursor + batch_size > len(perm):
            perm = rng.permutation(sub)
            cursor = 0
        cursor += batch_size

    n_params = sum(p.numel() for p in enc.parameters())
    print(
        f"=== VICReg+Twin SSL [{tag}] wmr131k_rzp (params={n_params:,}, dim=36, "
        f"ep={ssl_epochs}, B_pair={batch_size}, steps={steps}, dev={device}, "
        f"dtype={str(amp_dtype).split('.')[-1]}) ===",
        flush=True,
    )

    last_stats = {}
    for ep in range(start_ep, ssl_epochs + 1):
        enc.train()
        proj.train()
        t0 = time.time()
        acc = {k: 0.0 for k in ("loss", "inv", "var", "cov", "twin", "acc_hard")}

        for s in range(steps):
            if cursor + batch_size > len(perm):
                perm = rng.permutation(sub)
                cursor = 0
            batch_idx = np.sort(perm[cursor:cursor + batch_size])
            cursor += batch_size

            x = ds.fetch(batch_idx, device)
            v_all, _, _, valid = batch_fn(x, ds.last_hw)
            loss, st = compute_vicreg_twin_loss(
                enc, proj, v_all, valid, batch_size, temp=temp, use_amp=use_amp, amp_dtype=amp_dtype,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={s}: {st}")

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(params, grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(params, grad_clip)
                opt.step()
            sched.step()

            for k in acc:
                acc[k] += st[k]

        dt = time.time() - t0
        last_stats = {k: round(v / steps, 4) for k, v in acc.items()}
        last_stats["epoch"] = ep
        last_stats["sec"] = round(dt, 1)
        print(
            f"[{tag} wmr131k_rzp] ep {ep:02d}/{ssl_epochs} loss={last_stats['loss']:.4f} "
            f"(inv={last_stats['inv']:.4f} var={last_stats['var']:.4f} twin={last_stats['twin']:.4f}) "
            f"ah={last_stats['acc_hard']:.3f} {dt:.1f}s",
            flush=True,
        )

        os.makedirs(os.path.dirname(os.path.abspath(out_ckpt)), exist_ok=True)
        tmp_ck = ckpt_path + ".tmp"
        torch.save(
            {
                "epoch": ep,
                "enc": enc.state_dict(),
                "proj": proj.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                "stats": last_stats,
            },
            tmp_ck,
        )
        os.replace(tmp_ck, ckpt_path)

    enc_sd = {k: v.cpu() for k, v in enc.state_dict().items()}
    tmp_out = out_ckpt + ".tmp"
    torch.save(enc_sd, tmp_out)
    os.replace(tmp_out, out_ckpt)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"--- Saved encoder -> {out_ckpt} ({len(enc_sd)} tensors) ---", flush=True)
    return last_stats
