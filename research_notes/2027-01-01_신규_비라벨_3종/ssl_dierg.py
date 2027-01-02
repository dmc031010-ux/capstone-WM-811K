"""Candidate 1: Physical Die-Scale Renormalization SSL (dierg_RG).

Coarsens real unlabeled defect wafers onto smaller target die grids using:
  - exact Boolean-OR ONLY on minimal 1D curves/bridges/endpoints (thin_struct)
  - density-preserving stochastic coarsening on thick interiors & background
  - exact count-matched radial resampling for coarse hard negatives (n_coarse)
Zero synthetic defect drawings; self-contained for Colab T4.
usage: ssl_dierg.py <RG|RG0> <seed> [--smoke out.pt] [--stage_dir dir] [--out path.pt]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [ROOT, HERE]

import numpy as np
import torch
import torch.nn.functional as F

from common_novel import (
    MmapSizedWM811K,
    S,
    StagedSubsetDataset,
    build_projector,
    build_rzp_encoder,
    build_simple_point_luts,
    center_grid,
    compute_vicreg_twin_loss,
    peak,
    pretrain_vicreg_twin,
    rad_chance,
    render_from_cells,
    separate_struct,
)
from wafer import augment as A
from wafer import die_grid as G
from wafer.models import to_input
from wafer.selfsup import V3

CACHE = r"F:\umm_export\umm_models\wafer_cache"
DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
MIN_BLOB = 14

_TOPO_CACHE = {}


def _get_topo(device):
    key = str(device)
    if key not in _TOPO_CACHE:
        k3 = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32)
        k5 = torch.ones((1, 1, 5, 5), device=device, dtype=torch.float32)
        _TOPO_CACHE[key] = (k3, k5)
    return _TOPO_CACHE[key]


def coarsen_maps(struct_m, bg_m, ok_m, hw, hw_c):
    """Minimal 1D-curve Boolean-OR + thick-interior & bg density-preserving coarsening."""
    b, dev = len(hw), hw.device
    k3, k5 = _get_topo(dev)
    h, w = hw[:, :1], hw[:, 1:]
    hc, wc = hw_c[:, :1], hw_c[:, 1:]

    sf = struct_m.float().unsqueeze(1)
    nb8 = F.conv2d(sf, k3, padding=1).squeeze(1) - struct_m.float()
    cnt5 = F.conv2d(sf, k5, padding=2).squeeze(1)
    thin_struct = struct_m & (nb8 <= 2.5) & (cnt5 <= 5.5)
    thick_struct = struct_m & (~thin_struct)

    ar = torch.arange(S, device=dev)
    r = ar[None, :, None].expand(b, S, S)
    c = ar[None, None, :].expand(b, S, S)
    in_fine = (r < h[:, :, None]) & (c < w[:, :, None])
    rc = (r * hc[:, :, None]) // h[:, :, None]
    cc = (c * wc[:, :, None]) // w[:, :, None]
    idx_flat = torch.where(in_fine, rc * S + cc, torch.full_like(rc, S * S)).flatten(1)

    n_bins = S * S + 1
    ok_c = torch.zeros(b, n_bins, device=dev, dtype=torch.float32)
    ok_c.scatter_reduce_(1, idx_flat, ok_m.float().flatten(1), reduce="amax", include_self=True)
    ok_c = ok_c[:, :S * S].view(b, S, S) > 0.5

    thin_c = torch.zeros(b, n_bins, device=dev, dtype=torch.float32)
    thin_c.scatter_reduce_(1, idx_flat, thin_struct.float().flatten(1), reduce="amax", include_self=True)
    thin_c = (thin_c[:, :S * S].view(b, S, S) > 0.5) & ok_c

    ok_cnt = torch.zeros(b, n_bins, device=dev, dtype=torch.float32)
    ok_cnt.scatter_add_(1, idx_flat, ok_m.float().flatten(1))
    ok_cnt_c = ok_cnt[:, :S * S].view(b, S, S).clamp(min=1.0)

    rest_sum = torch.zeros(b, n_bins, device=dev, dtype=torch.float32)
    rest_sum.scatter_add_(1, idx_flat, (thick_struct | bg_m).float().flatten(1))
    rest_rate_c = rest_sum[:, :S * S].view(b, S, S) / ok_cnt_c

    # Budget-conserving scaling: preserve 1D OR connectivity while matching fine fail ratio
    fr_f = (struct_m | bg_m).sum((1, 2)).float() / ok_m.sum((1, 2)).clamp(min=1).float()
    target_c = (fr_f * ok_cnt_c.new_tensor(1.0) * ok_c.sum((1, 2)).float()).round()
    budget = (target_c - thin_c.sum((1, 2)).float()).clamp(min=0.0)
    avail = ok_c & (~thin_c)
    sum_r = (rest_rate_c * avail.float()).sum((1, 2)).clamp(min=1e-6)
    scale = (budget / sum_r).clamp(max=1.5)[:, None, None]
    rest_c = (torch.rand(b, S, S, device=dev) < (rest_rate_c * scale).clamp(max=1.0)) & avail
    return thin_c | rest_c, thin_c, ok_c, thin_struct


def dierg_views(x, hw):
    """Build (n, p, v_n, v_p) views with fine<->coarse physical die-scale pairs."""
    hw = G.drawing_grid(hw, "die")
    v = center_grid(x, hw)
    ok = v > 0.5
    f_map = v > 1.5
    struct, bg = separate_struct(f_map)
    b, dev = len(x), x.device

    s = 1.30 + torch.rand(b, device=dev) * 0.90
    hw_c = torch.maximum(torch.full_like(hw, 16), (hw.float() / s[:, None]).floor().long())
    small = hw.min(dim=1).values < 24
    hw_c = torch.where(small[:, None], hw, hw_c)

    p_fine_cells = struct | rad_chance(bg.sum((1, 2)), ok & (~struct), hw)
    p_coarse_cells, thin_c, ok_c, thin_struct = coarsen_maps(struct, bg, ok, hw, hw_c)

    # Exact count-matched radial hard negatives on both fine and coarse grids
    n_fine_cells = rad_chance(p_fine_cells.sum((1, 2)), ok, hw)
    n_coarse_cells = rad_chance(p_coarse_cells.sum((1, 2)), ok_c, hw_c)

    p_fine = render_from_cells(p_fine_cells, ok, hw)
    n_fine = render_from_cells(n_fine_cells, ok, hw)
    p_coarse = render_from_cells(p_coarse_cells, ok_c, hw_c)
    n_coarse = render_from_cells(n_coarse_cells, ok_c, hw_c)

    swap = torch.rand(b, 1, 1, 1, device=dev) < 0.5
    n_a = torch.where(swap, n_coarse, n_fine)
    p_a = torch.where(swap, p_coarse, p_fine)
    n_b = torch.where(swap, n_fine, n_coarse)
    p_b = torch.where(swap, p_fine, p_coarse)

    fr = f_map.sum((1, 2)).float() / ok.sum((1, 2)).clamp(min=1).float()
    valid = (struct.sum((1, 2)) >= 6) & (fr < 0.40)

    meta = {
        "struct": struct,
        "thin_struct": thin_struct,
        "thin_c": thin_c,
        "p_fine_cells": p_fine_cells,
        "p_coarse_cells": p_coarse_cells,
        "n_coarse_cells": n_coarse_cells,
        "p_fine": p_fine,
        "p_coarse": p_coarse,
        "n_coarse": n_coarse,
        "ok": ok,
        "ok_c": ok_c,
    }
    return (n_a, p_a, n_b, p_b), valid, meta


@torch.no_grad()
def batch(x, hw):
    (n_a, p_a, n_b, p_b), valid, _ = dierg_views(x, hw)
    pair = A.hflip(A.rotate(torch.cat([n_a, p_a], dim=1)))
    n, p = pair.split(1, dim=1)
    v_n = A.hflip(A.rotate(n_b))
    v_p = A.hflip(A.rotate(p_b))
    m12 = (F.max_pool2d((p != n).float(), 8) > 0.5).float()[:, 0]
    return to_input(torch.cat([n, p, v_n, v_p], dim=0)), valid.long(), m12, valid


def run_smoke_checks(ds, sub, dev):
    from scipy import ndimage as nd

    # 1. Synthetic 1-die 15-pixel Scratch curve coarsened (48,48) -> (28,28)
    st8 = np.ones((3, 3), dtype=int)
    scr = torch.zeros(1, S, S, dtype=torch.bool, device=dev)
    for k in range(15):
        scr[0, 15 + k, 15 + k] = True
    ok_syn = torch.zeros(1, S, S, dtype=torch.bool, device=dev)
    ok_syn[0, :48, :48] = True
    bg_syn = torch.zeros_like(scr)
    hw_f = torch.tensor([[48, 48]], device=dev, dtype=torch.long)
    hw_c = torch.tensor([[28, 28]], device=dev, dtype=torch.long)
    _, thin_c_syn, _, _ = coarsen_maps(scr, bg_syn, ok_syn, hw_f, hw_c)
    n_thin_c = int(thin_c_syn[0].sum().item())
    _, b0_c = nd.label(thin_c_syn[0].cpu().numpy(), structure=st8)
    print(f"[SMOKE RG] scratch (48->28): thin_c_dies={n_thin_c}, beta_0={b0_c}", flush=True)
    assert n_thin_c >= 8 and b0_c == 1, f"Synthetic Scratch coarsening failed: dies={n_thin_c} b0={b0_c}"

    # 2. separate_struct vs scipy.ndimage.label 8-conn CC >= 3 on 200 real wafers
    x = ds.fetch(sub[:256], dev)
    hw = G.drawing_grid(ds.last_hw, "die")
    v = center_grid(x, hw)
    f_map = v > 1.5
    struct, _ = separate_struct(f_map)
    mismatches = 0
    for i in range(200):
        fm = f_map[i].cpu().numpy()
        lbl, _ = nd.label(fm, structure=st8)
        if lbl.max() > 0:
            cnts = np.bincount(lbl.ravel())
            ref = np.isin(lbl, np.flatnonzero(cnts >= 3)) & (lbl > 0)
        else:
            ref = np.zeros_like(fm, dtype=bool)
        if not np.array_equal(ref, struct[i].cpu().numpy()):
            mismatches += 1
    print(f"[SMOKE RG] separate_struct vs scipy CC>=3 on 200 wafers: mismatches={mismatches}", flush=True)
    assert mismatches == 0, f"separate_struct had {mismatches} mismatches"

    # 3. Real-wafer fail-ratio & count-parity invariants
    _, valid, meta = dierg_views(x, ds.last_hw)
    fr_pf = ((meta["p_fine"][:, 0] > 1.5).sum((1, 2)).float() / (meta["p_fine"][:, 0] > 0.5).sum((1, 2)).clamp(min=1).float())[valid]
    fr_pc = ((meta["p_coarse"][:, 0] > 1.5).sum((1, 2)).float() / (meta["p_coarse"][:, 0] > 0.5).sum((1, 2)).clamp(min=1).float())[valid]
    fr_nc = ((meta["n_coarse"][:, 0] > 1.5).sum((1, 2)).float() / (meta["n_coarse"][:, 0] > 0.5).sum((1, 2)).clamp(min=1).float())[valid]
    nz_pc = (meta["p_coarse_cells"].sum((1, 2))[valid] > 0).float().mean().item()
    thin_frac = (meta["thin_struct"].sum((1, 2)).float() / meta["struct"].sum((1, 2)).clamp(min=1).float())[valid].mean().item()
    cell_diff_pc_nc = (meta["p_coarse_cells"].sum((1, 2)) - meta["n_coarse_cells"].sum((1, 2))).abs()[valid].float().max().item()
    signed_pf_pc = float((fr_pc - fr_pf).mean().item())
    diff_pf_pc = float((fr_pc - fr_pf).abs().mean().item())
    diff_pc_nc = float((fr_pc - fr_nc).abs().mean().item())
    v_rate = float(valid.float().mean().item())
    print(
        f"[SMOKE RG] valid={v_rate:.3f}, thin_frac={thin_frac:.3f}, "
        f"mean_fr_fine={fr_pf.mean():.4f}, mean_fr_coarse={fr_pc.mean():.4f}, mean_fr_ncoarse={fr_nc.mean():.4f}, "
        f"signed(pf,pc)={signed_pf_pc:+.4f}, abs(pf,pc)={diff_pf_pc:.4f}, "
        f"abs(pc,nc)={diff_pc_nc:.4f}, max_cell_diff(pc,nc)={cell_diff_pc_nc}, nz_pc={nz_pc:.3f}",
        flush=True,
    )
    assert abs(signed_pf_pc) <= 0.035, f"Signed coarse-fine fail ratio shift too large: {signed_pf_pc:+.4f}"
    assert diff_pc_nc <= 0.002, f"Coarse pos-vs-neg fail ratio diff too large: {diff_pc_nc:.4f}"
    assert v_rate >= 0.70, f"Valid rate too low: {v_rate:.3f}"
    assert nz_pc == 1.0, f"Empty coarse wafers detected: {nz_pc:.3f}"


def main():
    q = argparse.ArgumentParser()
    q.add_argument("arm", choices=["RG", "RG0"])
    q.add_argument("seed", type=int)
    q.add_argument("--smoke")
    q.add_argument("--stage_dir")
    q.add_argument("--out")
    a = q.parse_args()

    tag = f"dierg_{a.arm}"
    out = a.out or a.smoke or os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{a.seed}", f"{tag}_wmr131k_rzp_e50.pt")
    if os.path.exists(out) and not a.smoke:
        sys.exit(print(f"이미 있음: {out}"))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    if a.stage_dir:
        assert a.arm == "RG", "Colab stage_dir only supports arm=RG"
        ds = StagedSubsetDataset(a.stage_dir, prefix=f"rg_s{a.seed}")
        sub = ds.indices
    else:
        ds = MmapSizedWM811K(CACHE, DIES)
        blob = np.load(os.path.join(CACHE, "ver3", "largest_blob.npy"))
        rng = np.random.default_rng(a.seed)
        if a.arm == "RG":
            sub = np.sort(rng.choice(np.flatnonzero((ds.labels < 0) & (blob >= MIN_BLOB)), V3["n_sub"], replace=False))
        else:
            l = ds.labeled_subset(0.05, a.seed)
            sub = np.resize(l[blob[l] >= MIN_BLOB], V3["n_sub"])
        assert not np.isin(sub, np.concatenate([ds.val, ds.test])).any()
    print(f"[{tag}] seed={a.seed} n_sub={len(sub)} unique={len(np.unique(sub))} dev={dev}", flush=True)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if a.smoke:
        run_smoke_checks(ds, sub, dev)
        enc = build_rzp_encoder(dev)
        proj = build_projector(dev)
        x = ds.fetch(sub[:128], dev)
        v_all, _, _, valid = batch(x, ds.last_hw)
        loss, st = compute_vicreg_twin_loss(enc, proj, v_all, valid, 128, temp=0.2, use_amp=False)
        assert torch.isfinite(loss), f"Non-finite smoke loss: {st}"
        loss.backward()
        grad_nz = sum(1 for p in enc.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
        grad_tot = sum(1 for p in enc.parameters() if p.requires_grad)
        print(f"[SMOKE RG] batch loss={st['loss']:.4f} ah={st['acc_hard']:.3f} grad_nz={grad_nz}/{grad_tot}", flush=True)
        assert grad_nz > 0, "Zero gradients in encoder!"
        del enc, proj, loss, v_all
        sub = sub[:512]
        ssl_epochs = 1
    else:
        ssl_epochs = 50

    pretrain_vicreg_twin(ds, sub, batch, tag, a.seed, dev, out, ssl_epochs=ssl_epochs)
    print("peak RAM/commit GB %.2f %.2f" % peak(), flush=True)


if __name__ == "__main__":
    main()
