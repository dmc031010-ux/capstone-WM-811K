"""Candidate 2: Simple-Point Homotopy-Preserving Thinning SSL (simpt_SP).

Fixes U10's thin-Scratch erasure by thinning only (8,4) simple points on
structural defects (CC >= 3) across 4-phase checkerboard subgrids, preserving
beta_0 and beta_1 exactly. Hard negatives delete non-simple bridge dies and
radially resample the exact same die count. Self-contained for Colab T4.
usage: ssl_simpt.py <SP|SP0|SP_ctrl> <seed> [--smoke out.pt] [--stage_dir dir] [--out path.pt]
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

_LUT_CACHE = {}


def _get_luts(device):
    key = str(device)
    if key not in _LUT_CACHE:
        simple_lut, bridge_lut, bit_k = build_simple_point_luts(device)
        rr = torch.arange(S, device=device)[:, None] % 2
        cc = torch.arange(S, device=device)[None, :] % 2
        phases = [
            ((rr == 0) & (cc == 0)).unsqueeze(0),
            ((rr == 0) & (cc == 1)).unsqueeze(0),
            ((rr == 1) & (cc == 0)).unsqueeze(0),
            ((rr == 1) & (cc == 1)).unsqueeze(0),
        ]
        _LUT_CACHE[key] = (simple_lut, bridge_lut, bit_k, phases)
    return _LUT_CACHE[key]


def homotopy_thin(struct_mask, p_drop_lo=0.35, p_drop_hi=0.65, passes=3):
    """4-phase checkerboard simple-point thinning preserving (8,4) beta_0 and beta_1."""
    b, dev = len(struct_mask), struct_mask.device
    simple_lut, _, bit_k, phases = _get_luts(dev)
    cur = struct_mask.clone()
    p_drop = p_drop_lo + torch.rand(b, 1, 1, device=dev) * (p_drop_hi - p_drop_lo)
    for _ in range(passes):
        order = torch.randperm(4).tolist()
        for ph_idx in order:
            pm = phases[ph_idx]
            code = F.conv2d(cur.float().unsqueeze(1), bit_k, padding=1).squeeze(1).long()
            elig = cur & simple_lut[code] & pm
            drop = elig & (torch.rand(b, S, S, device=dev) < p_drop)
            cur = cur & (~drop)
    return cur


def topology_break(struct_mask, ok, hw):
    """Hard negative: shatter non-simple bridge dies and radially resample the dropped count."""
    b, dev = len(struct_mask), struct_mask.device
    _, bridge_lut, bit_k, _ = _get_luts(dev)
    code = F.conv2d(struct_mask.float().unsqueeze(1), bit_k, padding=1).squeeze(1).long()
    bridges = struct_mask & bridge_lut[code]
    n_bridge = bridges.sum((1, 2))
    drop_bridge = bridges & (torch.rand(b, S, S, device=dev) < 0.65)
    drop_rand = struct_mask & (torch.rand(b, S, S, device=dev) < 0.50)
    use_bridge = (n_bridge >= 4)[:, None, None]
    drop = torch.where(use_bridge, drop_bridge, drop_rand)
    kept = struct_mask & (~drop)
    n_drop = (struct_mask & (~kept)).sum((1, 2))
    rescattered = rad_chance(n_drop, ok & (~kept), hw)
    return kept | rescattered


def simpt_views(x, hw, ctrl=False):
    hw = G.drawing_grid(hw, "die")
    v = center_grid(x, hw)
    ok = v > 0.5
    f_map = v > 1.5
    struct, bg = separate_struct(f_map)
    b, dev = len(x), x.device

    if ctrl:
        s1 = struct
        s2 = struct
    else:
        s1 = homotopy_thin(struct, 0.35, 0.65, passes=3)
        s2 = homotopy_thin(struct, 0.35, 0.65, passes=3)

    first = torch.rand(b, S, S, device=dev) < 0.5
    bg1_raw = bg & first
    bg2_raw = bg & (~first)
    bg1 = bg1_raw | rad_chance(bg2_raw.sum((1, 2)), ok & (~s1) & (~bg1_raw), hw)
    bg2 = bg2_raw | rad_chance(bg1_raw.sum((1, 2)), ok & (~s2) & (~bg2_raw), hw)
    p1_cells = s1 | bg1
    p2_cells = s2 | bg2

    if ctrl:
        n1_cells = rad_chance(f_map.sum((1, 2)), ok, hw)
        n2_cells = rad_chance(f_map.sum((1, 2)), ok, hw)
    else:
        n1_s = topology_break(struct, ok, hw)
        n2_s = topology_break(struct, ok, hw)
        n1_cells = n1_s | rad_chance(bg.sum((1, 2)), ok & (~n1_s), hw)
        n2_cells = n2_s | rad_chance(bg.sum((1, 2)), ok & (~n2_s), hw)

    p1 = render_from_cells(p1_cells, ok, hw)
    p2 = render_from_cells(p2_cells, ok, hw)
    n1 = render_from_cells(n1_cells, ok, hw)
    n2 = render_from_cells(n2_cells, ok, hw)

    fr = f_map.sum((1, 2)).float() / ok.sum((1, 2)).clamp(min=1).float()
    valid = (struct.sum((1, 2)) >= 6) & (fr < 0.40)

    meta = {"f_map": f_map, "n1_cells": n1_cells}
    return (n1, p1, n2, p2), valid, meta


def _make_batch_fn(ctrl=False):
    @torch.no_grad()
    def _batch(x, hw):
        (n1, p1, n2, p2), valid, _ = simpt_views(x, hw, ctrl=ctrl)
        pair = A.hflip(A.rotate(torch.cat([n1, p1], dim=1)))
        n, p = pair.split(1, dim=1)
        v_n = A.hflip(A.rotate(n2))
        v_p = A.hflip(A.rotate(p2))
        m12 = (F.max_pool2d((p != n).float(), 8) > 0.5).float()[:, 0]
        return to_input(torch.cat([n, p, v_n, v_p], dim=0)), valid.long(), m12, valid
    return _batch


def _betti_8_4(mask_np):
    from scipy import ndimage as nd

    if mask_np.sum() == 0:
        return 0, 0
    st8 = np.ones((3, 3), dtype=int)
    st4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    _, b0 = nd.label(mask_np, structure=st8)
    pad = np.pad(mask_np.astype(np.uint8), 1, mode="constant", constant_values=0)
    _, c4 = nd.label(1 - pad, structure=st4)
    b1 = max(0, int(c4) - 1)
    return int(b0), int(b1)


def run_smoke_checks(ds, sub, dev):
    scr = torch.zeros(1, S, S, dtype=torch.bool, device=dev)
    for k in range(15):
        scr[0, 20 + k, 20 + k] = True
    scr_t = homotopy_thin(scr, 1.0, 1.0, passes=5)
    assert scr_t.sum().item() == 15 and torch.equal(scr, scr_t), f"Scratch curve shrunk: {scr_t.sum().item()}/15"

    ring = torch.zeros(1, S, S, dtype=torch.bool, device=dev)
    ring[0, 30, 30:40] = True
    ring[0, 39, 30:40] = True
    ring[0, 30:40, 30] = True
    ring[0, 30:40, 39] = True
    ring_t = homotopy_thin(ring, 1.0, 1.0, passes=5)
    b0_r, b1_r = _betti_8_4(ring_t[0].cpu().numpy())
    assert (b0_r, b1_r) == (1, 1), f"Ring topology broken: {(b0_r, b1_r)}"

    blob7 = torch.zeros(1, S, S, dtype=torch.bool, device=dev)
    blob7[0, 40:47, 40:47] = True
    blob7_t = homotopy_thin(blob7, 0.5, 0.5, passes=3)
    b0_b, b1_b = _betti_8_4(blob7_t[0].cpu().numpy())
    thin_frac = 1.0 - blob7_t.sum().item() / 49.0
    assert (b0_b, b1_b) == (1, 0) and thin_frac >= 0.25, f"Blob failed: betti={(b0_b,b1_b)} thin={thin_frac:.2f}"
    print(f"[SMOKE SP] unit tests PASS: scratch=15/15, ring_betti={(b0_r,b1_r)}, blob7_thin={thin_frac:.2%}, blob7_betti={(b0_b,b1_b)}", flush=True)

    x = ds.fetch(sub[:256], dev)
    hw = G.drawing_grid(ds.last_hw, "die")
    v = center_grid(x, hw)
    ok = v > 0.5
    f_map = v > 1.5
    struct, _ = separate_struct(f_map)
    s_th = homotopy_thin(struct, 0.35, 0.65, passes=3)
    n_s = topology_break(struct, ok, hw)

    viol = 0
    broken = 0
    cnt_bad = 0
    n_valid = 0
    th_fracs = []
    for i in range(200):
        st_np = struct[i].cpu().numpy()
        if st_np.sum() < 6:
            continue
        b0_0, b1_0 = _betti_8_4(st_np)
        b0_1, b1_1 = _betti_8_4(s_th[i].cpu().numpy())
        if (b0_0, b1_0) != (b0_1, b1_1):
            viol += 1
        th_fracs.append(1.0 - s_th[i].sum().item() / max(st_np.sum(), 1))

        n_valid += 1
        b0_n, b1_n = _betti_8_4(n_s[i].cpu().numpy())
        if (b0_n != b0_0) or (b1_n != b1_0):
            broken += 1
        if abs(int(n_s[i].sum().item()) - int(st_np.sum())) > 1:
            cnt_bad += 1

    _, valid, meta = simpt_views(x, ds.last_hw, ctrl=False)
    cnt_diff_full = (meta["n1_cells"].sum((1, 2)) - meta["f_map"].sum((1, 2))).abs()[valid].float().max().item()
    print(f"[SMOKE SP] real 200 wafers: valid={valid.float().mean():.3f} topo_violations={viol} "
          f"mean_thin_frac={np.mean(th_fracs):.3f} break_rate={broken/max(n_valid,1):.3f} "
          f"cnt_bad_struct={cnt_bad} max_full_cnt_diff={cnt_diff_full}", flush=True)
    assert viol == 0, f"Topological violations detected: {viol}"
    assert broken / max(n_valid, 1) >= 0.70, f"topology_break rate too low: {broken}/{n_valid}"
    assert cnt_bad == 0 and cnt_diff_full <= 1.0, f"Fail count mismatch: bad={cnt_bad} max_diff={cnt_diff_full}"


def main():
    q = argparse.ArgumentParser()
    q.add_argument("arm", choices=["SP", "SP0", "SP_ctrl"])
    q.add_argument("seed", type=int)
    q.add_argument("--smoke")
    q.add_argument("--stage_dir")
    q.add_argument("--out")
    a = q.parse_args()

    tag = f"simpt_{a.arm}"
    out = a.out or a.smoke or os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{a.seed}", f"{tag}_wmr131k_rzp_e50.pt")
    if os.path.exists(out) and not a.smoke:
        sys.exit(print(f"이미 있음: {out}"))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    if a.stage_dir:
        assert a.arm in ("SP", "SP_ctrl"), "Colab stage_dir only supports unlabeled arm"
        ds = StagedSubsetDataset(a.stage_dir, prefix=f"rg_s{a.seed}")
        sub = ds.indices
    else:
        ds = MmapSizedWM811K(CACHE, DIES)
        blob = np.load(os.path.join(CACHE, "ver3", "largest_blob.npy"))
        rng = np.random.default_rng(a.seed)
        if a.arm in ("SP", "SP_ctrl"):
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

    bfn = _make_batch_fn(ctrl=(a.arm == "SP_ctrl"))
    if a.smoke:
        run_smoke_checks(ds, sub, dev)
        enc = build_rzp_encoder(dev)
        proj = build_projector(dev)
        x = ds.fetch(sub[:128], dev)
        v_all, _, _, valid = bfn(x, ds.last_hw)
        loss, st = compute_vicreg_twin_loss(enc, proj, v_all, valid, 128, temp=0.2, use_amp=False)
        assert torch.isfinite(loss), f"Non-finite smoke loss: {st}"
        loss.backward()
        grad_nz = sum(1 for p in enc.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)
        grad_tot = sum(1 for p in enc.parameters() if p.requires_grad)
        print(f"[SMOKE SP] batch loss={st['loss']:.4f} ah={st['acc_hard']:.3f} grad_nz={grad_nz}/{grad_tot}", flush=True)
        assert grad_nz > 0, "Zero gradients in encoder!"
        del enc, proj, loss, v_all
        sub = sub[:512]
        ssl_epochs = 1
    else:
        ssl_epochs = 50

    pretrain_vicreg_twin(ds, sub, bfn, tag, a.seed, dev, out, ssl_epochs=ssl_epochs)
    print("peak RAM/commit GB %.2f %.2f" % peak(), flush=True)


if __name__ == "__main__":
    main()
