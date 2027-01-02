"""CPU 5-Test Smoke Verification for EQQuadraticBranch & WMREQNet (GPU 0%).

Tests:
  T1: Exact 8-CCL partition isomorphism vs scipy.ndimage.label on synthetic extremes
      (empty, 1-px, diagonal Scratch, full Edge-Ring, 300+ px serpentine spiral) + 100 real WM-811K wafers
      (both P_0 and 1-die bridged P_1).
  T2: Exact D4 invariance of EQQuadraticBranch (< 1e-5 across all 8 dihedral symmetries).
  T3: Empty-wafer (fr == 0) structural zero (||z_eq|| == 0, NaN/Inf == 0) & gamma=0 exact equivalence.
  T4: End-to-end finite loss & non-zero finite gradients on mixed batch (including body.s1_c1.weight).
  T5: diegrid SymTwin checkpoint compatibility (unexpected=0, missing=eq_branch.*), exact parameter
      parity across id_only / p0_only / p0_dp1, and CPU B=64 latency + peak RAM.
"""
import os
import sys
import time
import tracemalloc

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from wafer import models as wm
from wafer.data import NUM_CLASSES, WM811K
from wafer.eq_quadratic import EQQuadraticBranch, WMREQNet, exact_ccl_8_torch

STRUCT_8 = np.ones((3, 3), dtype=np.int32)


def _partitions_equal(lab_a: np.ndarray, lab_b: np.ndarray) -> bool:
    """Check exact equivalence-class isomorphism (ignoring arbitrary integer IDs)."""
    a = lab_a.ravel()
    b = lab_b.ravel()
    if not np.array_equal(a > 0, b > 0):
        return False
    nz = a > 0
    if not nz.any():
        return True
    # Map each unique label in a -> first-seen label in b and check bijectivity
    pairs = np.unique(np.stack([a[nz], b[nz]], axis=1), axis=0)
    return len(np.unique(pairs[:, 0])) == len(pairs) and len(np.unique(pairs[:, 1])) == len(pairs)


def test_t1_exact_ccl(ds: WM811K):
    print("[T1] Testing exact 8-CCL isomorphism (Shiloach-Vishkin vs scipy.ndimage.label)...", flush=True)
    H = W = 48
    cases = []

    # 1) Empty
    cases.append(("empty", np.zeros((H, W), dtype=np.float32)))
    # 2) Single pixel
    m1 = np.zeros((H, W), dtype=np.float32)
    m1[24, 24] = 1.0
    cases.append(("single_px", m1))
    # 3) Diagonal 1-px Scratch
    md = np.zeros((H, W), dtype=np.float32)
    for i in range(4, 44):
        md[i, i] = 1.0
    cases.append(("diag_scratch", md))
    # 4) Full Edge-Ring (circumference ~138 px)
    yy, xx = np.meshgrid(np.arange(H) - 23.5, np.arange(W) - 23.5, indexing="ij")
    rr = np.sqrt(yy * yy + xx * xx)
    cases.append(("edge_ring", ((rr >= 20.5) & (rr <= 22.0)).astype(np.float32)))
    # 5) Long serpentine spiral (> 300 px path length!)
    ms = np.zeros((H, W), dtype=np.float32)
    for r in range(2, 46, 4):
        ms[r, 2:46] = 1.0
        if r + 4 < 46:
            col = 45 if ((r // 4) % 2 == 0) else 2
            ms[r : r + 5, col] = 1.0
    cases.append(("serpentine_300px", ms))

    # 6) 100 real cached WM-811K wafers (both P0 and dilated P1)
    real_x = ds.fetch(ds.train[:100], torch.device("cpu"))
    fail48 = F.max_pool2d((real_x > 1.5).float(), 2)
    dil48 = F.max_pool2d(fail48, 3, stride=1, padding=1)

    synth_t = torch.from_numpy(np.stack([c[1] for c in cases], axis=0)).unsqueeze(1)
    synth_lab = exact_ccl_8_torch(synth_t).numpy().reshape(-1, H, W)
    for idx, (name, arr) in enumerate(cases):
        ref, _ = ndimage.label(arr > 0.5, structure=STRUCT_8)
        assert _partitions_equal(synth_lab[idx], ref), f"T1 mismatch on synthetic case {name}!"

    lab0 = exact_ccl_8_torch(fail48).numpy().reshape(100, H, W)
    lab1 = exact_ccl_8_torch(dil48).numpy().reshape(100, H, W)
    for i in range(100):
        ref0, _ = ndimage.label(fail48[i, 0].numpy() > 0.5, structure=STRUCT_8)
        ref1, _ = ndimage.label(dil48[i, 0].numpy() > 0.5, structure=STRUCT_8)
        assert _partitions_equal(lab0[i], ref0), f"T1 P0 mismatch on real wafer {i}!"
        assert _partitions_equal(lab1[i], ref1), f"T1 P1 mismatch on real wafer {i}!"
    print("  PASS: 5 synthetic extremes (incl. 300+px serpentine & Edge-Ring) + 100 real wafers (P0 & P1) 100.00% isomorphic.", flush=True)


def test_t2_d4_invariance(ds: WM811K):
    print("[T2] Testing exact D4 invariance of EQQuadraticBranch...", flush=True)
    torch.manual_seed(0)
    branch = EQQuadraticBranch(in_ch=24, proj_ch=8, out_dim=36, mode="p0_dp1").eval()
    with torch.no_grad():
        branch.gamma.fill_(1.0)
        x = wm.to_input(ds.fetch(ds.train[:16], torch.device("cpu")))
        h1 = torch.randn(16, 24, 48, 48)
        base_out = branch(h1, x)
        max_err = 0.0
        for flip in (False, True):
            for k in range(4):
                x_g = torch.rot90(x.flip(-1) if flip else x, k, dims=(-2, -1))
                h_g = torch.rot90(h1.flip(-1) if flip else h1, k, dims=(-2, -1))
                err = (branch(h_g, x_g) - base_out).abs().max().item()
                max_err = max(max_err, err)
        assert max_err < 1e-5, f"D4 invariance error too large: {max_err}"
    print(f"  PASS: max D4 error across all 8 symmetries = {max_err:.2e} (< 1e-5).", flush=True)


def test_t3_empty_wafer_safety():
    print("[T3] Testing empty-wafer (fr==0) structural zero & gamma=0 equivalence...", flush=True)
    torch.manual_seed(0)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 96), indexing="ij")
    valid_circle = ((yy * yy + xx * xx) <= 0.95).float()
    x_empty = (0.5 * valid_circle).view(1, 1, 96, 96).repeat(4, 1, 1, 1)  # 0 failing dies

    branch = EQQuadraticBranch(in_ch=24, proj_ch=8, out_dim=36, mode="p0_dp1").eval()
    with torch.no_grad():
        branch.gamma.fill_(2.5)  # even with large gamma, output MUST be identically 0
        out = branch(torch.randn(4, 24, 48, 48), x_empty)
        assert torch.isfinite(out).all() and out.abs().max().item() == 0.0, f"Empty wafer non-zero: {out.abs().max()}"
    print("  PASS: fr==0 -> ||z_eq||_max == 0.00e+00, NaN/Inf == 0.", flush=True)


def test_t4_gradient_flow(ds: WM811K):
    print("[T4] Testing end-to-end finite loss & non-zero gradients on mixed batch...", flush=True)
    torch.manual_seed(0)
    model = WMREQNet(num_classes=NUM_CLASSES, eq_mode="p0_dp1").train()
    with torch.no_grad():
        model.eq_branch.gamma.fill_(0.1)  # enable gradient flow into h1 through eq_branch

    # Mixed batch: 1 empty wafer + 1 single-px wafer + 6 real wafers
    x_real = wm.to_input(ds.fetch(ds.train[:6], torch.device("cpu")))
    x_empty = torch.full((1, 1, 96, 96), 0.5)
    x_1px = torch.full((1, 1, 96, 96), 0.5)
    x_1px[0, 0, 48, 48] = 1.0
    x = torch.cat([x_empty, x_1px, x_real], dim=0)
    y = torch.arange(8) % NUM_CLASSES

    logits = model(x)
    loss = F.cross_entropy(logits, y)
    assert logits.shape == (8, NUM_CLASSES) and torch.isfinite(loss), f"Bad loss/shape: {loss}"
    loss.backward()

    zero_grads = [n for n, p in model.named_parameters() if p.grad is None or not (p.grad.abs().sum() > 0)]
    non_finite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not non_finite, f"Non-finite grads: {non_finite}"
    assert not zero_grads, f"Zero grads: {zero_grads}"
    print(f"  PASS: loss={loss.item():.4f}, all {sum(1 for _ in model.parameters())} param tensors have finite non-zero grads "
          f"(gamma.grad={model.eq_branch.gamma.grad.item():.3e}, s1_c1.grad_norm={model.body.s1_c1.weight.grad.norm().item():.3e}).", flush=True)


def test_t5_ckpt_parity_and_perf(ds: WM811K):
    print("[T5] Testing diegrid SymTwin ckpt compatibility, param parity, and CPU B=64 speed/RAM...", flush=True)
    ckpt = r"F:\umm_export\capstone-WM-811K\results\tourney_ft_wmr131k_rzp_diegrid\seed0\wmr131k_rzp_diegrid_best.pt"
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]

    base = wm.build_model("wmr131k_rzp", NUM_CLASSES).eval()
    base.load_state_dict(sd, strict=True)
    n_base = sum(p.numel() for p in base.parameters())

    counts = {}
    for mode in ("id_only", "p0_only", "p0_dp1"):
        m = WMREQNet(num_classes=NUM_CLASSES, eq_mode=mode).eval()
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert len(unexpected) == 0, f"Unexpected keys for {mode}: {unexpected}"
        assert all(k.startswith("eq_branch.") for k in missing), f"Non-eq missing keys: {missing}"
        counts[mode] = sum(p.numel() for p in m.parameters())
    assert counts["id_only"] == counts["p0_only"] == counts["p0_dp1"], f"Param parity broken: {counts}"

    # Verify exact logit equivalence at gamma=0
    m_full = WMREQNet(num_classes=NUM_CLASSES, eq_mode="p0_dp1").eval()
    m_full.load_state_dict(sd, strict=False)
    x_test = wm.to_input(ds.fetch(ds.train[:16], torch.device("cpu")))
    with torch.no_grad():
        diff = (m_full(x_test) - base(x_test)).abs().max().item()
    assert diff < 1e-6, f"gamma=0 logit mismatch: {diff}"

    # CPU B=64 throughput + tracemalloc peak
    x64 = wm.to_input(ds.fetch(ds.train[:64], torch.device("cpu")))
    y64 = torch.from_numpy(ds.labels[ds.train[:64]]).long()
    m_full.train()
    with torch.no_grad():
        m_full.eq_branch.gamma.fill_(0.1)
    tracemalloc.start()
    t0 = time.time()
    for _ in range(5):
        m_full.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m_full(x64), y64)
        loss.backward()
    dt = (time.time() - t0) / 5.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"  PASS: base={n_base:,} params, eq_net={counts['p0_dp1']:,} (+{counts['p0_dp1']-n_base:,}, exact parity across id_only/p0_only/p0_dp1).", flush=True)
    print(f"  PASS: ckpt unexpected=0, gamma=0 max logit diff={diff:.2e}, CPU B=64 fwd+bwd={dt*1000:.1f} ms/batch, traced_peak={peak_bytes/1e6:.1f} MB.", flush=True)


def main():
    ds = WM811K(r"F:\umm_export\umm_models\wafer_cache", size=96, split_seed=0)
    test_t1_exact_ccl(ds)
    test_t2_d4_invariance(ds)
    test_t3_empty_wafer_safety()
    test_t4_gradient_flow(ds)
    test_t5_ckpt_parity_and_perf(ds)
    print("\n=== ALL 5 CPU SMOKE TESTS PASSED (EQ-Quadratic ready) ===", flush=True)


if __name__ == "__main__":
    main()
