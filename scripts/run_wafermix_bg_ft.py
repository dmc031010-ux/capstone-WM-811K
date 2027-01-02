"""WaferMix-BG: Physical Additive Clean-none Background Compositing Fine-Tuning Ablation.

Single-variable ablation on top of the exact `wmr131k_rzp_diegrid_none` 60-epoch tournament recipe:
  - Baseline: `results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_none_metrics.json`
  - Changed variable: On labeled Defect wafers (excluding Random & Near-full), with probability `p_mix`,
    OR-composite a randomly D4-transformed verified-clean `none` wafer (from the SAME 5% labeled training
    split, filtered by `fr in [fr_min, fr_max]` and `LCC_dies <= lcc_max`, matched by die-size bucket)
    onto the defect wafer's healthy die pixels (`x == 1`).
  - Preserves exact wafer silhouette (`x == 0` stays 0), preserves 100% of original defect pixels
    (`x == 2` stays 2), and uses `torch.random.fork_rng()` so base rotate/hflip RNG is identical.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K, unpack2bit

NONE_IDX = CLASSES.index("none")
RANDOM_IDX = CLASSES.index("Random")
NEARFULL_IDX = CLASSES.index("Near-full")

DIE_BUCKETS = [(0, 600), (600, 1200), (1200, 10**9)]


def _die_bucket_id(dies: float) -> int:
    for b, (lo, hi) in enumerate(DIE_BUCKETS):
        if lo <= dies < hi:
            return b
    return len(DIE_BUCKETS) - 1


def _compute_lcc_and_fr(packed_row, dies: float):
    """Compute (fail_ratio, lcc_dies) for a single packed 96x96 wafer."""
    p = torch.from_numpy(np.array(packed_row[None], copy=True))
    arr = unpack2bit(p)[0, 0].numpy()
    valid = int((arr > 0).sum())
    fail = arr == 2
    n_fail = int(fail.sum())
    if valid == 0:
        return 0.0, 0.0
    fr = n_fail / float(valid)
    if n_fail == 0:
        return 0.0, 0.0
    lbl, cnt = ndimage.label(fail, structure=np.ones((3, 3), dtype=np.int32))
    if cnt == 0:
        return fr, 0.0
    max_px = int(np.bincount(lbl.ravel())[1:].max())
    px_per_die = max(1.0, valid / max(1.0, float(dies)))
    return fr, max_px / px_per_die


def _d4_random_transform(x: torch.Tensor) -> torch.Tensor:
    """Apply random D4 (rot90 * hflip) per sample in batch (B, 1, H, W)."""
    b = x.shape[0]
    out = x.clone()
    ks = torch.randint(0, 4, (b,), device=x.device)
    flips = torch.randint(0, 2, (b,), device=x.device).bool()
    for k in (1, 2, 3):
        m = ks == k
        if m.any():
            out[m] = torch.rot90(out[m], k, dims=(-2, -1))
    if flips.any():
        out[flips] = out[flips].flip(-1)
    return out


class WaferMixBGDS(WM811K):
    """Subclass of WM811K that applies Clean-none additive background compositing ONLY on labeled train batches."""

    def setup_wafermix(
        self,
        dies_all: np.ndarray,
        lab_idx: np.ndarray,
        seed: int,
        device: torch.device,
        p_mix: float = 0.5,
        fr_min: float = 0.06,
        fr_max: float = 0.22,
        lcc_max: float = 6.0,
        match_bucket: bool = True,
    ):
        self.dies_all = dies_all
        self.p_mix = float(p_mix)
        self.seed = int(seed)
        self.step = 0
        self.match_bucket = bool(match_bucket)
        self.is_lab = np.zeros(len(self.labels), dtype=bool)
        self.is_lab[lab_idx] = True

        # Build verified-clean `none` donor pool strictly from the 5% labeled training set
        none_lab = lab_idx[self.labels[lab_idx] == NONE_IDX]
        clean_by_bucket = {b: [] for b in range(len(DIE_BUCKETS))}
        clean_all = []
        for gi in none_lab:
            d = float(dies_all[gi])
            fr, lcc = _compute_lcc_and_fr(self.packed[gi], d)
            if fr_min <= fr <= fr_max and lcc <= lcc_max:
                clean_by_bucket[_die_bucket_id(d)].append(gi)
                clean_all.append(gi)

        assert len(clean_all) >= 20, f"Too few clean none donors ({len(clean_all)}); relax fr/lcc filter."
        self.bg_all = super().fetch(np.array(clean_all, dtype=np.int64), device)
        self.bg_buckets = {}
        for b, idxs in clean_by_bucket.items():
            if len(idxs) >= 10:
                self.bg_buckets[b] = super().fetch(np.array(idxs, dtype=np.int64), device)
            else:
                self.bg_buckets[b] = self.bg_all

        counts_str = ", ".join(f"b{b}={len(clean_by_bucket[b])}" for b in range(len(DIE_BUCKETS)))
        print(
            f"[WaferMix-BG] Clean-none donor pool from 5%-train none ({len(none_lab)}): "
            f"selected {len(clean_all)} ({counts_str}) | fr=[{fr_min:.2f},{fr_max:.2f}] lcc<={lcc_max:.1f} p_mix={p_mix:.2f}",
            flush=True,
        )

    def fetch(self, idx, device):
        x = super().fetch(idx, device)
        if self.p_mix <= 0.0:
            return x
        idx_arr = np.asarray(idx)
        if not self.is_lab[idx_arr].all():
            return x

        y = self.labels[idx_arr]
        # Eligible: labeled defects excluding Random & Near-full
        elig = (y != NONE_IDX) & (y != RANDOM_IDX) & (y != NEARFULL_IDX)
        if not elig.any():
            return x

        self.step += 1
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(self.seed * 1_000_003 + self.step)
            elig_t = torch.from_numpy(elig).to(device)
            apply = elig_t & (torch.rand(len(idx_arr), device=device) < self.p_mix)
            if not apply.any():
                return x

            out = x.clone()
            apply_pos = torch.nonzero(apply, as_tuple=False).squeeze(1)
            if self.match_bucket:
                dies_sub = self.dies_all[idx_arr[apply_pos.cpu().numpy()]]
                b_ids = np.array([_die_bucket_id(float(d)) for d in dies_sub])
                for b in range(len(DIE_BUCKETS)):
                    m = b_ids == b
                    if not m.any():
                        continue
                    pos_b = apply_pos[torch.from_numpy(m).to(device)]
                    pool = self.bg_buckets[b]
                    pick = torch.randint(0, len(pool), (len(pos_b),), device=device)
                    bg = _d4_random_transform(pool[pick])
                    tgt = out[pos_b]
                    # Physical additive OR on healthy die pixels only; valid mask & existing fails preserved
                    out[pos_b] = torch.where((tgt == 1.0) & (bg == 2.0), torch.full_like(tgt, 2.0), tgt)
            else:
                pick = torch.randint(0, len(self.bg_all), (len(apply_pos),), device=device)
                bg = _d4_random_transform(self.bg_all[pick])
                tgt = out[apply_pos]
                out[apply_pos] = torch.where((tgt == 1.0) & (bg == 2.0), torch.full_like(tgt, 2.0), tgt)
            return out


def _load_diegrid_encoder(model: torch.nn.Module, ckpt_path: str, device: torch.device):
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(sd, dict):
        for k in ("encoder", "model", "state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[Encoder Load] {os.path.basename(ckpt_path)} -> missing={len(missing)} {missing} | unexpected={len(unexpected)} {unexpected}", flush=True)
    return missing, unexpected


def run_smoke_test(args):
    """Fast CPU-only smoke test: verifies shapes, mask preservation, monotonicity, finite loss, non-zero grads."""
    print("=== CPU SMOKE TEST (WaferMix-BG) ===")
    device = torch.device("cpu")
    dies_all = np.load(args.dies)[:, 2]
    ds = WaferMixBGDS(args.cache, size=96, split_seed=0)
    lab = ds.labeled_subset(args.frac, seed=args.seed)
    ds.setup_wafermix(
        dies_all, lab, seed=args.seed, device=device,
        p_mix=1.0, fr_min=args.fr_min, fr_max=args.fr_max, lcc_max=args.lcc_max, match_bucket=not args.no_bucket_match,
    )

    # Pick 16 defect wafers (e.g. Scratch + Loc)
    def_lab = lab[(ds.labels[lab] == CLASSES.index("Scratch")) | (ds.labels[lab] == CLASSES.index("Loc"))][:16]
    x_raw = WM811K.fetch(ds, def_lab, device)
    x_mix = ds.fetch(def_lab, device)
    y = torch.from_numpy(ds.labels[def_lab]).long()

    # Invariant checks
    assert x_mix.shape == x_raw.shape == (16, 1, 96, 96), f"Bad shape: {x_mix.shape}"
    assert torch.equal(x_mix > 0, x_raw > 0), "Valid wafer mask was modified!"
    assert ((x_raw == 2.0) <= (x_mix == 2.0)).all(), "Existing defect fails were erased!"
    added_fails = ((x_raw == 1.0) & (x_mix == 2.0)).float().sum(dim=(1, 2, 3))
    print(f"  Valid-mask preserved: OK | Monotone fails: OK | Added fail px/wafer: mean={added_fails.mean():.1f}, min={added_fails.min():.0f}, max={added_fails.max():.0f}")

    m = wm.build_model("wmr131k_rzp", NUM_CLASSES).to(device)
    enc_ckpt = args.enc_ckpt or os.path.join(
        args.cache, "ver3", "runs", "wmr131k_rzp", f"p{args.frac:g}", f"seed{args.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    if os.path.exists(enc_ckpt):
        _load_diegrid_encoder(m, enc_ckpt, device)
    else:
        print(f"  [warn] enc_ckpt not found at {enc_ckpt}")

    x_in = wm.to_input(x_mix)
    logits = m(x_in)
    assert logits.shape == (16, NUM_CLASSES), f"Bad logits shape: {logits.shape}"
    loss = torch.nn.functional.cross_entropy(logits, y)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in m.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and max(grad_norms) > 0.0, "Zero gradients!"
    print(f"  Forward/backward OK: logits={tuple(logits.shape)}, loss={loss.item():.4f}, max_grad_norm={max(grad_norms):.4f}")
    print("=== SMOKE TEST PASSED ===")


def main():
    p = argparse.ArgumentParser(description="WaferMix-BG Fine-Tuning Ablation (wmr131k_rzp_diegrid)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--p_mix", type=float, default=0.50)
    p.add_argument("--fr_min", type=float, default=0.06)
    p.add_argument("--fr_max", type=float, default=0.22)
    p.add_argument("--lcc_max", type=float, default=6.0)
    p.add_argument("--no_bucket_match", action="store_true")
    p.add_argument("--tag", default="wmr131k_rzp_diegrid_wafermix_bg")
    p.add_argument("--enc_ckpt", default=None)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=T.DEFAULT_DIES)
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\wafermix_bg_ft")
    p.add_argument("--device", default="cuda")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--smoke_test", action="store_true")
    a = p.parse_args()

    if a.smoke_test:
        run_smoke_test(a)
        return

    device = torch.device(a.device)
    dies_all = np.load(a.dies)[:, 2]
    ds = WaferMixBGDS(a.cache, size=96, split_seed=0)
    lab = ds.labeled_subset(a.frac, seed=a.seed)
    ds.setup_wafermix(
        dies_all, lab, seed=a.seed, device=device,
        p_mix=a.p_mix, fr_min=a.fr_min, fr_max=a.fr_max, lcc_max=a.lcc_max, match_bucket=not a.no_bucket_match,
    )

    enc_ckpt = a.enc_ckpt or os.path.join(
        a.cache, "ver3", "runs", "wmr131k_rzp", f"p{a.frac:g}", f"seed{a.seed}",
        "diegrid_none_die_wmr131k_rzp_e50.pt",
    )
    assert os.path.exists(enc_ckpt), f"Missing encoder checkpoint: {enc_ckpt}"

    def build(spec, args):
        m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
        _load_diegrid_encoder(m, enc_ckpt, torch.device("cpu"))
        return m

    T.build_model_from_spec = build

    spec = dict(
        arch="wmr131k_rzp",
        wd=3e-4,
        warmup_epochs=5,
        label_smoothing=0.0,
        init="diegrid_none",
        frac=a.frac,
        n_lab=len(lab),
        enc_ckpt=enc_ckpt,
        wafermix_bg=dict(p_mix=a.p_mix, fr_min=a.fr_min, fr_max=a.fr_max, lcc_max=a.lcc_max, match_bucket=not a.no_bucket_match),
        recipe=f"spwnet_v2_tournament_{a.epochs}ep",
    )
    out_dir = os.path.join(a.out, f"p{a.frac:g}", f"seed{a.seed}")
    args = types.SimpleNamespace(
        out_dir=out_dir,
        overwrite=a.overwrite,
        seed=a.seed,
        epochs=a.epochs,
        batch_size=256,
        lr=1.5e-3,
        wd=1e-4,
        warmup_epochs=0,
        sample_pow=0.35,
        label_smoothing=0.0,
        gate_reg=1e-3,
        dropout=0.1,
    )
    T.run_one_config(a.tag, spec, ds, lab, dies_all[ds.val], dies_all[ds.test], args, device)
    T.refresh_reports(out_dir)


if __name__ == "__main__":
    main()
