"""Export compact gzipped seed-0 subsets for Colab T4 execution (pure NumPy, mmap, <0.3 GB RAM)."""
import gzip
import json
import os
import sys

import numpy as np

CACHE = r"F:\umm_export\umm_models\wafer_cache"
DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
UNL_SCRATCH = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\a199de6b93e9ff9ec5f0b0b7a8aa726b\unl"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "colab_stage")
MIN_BLOB = 14
N_SUB = 100000


def split_val_test(labels, split_seed=0):
    rng = np.random.default_rng(split_seed)
    va, te = [], []
    for c in range(9):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        n_tr = int(round(0.8 * len(idx)))
        n_va = int(round(0.1 * len(idx)))
        va.append(idx[n_tr:n_tr + n_va])
        te.append(idx[n_tr + n_va:])
    return np.concatenate(va), np.concatenate(te)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r")
    labels = np.load(os.path.join(CACHE, "wm811k_labels.npy"))
    hw = np.load(DIES)[:, :2].astype(np.int64)
    blob = np.load(os.path.join(CACHE, "ver3", "largest_blob.npy"))

    val, test = split_val_test(labels, 0)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(np.flatnonzero((labels < 0) & (blob >= MIN_BLOB)), N_SUB, replace=False))
    assert len(sub) == N_SUB and len(np.unique(sub)) == N_SUB
    assert not np.isin(sub, np.concatenate([val, test])).any(), "Overlap with val/test!"

    p_out = os.path.join(OUT_DIR, "packed_rg_s0.bin.gz")
    h_out = os.path.join(OUT_DIR, "hw_rg_s0.bin.gz")
    with gzip.open(p_out, "wb", compresslevel=3) as fh:
        for st in range(0, N_SUB, 5000):
            fh.write(np.asarray(packed[sub[st:st + 5000]], dtype=np.uint8).tobytes())
    with gzip.open(h_out, "wb", compresslevel=3) as fh:
        fh.write(hw[sub].tobytes())

    # Export y5_s0 eval wafers (Ui 24K + Ei 24K)
    z = np.load(os.path.join(UNL_SCRATCH, "y5_s0.npz"))
    iu, ie = z["Ui"], z["Ei"]
    yb = np.load(os.path.join(UNL_SCRATCH, "y5_blob.npy"))
    assert len(iu) == len(ie) == len(yb) == 24000

    yp_out = os.path.join(OUT_DIR, "packed_y5_eval_s0.bin.gz")
    ym_out = os.path.join(OUT_DIR, "meta_y5_eval_s0.bin.gz")
    with gzip.open(yp_out, "wb", compresslevel=3) as fh:
        for ix in (iu, ie):
            for st in range(0, len(ix), 4000):
                fh.write(np.asarray(packed[ix[st:st + 4000]], dtype=np.uint8).tobytes())
    meta = {
        "u_lab": labels[iu].astype(int).tolist(),
        "e_lab": labels[ie].astype(int).tolist(),
        "y5_blob": yb.astype(float).tolist(),
    }
    with gzip.open(ym_out, "wt", encoding="utf-8", compresslevel=3) as fh:
        json.dump(meta, fh)

    total = 0
    for fn in sorted(os.listdir(OUT_DIR)):
        sz = os.path.getsize(os.path.join(OUT_DIR, fn))
        total += sz
        print(f"  {fn:28s} {sz / 1e6:6.2f} MB")
    print(f"TOTAL stage size: {total / 1e6:.2f} MB")
    assert total < 100e6, f"Stage size too large: {total}"


if __name__ == "__main__":
    main()
