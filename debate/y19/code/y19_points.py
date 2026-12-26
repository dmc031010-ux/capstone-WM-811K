"""y19: 웨이퍼 맵 → 불량 칩 점. 라벨 5% 와 val 행만 npz 로 저장한다 (test 행은 인덱싱하지 않음).
격자 되돌리기는 debate/y18/y18_sig.py 의 down_grid 와 같은 식. h, w 가 모두 96 이하면 원래 칩 격자, 넘으면 96×96 맵 (h=w=96).
python -X utf8 scripts/y19_points.py --cache C --out points.npz"""
import argparse, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def down_grid(x96, H, W):
    if max(H, W) <= 96:
        return x96[np.ix_(((np.arange(H) + .5) * 96 / H).astype(int), ((np.arange(W) + .5) * 96 / W).astype(int))]
    return x96


def grid_points(g):
    """g: 격자 (0 밖, 1 정상, 2 불량) → (행, 열) [n,2] int16, 불량 수, 유효 칩 수, h, w. 행 우선 순서."""
    rc = np.argwhere(g > 1.5).astype(np.int16)
    return rc, len(rc), int((g > .5).sum()), g.shape[0], g.shape[1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.05); ap.add_argument("--label_seed", type=int, default=0); a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"--out already exists: {a.out}")
    sys.path.insert(0, ROOT)
    from wafer.data import WM811K
    t = time.time(); ds = WM811K(a.cache, size=96, split_seed=0)
    lab, val = ds.labeled_subset(a.frac, a.label_seed), np.asarray(ds.val)
    assert len(np.intersect1d(lab, val)) == 0
    idx = np.concatenate([lab, val]).astype(np.int64)
    sh = np.load(os.path.join(a.cache, "wm811k_shapes_dies.npy")).astype(int)[idx]
    RC, meta = [], []
    for s in range(0, len(idx), 1024):
        X = ds.fetch(idx[s:s + 1024], "cpu").numpy()[:, 0]
        for j, x in enumerate(X):
            rc, n, v, h, w = grid_points(down_grid(x, sh[s + j, 0], sh[s + j, 1])); RC.append(rc); meta.append((n, v, h, w))
    meta = np.array(meta, dtype=np.int64); off = np.concatenate([[0], np.cumsum(meta[:, 0])])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, idx=idx, labels=ds.labels[idx], n_lab=len(lab), n_val=len(val), rc=np.concatenate(RC), off=off,
             n_fail=meta[:, 0], n_valid=meta[:, 1], h=meta[:, 2], w=meta[:, 3], dies=sh[:, 2], label_seed=a.label_seed, frac=a.frac)
    print(f"[y19 points] n_lab={len(lab)} n_val={len(val)} points={off[-1]} min_fail={meta[:, 0].min()} sec={time.time() - t:.0f}")


if __name__ == "__main__":
    main()
