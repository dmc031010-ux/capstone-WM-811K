"""y18 웨이퍼 숫자 7개. `C:/Users/annan/AppData/Local/Temp/err_an/sig.py` 의 특징 계산 부분을 그대로 옮김 (AUC 분석 부분은 뺌).
라벨 5% (labeled_subset(0.05, label_seed)) 와 val 만 계산한다. test 행은 쓰지 않는다. CPU 만.
h, w 가 모두 96 이하면 96×96 맵을 원래 칩 격자로 되돌리고 (floor((arange(h)+0.5)*96/h)), 넘으면 96×96 맵을 그대로 쓴다.
열: 0 log1p(최대 덩어리 칩 수) 1 log1p(두 번째 덩어리) 2 log1p(최대 덩어리 가로·세로 중 긴 쪽) 3 log(p), p=(불량+1)/(유효+2)
    4 최대 덩어리 / 전체 불량 5 뚜렷함 max(0, 3·5·7 창 (불량−n·p)/sqrt(n·p·(1−p)+0.5) 최댓값) 6 log(dies)  (dies = wm811k_shapes_dies.npy 3번째 열)
python -X utf8 debate/y18/y18_sig.py --out runs/y18/sig7_lab0_p0.05.npz"""
import argparse, os, sys, time
import numpy as np
from scipy.ndimage import label as cc, uniform_filter

WY = "C:/Users/annan/umm_y18"; C = "C:/Users/annan/wafer_cache"
NAMES = ["log1p_cc1", "log1p_cc2", "log1p_ext1", "log_p", "cc1_frac", "signif", "log_dies"]


def down_grid(x96, H, W):
    """96×96 → 원래 칩 격자 (max(H,W) ≤ 96 일 때). 그 밖에는 그대로."""
    if max(H, W) <= 96:
        return x96[np.ix_(((np.arange(H) + .5) * 96 / H).astype(int), ((np.arange(W) + .5) * 96 / W).astype(int))]
    return x96


def sig7_grid(x, D):
    """x: 격자 (0 밖, 1 정상, 2 불량). sig.py 의 식과 같음."""
    f = x > 1.5; v = x > .5; n = v.sum(); k = f.sum(); p = (k + 1) / (n + 2)
    L, m = cc(f, np.ones((3, 3))); q = np.bincount(L.ravel())[1:] if m else np.array([0])
    b = np.sort(q)[::-1]; ext = 0
    if m:
        r, c = np.where(L == 1 + q.argmax()); ext = max(np.ptp(r), np.ptp(c)) + 1
    sg = 0
    for w in (3, 5, 7):
        a = np.rint(uniform_filter(f.astype(float), w, mode='constant') * w * w)
        nn = np.rint(uniform_filter(v.astype(float), w, mode='constant') * w * w)
        sg = max(sg, ((a - nn * p) / np.sqrt(nn * p * (1 - p) + .5)).max())
    return [np.log1p(b[0]), np.log1p(b[1] if len(b) > 1 else 0), np.log1p(ext), np.log(p), b[0] / max(k, 1), sg, np.log(D)]


def compute(ds, idx, shapes, bs=1024):
    F = []
    for s in range(0, len(idx), bs):
        X = ds.fetch(idx[s:s + bs], 'cpu').numpy()[:, 0]
        for j, x in enumerate(X):
            H, W, D = shapes[idx[s + j]]
            F.append(sig7_grid(down_grid(x, H, W), D))
    return np.array(F, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--label_seed", type=int, default=0)
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU 만 (main 에서만 설정, import 하는 쪽에는 영향 없음)
    if os.path.exists(a.out):
        sys.exit(f"--out already exists: {a.out}")
    sys.path.insert(0, WY); sys.dont_write_bytecode = True
    from wafer.data import WM811K
    t = time.time(); ds = WM811K(C, size=96, split_seed=0)
    lab = ds.labeled_subset(0.05, a.label_seed); val = np.asarray(ds.val)
    assert len(np.intersect1d(lab, val)) == 0
    idx = np.concatenate([lab, val]).astype(np.int64)
    shapes = np.load(C + '/wm811k_shapes_dies.npy').astype(int)
    F = compute(ds, idx, shapes)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, idx=idx, F=F, names=np.array(NAMES), n_lab=len(lab), n_val=len(val), label_seed=a.label_seed)
    print(f"[y18 sig] n_lab={len(lab)} n_val={len(val)} finite={np.isfinite(F).all()} sec={time.time() - t:.0f}")


if __name__ == "__main__":
    main()
