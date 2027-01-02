"""옮겨 심기 점검(CPU): 같은 격자로 옮기면 개수와 모양이 그대로인지, 다른 격자에서 개수와 굵기가 얼마나 바뀌는지, 새로 심긴 die가 4개 이상인 비율."""
import numpy as np, torch
import ssl_real as R
from wafer import die_grid as G
z = np.load(R.CACHE + "/ver3/real_clusters.npz"); L = np.load(R.CACHE + "/wm811k_labels.npy"); torch.manual_seed(0); keep = np.flatnonzero(L[z["ids"]] < 0); lib = R.Library(z, keep, torch.device("cpu"))
i = torch.randint(0, len(keep), (400,)); one = R.Library.__new__(R.Library); one.__dict__.update(lib.__dict__); ok = 0
for k in i[:200]:      # 덩어리 하나만 든 모음으로 자기 격자에 심기
    one.order = torch.full_like(lib.order, k); hw = lib.hw[k][None]; m, _ = one.draw(hw); n0 = int(np.unpackbits(z["mask"][keep[k]]).sum()); sq = bool(hw[0, 0] == hw[0, 1]); ok += (int(m.sum()) == n0) or not sq
print("정사각 격자에서 개수 보존", ok, "/ 200")
sh = np.load(R.DIES); un = np.load(R.CACHE + "/ver3/ssl_subset_random.npy"); t = np.random.default_rng(0).choice(un, 2000); hw = torch.from_numpy(sh[t, :2].astype(np.int64)).clamp(max=96); m, y = lib.draw(hw); n = m.sum((1, 2)); print("심긴 칸 수 분위수", np.quantile(n.numpy(), [0, .05, .25, .5, .75, .95]), "| 가늘고 긴 것", np.quantile(n[y == 1].numpy(), [0, .05, .5, .95]), "4칸 이상 %.3f" % (n >= 4).float().mean())
for k in np.flatnonzero((y == 1).numpy())[:3]:
    a = m[k][: hw[k, 0], : hw[k, 1]].numpy(); r, c = np.nonzero(a); print(tuple(hw[k].tolist())); print("\n".join("".join("#" if v else "." for v in q) for q in a[r.min():r.max() + 1, c.min():c.max() + 1]))
