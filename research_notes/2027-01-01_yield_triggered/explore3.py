"""탐색 3(판정 아님): 라벨이 정하는 얇게 하기. none은 모든 불량이 잡음이므로 고르게 지우고, 결함은 바탕 잡음의 몫만 지운다.
사용: python -u explore3.py 회수 시작난수"""
import sys, time, numpy as np, torch, torch.nn.functional as F
sys.argv, av = [sys.argv[0], "0", "0"], sys.argv[1:]
from explore import *
N9 = ["Ce", "Do", "EL", "ER", "Lo", "Ra", "Sc", "NF", "no"]


def local(c, k):
    """die마다 k x k 이웃의 불량률 (웨이퍼 안의 die만 센다)."""
    f, d = (c == 2).float()[:, None], (c > 0).float()[:, None]; a = lambda z: F.avg_pool2d(z, k, 1, k // 2)
    return (a(f) / a(d).clamp(min=1e-6))[:, 0]


def floor_level(c, q=.35, k=7):
    """바탕 잡음 수준: 7x7 이웃 불량률의 낮은 쪽 분위수."""
    m = local(c, k); m = torch.where(c > 0, m, torch.full_like(m, 9.)).flatten(1).sort(1).values; n = (c > 0).sum((1, 2)); return m[torch.arange(len(c)), (n * q).long().clamp(max=m.shape[1] - 1)].clamp(min=.005)


def thin(c, y, target, mode):
    """target: 바라는 바탕 잡음 수준. 불량 하나를 지울 확률 = (1 - alpha) x (그 불량이 잡음일 확률)."""
    none = (y == 8)[:, None, None]; r = ratio(c)[:, None, None]; b0 = floor_level(c)[:, None, None]; t = target[:, None, None]
    pn = torch.where(none, torch.ones_like(c), (b0 / local(c, 3).clamp(min=1e-6)).clamp(max=1)); al = torch.where(none, t / r.clamp(min=1e-6), t / b0).clamp(max=1)
    keep = (y == 5) | (y == 7); act = torch.ones(len(c), dtype=torch.bool)
    if mode == "none만": act = y == 8
    if mode == "결함만": act = y != 8
    act = (act & ~keep)[:, None, None]; return torch.where(act & (c == 2) & (torch.rand_like(c) < (1 - al) * pn), 1., c)


@torch.no_grad()
def tfeat(i, target, mode):
    out, nr = [], []
    for j in range(0, len(i), 512):
        b = i[j:j + 512]; h = HW[b]; c = thin(cells(ds.fetch(ds.tr[b], torch.device("cpu")).float(), h), torch.from_numpy(Y[b]), target[j:j + 512], mode); nr.append(ratio(c)); out.append(net.encode_with_spatial(P.wm.to_input(render(c, h)))[0].float())
    return (torch.cat(out).numpy() - mu) / sd, torch.cat(nr).numpy()


if __name__ == "__main__":
    res, per = {}, {}
    for r in range(int(av[0])):
        s0 = int(av[1]) + r; g = np.random.default_rng(s0); torch.manual_seed(s0); o = g.permutation(len(Y)); ev, U = o[:12000], o[12000:]; tau = np.quantile(fr[U], .8)
        s = g.permutation(U[fr[U] >= tau])[:6919]; rd = U[:6919]; y, m = Y[ev], mild[ev]; A = {}; hm = np.setdiff1d(U, s); hm = hm[fr[hm] < tau]
        A["무작위 라벨 (목표)"] = fit(X[rd], Y[rd]).predict(X[ev]); A["그대로"] = fit(X[s], Y[s]).predict(X[ev])
        lf = np.log(fr + .01); be = np.polyfit(lf[U], X[U], 1)[0]; Xr = X - np.outer(lf, be); A["대조: 불량률 성분 제거"] = fit(Xr[s], Y[s]).predict(Xr[ev]); tg = torch.from_numpy(g.choice(fr[hm], len(s))).float(); q = lambda z, n: z - np.outer(np.log(n + .01), be)
        for mode in ("none만", "결함만", "둘 다"):
            z, n = tfeat(s, tg, mode); A[f"라벨이 정하는 얇게: {mode}"] = fit(np.r_[X[s], z], np.tile(Y[s], 2)).predict(X[ev])
            if mode == "둘 다": A["둘 다 + 불량률 성분 제거"] = fit(np.r_[Xr[s], q(z, n)], np.tile(Y[s], 2)).predict(Xr[ev]); print("   얇게 한 뒤 불량률 중앙값(%)", {N9[k]: (round(float(np.median(fr[s][Y[s] == k]) * 100), 1), round(float(np.median(n[Y[s] == k]) * 100), 1), round(float(np.median(fr[mild & (Y == k)]) * 100), 1) if k < 8 else round(float(np.median(fr[Y == 8]) * 100), 1)) for k in range(9)}, "(라벨, 얇게, 실제 약한 쪽)")
        for n, p in A.items(): res.setdefault(n, []).append(report(y, p, m)); c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); per.setdefault(n, []).append(2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))
        print(f"{r}: {time.time()-t0:.0f}초", flush=True)
    print("| 방법 | Macro F1 | 약한 결함 재현율 | none 오경보 | 종류별 F1", N9)
    for n, v in res.items(): v = np.array(v); q = v.mean(0); print(f"| {n} | {q[0]:.3f} {v[:,0].round(3).tolist()} | {q[1]:.3f} | {q[2]*100:.2f}% | {np.mean(per[n], 0).round(2).tolist()}")
