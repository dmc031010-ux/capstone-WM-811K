"""탐색(판정 아님): 불량률 상위 20%에만 라벨이 있을 때, 무엇이 약한 결함을 되살리나. 얼린 SSL 특징 + 선형 분류기, CPU.
사용: python -u explore.py 회수 시작난수"""
import os, sys, time, warnings, numpy as np, torch, torch.nn.functional as F
ROOT = "F:/umm_export/capstone-WM-811K"; sys.path[:0] = [ROOT, ROOT + "/research_notes/문장으로 결함 가르치기/code", ROOT + "/research_notes/2027-01-01_virtual_retest"]
import pick as P
from retest import cells, render
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data"; R = ROOT + "/results/label_pick/"; t0 = time.time()
ds = P.Pool(D, torch.device("cpu")); Y = ds.labels[ds.tr].astype(int); FE = np.load(R + "pool_s0.npz")["f"]; fr = np.load(R + "two_numbers.npy")[:, 0]
HW = torch.from_numpy(np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[ds.tr, :2].astype(np.int64)).clamp(max=96)
mu, sd = FE.mean(0), FE.std(0) + 1e-6; X = ((FE - mu) / sd).astype(np.float64); share = np.bincount(Y, minlength=9) ** .35; net = P.load_net(D + "/enc_s0.pt", torch.device("cpu"), encoder=True).eval()
mild = np.zeros(len(Y), bool)
for k in range(8): mild[Y == k] = fr[Y == k] < np.median(fr[Y == k])


def ratio(c): return (c == 2).sum((1, 2)).float() / (c > 0).sum((1, 2)).clamp(min=1)


def op(c, kind, t=None):
    if kind == "얇게": a = torch.empty(len(c), 1, 1).uniform_(.3, 1); return torch.where((c == 2) & (torch.rand_like(c) > a), 1., c)
    if kind == "외톨이만 얇게":
        f = (c == 2).float()[:, None]; nb = (F.avg_pool2d(f, 3, 1, 1) * 9 - f).round()[:, 0]; a = torch.empty(len(c), 1, 1).uniform_(0, 1); return torch.where((c == 2) & (nb <= 1) & (torch.rand_like(c) > a), 1., c)
    if kind == "더럽게": r = ratio(c); q = ((t - r) / (1 - r).clamp(min=1e-3)).clamp(min=0)[:, None, None]; return torch.where((c == 1) & (torch.rand_like(c) < q), 2., c)


@torch.no_grad()
def feat(i, kind, t=None):
    out = []
    for j in range(0, len(i), 512):
        b = i[j:j + 512]; h = HW[b]; c = cells(ds.fetch(ds.tr[b], torch.device("cpu")).float(), h); z = render(op(c, kind, None if t is None else t[j:j + 512]), h)
        out.append(net.encode_with_spatial(P.wm.to_input(z))[0].float())
    return (torch.cat(out).numpy() - mu) / sd


def fit(x, y, w=None):
    c = np.bincount(y, minlength=9); v = (share / np.maximum(c, 1))[y] * (1 if w is None else w); return LogisticRegression(C=.1, max_iter=150, tol=1e-3).fit(x, y, sample_weight=v / v.mean())


def report(y, p, m):
    c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); f = 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1)
    return [f.mean(), np.mean([(p[(y == k) & m] == k).mean() for k in range(8) if ((y == k) & m).any()]), (p[y == 8] != 8).mean(), f[6], f[4], f[2]]


def proba(m, x): q = np.zeros((len(x), 9)); q[:, m.classes_] = m.predict_proba(x); return q


if __name__ == "__main__":
    res = {}
    for r in range(int(sys.argv[1])):
        s0 = int(sys.argv[2]) + r; g = np.random.default_rng(s0); torch.manual_seed(s0); o = g.permutation(len(Y)); ev, U = o[:12000], o[12000:]; tau = np.quantile(fr[U], .8)
        s = g.permutation(U[fr[U] >= tau])[:6919]; rd = U[:6919]; y, m = Y[ev], mild[ev]; A = {}
        base = fit(X[s], Y[s]); A["무작위 라벨 (목표)"] = fit(X[rd], Y[rd]).predict(X[ev]); A["상위 20%만"] = base.predict(X[ev])
        for kind in ("얇게", "외톨이만 얇게"):
            z = np.concatenate([X[s], feat(s, kind), feat(s, kind)]); yy = np.tile(Y[s], 3); A["학습: " + kind] = fit(z, yy).predict(X[ev])
        lo = fr[ev] < tau; q = proba(base, X[ev]); acc = np.zeros((lo.sum(), 9))
        for _ in range(3): acc += proba(base, feat(ev[lo], "더럽게", torch.from_numpy(tau * g.uniform(1, 1.15, lo.sum())).float())) / 3
        q2 = q.copy(); q2[lo] = acc; A["시험: 더럽게 맞춤"] = q2.argmax(1); q3 = q.copy(); q3[lo] = (acc + q[lo]) / 2; A["시험: 더럽게 + 원래"] = q3.argmax(1)
        w = np.exp(-np.maximum(fr[s] / tau - 1, 0) * 2); A["무게: 덜 심한 쪽"] = fit(X[s], Y[s], w).predict(X[ev])
        lf = np.log(fr + .01)[:, None]; zs = lambda i: np.c_[X[i], (lf[i] - lf.mean()) / lf.std()]; A["특징에 불량률 더함"] = fit(zs(s), Y[s]).predict(zs(ev))
        hid = np.setdiff1d(U, s); hid = hid[fr[hid] < tau]; A["안 본 것은 none"] = fit(np.r_[X[s], X[g.permutation(hid)[:6919]]], np.r_[Y[s], np.full(6919, 8)]).predict(X[ev])
        for n, p in A.items(): res.setdefault(n, []).append(report(y, p, m))
        print(f"{r}: 문턱 불량률 {tau*100:.1f}%, {time.time()-t0:.0f}초", flush=True)
    print("| 방법 | Macro F1 | 약한 결함 재현율 | none 오경보 | Scratch | Loc | Edge-Loc |")
    for n, v in res.items(): v = np.array(v); a = v.mean(0); print(f"| {n} | {a[0]:.3f} ± {v[:,0].std():.3f} | {a[1]:.3f} | {a[2]*100:.2f}% | {a[3]:.3f} | {a[4]:.3f} | {a[5]:.3f} |")
