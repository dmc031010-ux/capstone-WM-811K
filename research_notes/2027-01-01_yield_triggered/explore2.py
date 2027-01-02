"""탐색 2(판정 아님): 더럽혀 읽기 + 되돌리기 보정, 더 강한 대조군. 사용: python -u explore2.py 회수 시작난수 [상위비율]"""
import sys, time, numpy as np, torch, torch.nn.functional as F
sys.argv, av = [sys.argv[0], "0", "0"], sys.argv[1:]
from explore import *
Q = float(av[2]) if len(av) > 2 else .2; N9 = ["Ce", "Do", "EL", "ER", "Lo", "Ra", "Sc", "NF", "no"]
def logit(m, x): z = np.full((len(x), 9), -30.); z[:, m.classes_] = x @ m.coef_.T + m.intercept_; return z
def soft(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
def em(p, w, it=200):
    """Saerens EM: 이 묶음의 종류 비율을 라벨 없이 추정하고, 학습 때와 같은 0.35제곱 규칙으로 다시 판정."""
    lik = p / w; pi = w / w.sum()
    for _ in range(it): q = lik * pi; q /= q.sum(1, keepdims=True); pi = q.mean(0)
    return lik * pi ** .35
def offset(L, y, lr, w):
    """더럽힌 만큼(-log rho) 이름별로 되돌리는 양 A를 라벨 웨이퍼에서 배운다 (none은 0)."""
    L, y, r, w = (torch.tensor(v, dtype=torch.float64) for v in (L, y, lr, w)); A = torch.zeros(8, dtype=torch.float64, requires_grad=True); o = torch.optim.LBFGS([A], lr=.5, max_iter=60, line_search_fn="strong_wolfe")
    def c(): o.zero_grad(); l = (F.cross_entropy(L + r[:, None] * torch.cat([A, A.new_zeros(1)]), y.long(), reduction="none") * w).sum() / w.sum() + 1e-3 * (A ** 2).sum(); l.backward(); return l
    o.step(c); return np.r_[A.detach().numpy(), 0]
res, per = {}, {}
for r in range(int(av[0])):
    s0 = int(av[1]) + r; g = np.random.default_rng(s0); torch.manual_seed(s0); o = g.permutation(len(Y)); ev, U = o[:12000], o[12000:]; tau = np.quantile(fr[U], 1 - Q)
    s = g.permutation(U[fr[U] >= tau])[:6919]; rd = U[:6919]; y, m = Y[ev], mild[ev]; lo = fr[ev] < tau; A = {}; w0 = (share / np.bincount(Y[s], minlength=9).clip(1))[Y[s]]
    base = fit(X[s], Y[s]); L0 = logit(base, X[ev]); A["무작위 라벨 (목표)"] = fit(X[rd], Y[rd]).predict(X[ev]); A["그대로"] = L0.argmax(1)
    pe = soft(L0); pe[lo] = em(pe[lo], share / share.sum()); A["대조: EM 비율 보정"] = pe.argmax(1)
    lf = np.log(fr + .01); b = np.polyfit(lf[U], X[U], 1); Xr = X - np.outer(lf, b[0]); A["대조: 불량률 성분 제거"] = fit(Xr[s], Y[s]).predict(Xr[ev])
    hid = np.setdiff1d(U, s); hm = hid[fr[hid] < tau]; A["대조: 안 본 것은 none"] = fit(np.r_[X[s], X[g.permutation(hm)[:6919]]], np.r_[Y[s], np.full(6919, 8)]).predict(X[ev])
    ph = soft(logit(base, X[hm])); k = ph.argmax(1); c = ph.max(1) > .8; hs = g.permutation(np.nonzero(c)[0])[:20000]; A["대조: 자기 학습"] = fit(np.r_[X[s], X[hm[hs]]], np.r_[Y[s], k[hs]]).predict(X[ev])
    # 라벨 웨이퍼를 시험 때와 같은 비율(rho)로 더럽힌다
    rho = np.clip(g.choice(fr[hm], len(s)) / tau, .25, 1); t2 = np.minimum(fr[s] / rho, .95); Xd = feat(s, "더럽게", torch.from_numpy(t2).float()); A["대조: 학습에도 잡음"] = fit(np.r_[X[s], Xd], np.tile(Y[s], 2)).predict(X[ev])
    a = offset(logit(base, Xd), Y[s], -np.log(fr[s] / t2), w0); P1 = np.zeros((lo.sum(), 9)); P2 = P1.copy()
    for _ in range(3):
        t = tau * g.uniform(1, 1.15, lo.sum()); z = logit(base, feat(ev[lo], "더럽게", torch.from_numpy(t).float())); P1 += soft(z); P2 += soft(z + np.outer(-np.log(np.maximum(fr[ev[lo]], .005) / t), a))
    for n, p in (("우리: 더럽혀 읽기", P1), ("우리: 더럽혀 읽고 되돌리기", P2)): q = soft(L0); q[lo] = p / 3; A[n] = q.argmax(1)
    for n, p in A.items():
        res.setdefault(n, []).append(report(y, p, m)); c = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); per.setdefault(n, []).append(2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))
    print(f"{r}: 문턱 {tau*100:.1f}%, 되돌리는 양 {dict(zip(N9, a.round(2)))}, {time.time()-t0:.0f}초", flush=True)
print("| 방법 | Macro F1 | 약한 결함 재현율 | none 오경보 | 종류별 F1", N9)
for n, v in res.items(): v = np.array(v); q = v.mean(0); print(f"| {n} | {q[0]:.3f} {v[:,0].round(3).tolist()} | {q[1]:.3f} | {q[2]*100:.2f}% | {np.mean(per[n], 0).round(2).tolist()}")
