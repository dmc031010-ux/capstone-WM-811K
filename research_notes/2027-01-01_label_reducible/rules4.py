"""라벨 몫의 흔들림(부트스트랩) 대 기존 규칙 (모래판: 얼린 SSL 특징 36칸 + 선형 분류기, 학습 분할만). 사용: rules2.py 회수 첫묶음(rand|ours) 시작난수"""
import sys, time, warnings, itertools
import numpy as np, torch
sys.path.insert(0, "F:/umm_export/capstone-WM-811K/research_notes/문장으로 결함 가르치기/code"); sys.path.insert(0, "F:/umm_export/capstone-WM-811K")
from pick import balanced_pick
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
warnings.filterwarnings("ignore"); torch.set_num_threads(4)
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"
y = np.load(D + "wm811k_labels.npy"); va, te = (np.load(D + f"splits/random_{k}.npy") for k in ("va", "te"))
Y = y[np.setdiff1d(np.nonzero(y >= 0)[0], np.concatenate([va, te]))]; z = np.load("F:/umm_export/capstone-WM-811K/results/label_pick/pool_s0.npz"); F, P0 = z["f"], z["p0"]
X = ((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float64); share = np.bincount(Y, minlength=9) ** .35; t0 = time.time(); R, FIRST, S0 = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
PAIRS = lambda seen: list(itertools.combinations(seen, 2))


def fit(i):
    c = np.bincount(Y[i], minlength=9); w = (share / np.maximum(c, 1))[Y[i]]; return LogisticRegression(C=.1, max_iter=120, tol=1e-3).fit(X[i], Y[i], sample_weight=w / w.mean())


def prob(m, i): p = np.full((len(i), 9), 1e-9); p[:, m.classes_] = m.predict_proba(X[i]); return p


def robin(lists, n):
    out, used = [], set()
    for z in itertools.zip_longest(*lists):
        for x in z:
            if x is not None and x not in used:
                used.add(x); out.append(x)
                if len(out) == n: return np.array(out)


def badge(p, h, n, taken, g):
    """기울기 특징 (p - e_hat) x h 위의 k-means++ (Ash 2020)."""
    a = torch.from_numpy(p - np.eye(9)[p.argmax(1)]).float(); h = torch.from_numpy(np.c_[h, np.ones(len(h))]).float(); nn = (a ** 2).sum(1) * (h ** 2).sum(1)
    d = nn.clone(); d[torch.from_numpy(taken)] = 0; out = []; tg = torch.Generator().manual_seed(int(g.integers(1 << 30)))
    for _ in range(n):
        i = int(torch.searchsorted(torch.cumsum(d.double(), 0), torch.rand(1, generator=tg, dtype=torch.float64) * d.double().sum())); i = min(i, len(d) - 1); out.append(i)
        d = torch.minimum(d, (nn + nn[i] - 2 * (a @ a[i]) * (h @ h[i])).clamp(min=0)); d[i] = 0
    return np.array(out)


def boot(i, h, g, K=16):
    """라벨을 다시 뽑은(베이즈 부트스트랩) 분류기 K개의 확률 (K, N, 9)."""
    c = np.bincount(Y[i], minlength=9); w = (share / np.maximum(c, 1))[Y[i]]; out = []
    for _ in range(K):
        e = g.exponential(size=len(i)); m = LogisticRegression(C=.1, max_iter=80, tol=3e-3).fit(X[i], Y[i], sample_weight=w * e / (w * e).mean()); q = np.zeros((len(h), 9), np.float32); q[:, m.classes_] = m.predict_proba(h); out.append(q)
    return np.stack(out)


def pick(rule, p, h, n, taken, seen, g, B=None):
    if rule == "흔들림 비례": m = B.mean(0); mi = (B * np.log(B + 1e-9)).sum(2).mean(0) - (m * np.log(m + 1e-9)).sum(1); return balanced_pick(np.maximum(mi, 1e-9)[:, None], n, taken, np.arange(1), g)[0]
    if rule == "이름별 흔들림": return balanced_pick(B.var(0) + 1e-12, n, taken, seen, g)[0]
    if rule == "이름별 흔들림 제곱근": return balanced_pick(B.std(0) + 1e-9, n, taken, seen, g)[0]
    s = np.sort(p, 1); mar = s[:, -1] - s[:, -2]; mar[taken] = 9; free = ~taken
    if rule == "무작위": return g.permutation(np.nonzero(free)[0])[:n]
    if rule == "여유(margin)": return np.argsort(mar)[:n]
    if rule == "엔트로피": e = (p * np.log(p + 1e-12)).sum(1); e[taken] = 9; return np.argsort(e)[:n]
    if rule == "확률 여유(PowerMargin)": k = np.log(np.maximum(1 - mar, 1e-9)) + g.gumbel(size=len(mar)); k[taken] = -99; return np.argsort(-k)[:n]
    if rule == "BADGE": return badge(p, h, n, taken, g)
    if rule == "이름별 여유": q = p.argmax(1); return robin([(lambda c: c[np.argsort(mar[c])])(np.nonzero((q == k) & free)[0]) for k in seen], n)
    if rule == "이름 고르게": return balanced_pick(p, n, taken, seen, g)[0]
    if rule == "F1 손해 비례": q = (p * (1 - p) / p[free].sum(0))[:, seen].sum(1, keepdims=True); return balanced_pick(q, n, taken, np.arange(1), g)[0]
    if rule == "경계별 맨 위부터": return robin([np.argsort(np.where(taken, 1, -p[:, a] * p[:, b]))[:n] for a, b in PAIRS(seen)], n)
    if rule == "경계 고르게": q = np.stack([p[:, a] * p[:, b] for a, b in PAIRS(seen)], 1); return balanced_pick(q, n, taken, np.arange(q.shape[1]), g)[0]


RULES = ["무작위", "여유(margin)", "이름 고르게", "경계 고르게", "흔들림 비례", "이름별 흔들림", "이름별 흔들림 제곱근"]; res, cnt = {}, {}
for r in range(R):
    g = np.random.default_rng(S0 + r); o = g.permutation(len(Y)); ev, U = o[:30000], o[30000:]; M = len(U); no = np.zeros(M, bool)
    sc = lambda m: f1_score(Y[ev], m.predict(X[ev]), average=None, labels=range(9))
    s1 = g.permutation(M)[:277] if FIRST == "rand" else balanced_pick(P0[U], 277, no, np.arange(9), g)[0]; t1 = no.copy(); t1[s1] = True; p1 = prob(fit(U[s1]), U); seen = np.unique(Y[U[s1]]); B1 = boot(U[s1], X[U], np.random.default_rng(r + 7))
    for rule in RULES:
        s = np.r_[s1, pick(rule, p1, X[U], 1107, t1, seen, np.random.default_rng(r), B1)]; assert len(np.unique(s)) == 1384; m = fit(U[s]); res.setdefault((rule, 1384), []).append(sc(m)); cnt.setdefault((rule, 1384), []).append(np.bincount(Y[U[s]], minlength=9))
        t2 = no.copy(); t2[s] = True; s = np.r_[s, pick(rule, prob(m, U), X[U], 5535, t2, np.unique(Y[U[s]]), np.random.default_rng(r + 50), boot(U[s], X[U], np.random.default_rng(r + 9)) if "흔들림" in rule else None)]; assert len(np.unique(s)) == 6919; res.setdefault((rule, 6919), []).append(sc(fit(U[s]))); cnt.setdefault((rule, 6919), []).append(np.bincount(Y[U[s]], minlength=9))
    print(r, f"{time.time()-t0:.0f}s", flush=True)
M2 = {q: (np.array(res[q, 1384]).mean(1) + np.array(res[q, 6919]).mean(1)) / 2 for q in RULES}
for n in (1384, 6919):
    for q in RULES: v = np.array(res[q, n]); print(n, f"{q:14s} {v.mean():.4f} ± {v.mean(1).std():.4f} | 종류별", np.round(v.mean(0), 2).tolist(), "| 장수", np.mean(cnt[q, n], 0).round().astype(int).tolist())
top = max(RULES[:4], key=lambda q: M2[q].mean()); ours = max(RULES[4:], key=lambda q: M2[q].mean()); d = (M2[ours] - M2[top]) * 100
print(f"가장 강한 상대 {top} {M2[top].mean():.4f} | 우리 중 최고 {ours} {M2[ours].mean():.4f} | 차이 {d.round(2).tolist()} 평균 {d.mean():+.2f}%p, {(d > 0).sum()}/{R}승 => {'계속' if d.mean() >= 1 and (d > 0).sum() >= 5 else '탈락'}")
