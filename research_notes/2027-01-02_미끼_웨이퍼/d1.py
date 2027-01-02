"""1단계: 미끼로 임시 이름 거르기 (사전등록.md). 사용: python d1.py"""
import os, sys, time, warnings; os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "3"
import numpy as np, torch; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
W = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; R = "F:/umm_export/capstone-WM-811K/"; C = "F:/umm_export/umm_models/wafer_cache/"; t0 = time.time()
sys.path[:0] = [R, R + "research_notes/문장으로 결함 가르치기/code"]; import pick as P; from wafer.data import unpack2bit; from wafer import models as wm
dev = torch.device("cuda"); Y = np.load(C + "wm811k_labels.npy"); A = [np.load(W + f"y5_s{s}.npz") for s in range(3)]; ui, ei = A[0]["Ei"], A[0]["Ui"]; assert (np.load(W + "v1_r1_s0.npz")["Ui"] == ui).all() and not np.isin(ui, ei).any()
M = np.load(C + "wm811k_96_packed.npy", mmap_mode="r"); X = {"u": np.asarray(M[ui]), "e": np.asarray(M[ei]), "d": np.load(W + "x1_maps.npz")["rad"]}; b = np.load(R + "research_notes/2027-01-02_글로_시작하는_검사/eblob.npy")
u, e = Y[ui], Y[ei]; N = len(u); w = np.ones(N); I = ["Ce", "Do", "EL", "ER", "Lo", "Ra", "Sc", "NF", "no"]; res = {}
def f1(q): c = np.zeros((9, 9)); np.add.at(c, (e, q), w); f = 200 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9); return np.r_[f.mean(), f]
w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.)
@torch.no_grad()
def prob(n, z): return torch.cat([n(wm.to_input(unpack2bit(torch.from_numpy(z[i:i + 1024].copy()).to(dev)).float())).double().log_softmax(1) for i in range(0, N, 1024)]).cpu().numpy()
margin = lambda l: l[:, :8].max(1) - l[:, 8]
def decoy(lu, ld, q, say=False):
    nu, nd, su, sd = lu.argmax(1), ld.argmax(1), margin(lu), margin(ld); t = nu.copy(); info = {}
    for k in range(8):
        i = nu == k
        if not i.any(): continue
        same = (nd[i] == k).mean()
        if same >= .5: info[I[k]] = f"그대로 둠(미끼 {same:.0%})"; continue
        v = np.sort(su[i]); T = len(v) - np.arange(len(v)); D = np.array([(sd[nd == k] >= x).sum() for x in v]); ok = np.flatnonzero((D + 1) / T <= q); c = v[ok[0]] if len(ok) else np.inf
        t[i & (su < c)] = 8; kept = t == k; info[I[k]] = f"{i.sum()}->{kept.sum()}장, 맞은 비율 {(u[i]==k).mean():.2f}->{(u[kept]==k).mean() if kept.any() else 0:.2f}"
    if say: print("  ", info, flush=True)
    return t
for s in range(3):
    U, E = A[s]["E"], A[s]["U"]; mu, sd = U.mean(0), U.std(0) + 1e-6; U, E = (U - mu) / sd, (E - mu) / sd; n = P.load_net(R + f"results/zero_label_code/sl_out/free_s{s}.pt", dev).eval(); lu, le, ld = prob(n, X["u"]), prob(n, X["e"]), prob(n, X["d"]); raw = lu.argmax(1)
    lin = lambda t: LogisticRegression(C=1., max_iter=100).fit(U, t).predict(E)
    rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N; print(s, "미끼에 결함 이름이 붙은 비율", round(float((ld.argmax(1) != 8).mean()), 3), "진짜", round(float((raw != 8).mean()), 3))
    T = {"글 모델 그대로 (비라벨로 안 배움)": None, "거르지 않고 다시 배움": raw, "덩어리 상위 20%": np.where(rb >= .8, raw, 8), "확신도 0.95": np.where(lu.max(1) >= np.log(.95), raw, 8), "미끼 0.10 (등록)": decoy(lu, ld, .1, True), "참고: 미끼 0.01": decoy(lu, ld, .01), "참고: 미끼 0.05": decoy(lu, ld, .05), "참고: 미끼 0.20": decoy(lu, ld, .2), "상한: 이름이 모두 맞음": u}
    for k, t in T.items(): res.setdefault(k, []).append(f1(le.argmax(1) if t is None else lin(t)))
    print(s, "%.0fs" % (time.time() - t0), flush=True)
print("방법 | Macro F1 | 종류별", I)
for k, v in res.items(): v = np.array(v); print(f"{k} | {v[:,0].mean():.1f} {v[:,0].round(1).tolist()} | {v[:,1:].mean(0).round(0).astype(int).tolist()}")
