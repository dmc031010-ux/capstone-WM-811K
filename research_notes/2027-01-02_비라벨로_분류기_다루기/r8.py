"""8회차 ver3 몸통 위에서의 비교. 사용: r8.py SEED"""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from peakmem import peak
Q = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/"; W = Q + "a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; S = Q + "30a07d24ee773f7a5ddf61a471c43811/cc/data/splits/"
s, t0 = int(sys.argv[1]), time.time(); Y = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
tr = np.setdiff1d(np.flatnonzero(Y >= 0), np.r_[np.load(S + "random_va.npy"), np.load(S + "random_te.npy")])
d = dict(np.load(W + f"y5_s{s}.npz"))
import torch; sys.path.insert(0, os.getcwd()); torch.set_num_threads(2)
from scripts.run_dp_kd_resnet18_ver3 import build_resnet18_1ch
from wafer.models import to_input
from wafer.data import unpack2bit
CA = "F:/umm_export/umm_models/wafer_cache/"; net = build_resnet18_1ch(); r_ = net.load_state_dict({k: v for k, v in torch.load(CA + f"ver3/runs/resnet18/p0.05/seed{s if s < 2 else 0}/simclr_random_cut_e50.pt", map_location="cpu", weights_only=True).items() if not k.startswith("fc.")}, strict=False); print("missing", r_.missing_keys, "unexpected", r_.unexpected_keys)
net.fc = torch.nn.Identity(); net.cuda().eval(); PK = np.load(CA + "wm811k_96_packed.npy", mmap_mode="r")
with torch.inference_mode():
    for k in "UE": ix = d[k + "i"]; d[k] = np.concatenate([net(to_input(unpack2bit(torch.from_numpy(np.array(PK[ix[q:q + 512]])).cuda()))).float().cpu().numpy() for q in range(0, len(ix), 512)])
del net; torch.cuda.empty_cache(); print("특징", d["U"].shape, "%.0fs" % (time.time() - t0), flush=True)
u, e = Y[d["Ui"]], Y[d["Ei"]]; mu, sd = d["U"].mean(0), d["U"].std(0) + 1e-6; U, E = (((d[k] - mu) / sd).astype("f4") for k in "UE"); N = len(U)
j = np.searchsorted(tr, d["Ui"]); assert (tr[j] == d["Ui"]).all(); pu = np.load(f"results/label_pick/pool_s{s}.npz")["p0"][j]
w = np.where(e == 8, (u == 8).sum() / (u != 8).sum() * (e != 8).sum() / (e == 8).sum(), 1.); dev = np.random.default_rng(66).random(len(e)) < .5
b = np.load(W + "y5_blob.npy"); rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N; I, O = np.flatnonzero(rb >= .8), np.flatnonzero(rb < .8)
def lin(X, t, C=1., sw=None):
    q = LogisticRegression(C=C, max_iter=100).fit(X, t, sample_weight=sw).predict(E); o = []
    for h in (dev, ~dev): c = np.zeros((9, 9)); np.add.at(c, (e[h], q[h]), w[h]); o.append(100 * (2 * np.diag(c) / (c.sum(0) + c.sum(1) + 1e-9)).mean())
    return o

T = np.full(N, 8); T[I] = pu[I].argmax(1); text = lin(U, T)[1]; res = []
for K in (30, 100, 300):
    q = KMeans(K, n_init=1, random_state=100 * s, max_iter=20).fit(U[I]); bi = I[q.transform(U[I]).argmin(0)]; g = np.random.default_rng(0).choice(O, 300, replace=False)
    lab = max(lin(U[np.r_[bi, g]], np.r_[u[bi], np.full(300, 8)], C) for C in (1., 10., 100.))[1]; t = T.copy(); t[bi] = u[bi]
    res.append([s, K, text, lab, lin(U, t, 1., np.where(np.isin(np.arange(N), bi), 100., 1.))[1]]); print(s, K, "글만 %.1f 라벨만 %.1f 합치기 %.1f" % tuple(res[-1][2:]), "%.0fs" % (time.time() - t0), flush=True)
np.save(f"results/head_unl/r8_s{s}.npy", np.array(res)); print("peak", peak())
