"""ver3 SimCLR과 비교: 라벨 0장 방법의 Val(또는 Test) Macro F1. 사용: python d2.py va|te"""
import sys; sp = sys.argv[1]; src = open("d1.py", encoding="utf-8").read().split("for s in range(3):\n")[0]; exec(src)
ds_i = np.load("C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/splits/random_%s.npy" % sp); D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"; y = Y[ds_i]; V = np.asarray(M[ds_i]); assert not np.isin(ds_i, ui).any()
big = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[ds_i, 2] >= 1200
@torch.no_grad()
def run(f, z): return torch.cat([f(wm.to_input(unpack2bit(torch.from_numpy(z[i:i + 1024].copy()).to(dev)).float())) for i in range(0, len(z), 1024)]).double().cpu().numpy()
def sc(q):
    g = lambda m: (lambda c: 2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))(np.bincount(y[m] * 9 + q[m], minlength=81).reshape(9, 9)); a = g(np.ones(len(y), bool)); return [a.mean(), a[6], ((y == 6) & (q == 8)).sum(), ((y == 8) & (q == 6)).sum(), g(~big).mean(), g(big).mean()]
for s in range(3):
    U0 = A[s]["E"]; enc = P.load_net(D + f"enc_s{s}.pt", dev, encoder=True).eval(); ft = lambda z: run(lambda x: enc.encode_with_spatial(x)[0], z); print(s, "특징이 저장된 것과 같은가, 최대 차이", float(np.abs(ft(X["u"][:512]) - U0[:512]).max()).__round__(4))
    mu, sd = U0.mean(0), U0.std(0) + 1e-6; U, E = (U0 - mu) / sd, (ft(V) - mu) / sd; n = P.load_net(R + f"results/zero_label_code/sl_out/free_s{s}.pt", dev).eval(); lu, ld = prob(n, X["u"]), prob(n, X["d"]); raw = lu.argmax(1); rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N
    lin = lambda t: LogisticRegression(C=1., max_iter=100).fit(U, t).predict(E)
    for k, q in {"글 모델 그대로 (비라벨로 안 배움)": run(n, V).argmax(1), "덩어리 상위 20%": lin(np.where(rb >= .8, raw, 8)), "미끼 0.10": lin(decoy(lu, ld, .1))}.items(): res.setdefault(k, []).append(sc(q))
print(sp, "| 방법 | Macro F1 (시드 0/1/2) | Scratch F1 | S→none | none→S | Small / Large")
for k, v in res.items(): v = np.array(v); m = v.mean(0); print(f"| {k} | {m[0]:.4f} {v[:,0].round(4).tolist()} | {m[1]:.3f} | {m[2]:.0f} | {m[3]:.0f} | {m[4]:.3f} / {m[5]:.3f}")
