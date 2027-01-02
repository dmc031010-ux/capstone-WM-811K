"""L18 (사전등록.md). 사용: python ft.py [--smoke]"""
import os, sys, json, time; R = "F:/umm_export/capstone-WM-811K/"; sys.path[:0] = [R, R + "research_notes/문장으로 결함 가르치기/code"]
import numpy as np, torch, torch.nn.functional as F, pick as P
from pick import T, A, wm, set_seed, load_net, sample_prob, predict_probs
Q = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/"; W = Q + "a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; D = Q + "30a07d24ee773f7a5ddf61a471c43811/cc/data/"; O = R + "results/text_ft/"; os.makedirs(O, exist_ok=True)
smoke = "--smoke" in sys.argv; dev = torch.device("cpu" if smoke else "cuda"); steps, bs = (3, 32) if smoke else (1680, 256); ds = P.Pool(D, dev); true = ds.labels; ui = np.load(W + "y5_s0.npz")["Ei"]; b = np.load(R + "research_notes/2027-01-02_글로_시작하는_검사/eblob.npy"); N = len(ui)
assert not np.isin(ui, np.r_[ds.va, ds.te]).any(); rb = (b + np.random.default_rng(0).random(N) * .5).argsort().argsort() / N
def train(s, parts):
    """parts: (웨이퍼 번호, 이름, 배치 안 장수) 목록"""
    set_seed(s); m = load_net(D + f"enc_s{s}.pt", dev, encoder=True); g = np.random.default_rng(s); pr = [sample_prob(y, np.ones(len(y)), .5) for _, y, _ in parts]
    o = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-4); sch, sc = T._make_scheduler(o, steps, max(1, steps // 12)), torch.amp.GradScaler(enabled=dev.type == "cuda"); w0 = next(m.parameters()).detach().clone()
    for t in range(steps):
        m.train(); k = [g.choice(len(i), n, p=p) for (i, _, n), p in zip(parts, pr)]; i = np.concatenate([q[0][z] for q, z in zip(parts, k)]); y = torch.from_numpy(np.concatenate([q[1][z] for q, z in zip(parts, k)]).astype(np.int64)).to(dev)
        with torch.no_grad(): x = wm.to_input(A.hflip(A.rotate(ds.fetch(i, dev))))
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"): l = F.cross_entropy(m(x), y)
        sc.scale(l).backward(); v = sc.get_scale(); sc.step(o); sc.update()
        if sc.get_scale() >= v: sch.step()
    assert np.isfinite(l.item()) and not torch.equal(w0, next(m.parameters())); return m, l.item()
for s in ([0] if smoke else [0, 1, 2]):
    i0 = np.searchsorted(ds.tr, ui); assert (ds.tr[i0] == ui).all(); raw = np.load(R + f"results/label_pick/pool_s{s}.npz")["p0"][i0].argmax(1); ps = np.where(rb >= .8, raw, 8)
    lab = np.load(D + f"splits/random_lab_s{s}.npy"); yl = true[lab]; assert len(lab) == 6919 and not np.isin(lab, ui).any(); print(s, "라벨 5% 종류", np.bincount(yl, minlength=9), "임시 이름", np.bincount(ps, minlength=9), flush=True)
    for a, parts in {"sup5": [(lab, yl, bs)], "ft5": [(lab, yl, bs // 2), (ui, ps, bs // 2)]}.items():
        f = O + f"{a}_s{s}"; t0 = time.time()
        if os.path.exists(f + ".json"): continue
        m, l = train(s, parts); ev = {"val": ds.va, "test": ds.te}
        if smoke: print(a, "loss", round(l, 3), predict_probs(m, ds, ds.va[:256], dev).shape); continue
        res = {n: T._stratify(true[i], predict_probs(m, ds, i, dev), ds.dies[i]) for n, i in ev.items()}; torch.save(m.state_dict(), f + ".pt"); json.dump(res, open(f + ".json", "w")); print(a, s, "Val", round(res["val"]["all"]["macro_f1"], 4), "loss %.3f %.0fs" % (l, time.time() - t0), flush=True)
