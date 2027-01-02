"""비라벨 새 사용법 (사전등록.md). 사용: python m.py 시드 팔... [--smoke]   팔: sup, 이름, 이름0(비라벨 0장 대조)"""
import os, sys, json, time; R = "F:/umm_export/capstone-WM-811K/"; sys.path[:0] = [R, R + "research_notes/문장으로 결함 가르치기/code"]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pick as P
from pick import T, A, wm, set_seed, load_net, sample_prob, predict_probs
D = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"; O = R + "results/unl_new/"; os.makedirs(O, exist_ok=True)
gs = "--gpusmoke" in sys.argv; smoke = gs or "--smoke" in sys.argv; av = [a for a in sys.argv[1:] if a[0] != "-"]; seed, arms = int(av[0]), av[1:]; dev = torch.device("cpu" if smoke and not gs else "cuda"); steps, bs, nu = (3, 32, 64) if smoke else (1680, 256, 512)
ds = P.Pool(D, dev); lab = np.load(D + f"splits/random_lab_s{seed}.npy"); yl = ds.labels[lab]; hid = np.setdiff1d(ds.tr, np.concatenate([np.load(D + f"splits/random_lab_s{s}.npy") for s in range(3)]))
LB = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); fr = np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); un = np.sort(np.random.default_rng(0).permutation(np.flatnonzero((LB < 0) & (fr >= .02)))[:500 if smoke else 100000]); UP = torch.from_numpy(np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy", mmap_mode="r")[un].reshape(-1, 96, 24)).to(dev)
view = lambda x: wm.to_input(A.hflip(A.rotate(x)))
sys.path.insert(0, R + "research_notes/2027-01-01_virtual_retest"); from retest import cells, render
SZ = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[:, :2].astype(np.int64).clip(max=96); LW = None
def chance(x, hw):
    """불량 개수는 그대로, 자리는 반지름별 평소 불량률(LW)만 따르는 우연 쌍둥이."""
    c = cells(x, hw); e = torch.arange(96, device=x.device) + .5; a, b = e[None] / hw[:, :1] * 2 - 1, e[None] / hw[:, 1:] * 2 - 1; rad = (torch.hypot(a[:, :, None], b[:, None]) * 10).long().clamp(max=10)
    k = (LW[rad] - torch.log(-torch.log(torch.rand_like(c).clamp(1e-9, 1 - 1e-7)))).masked_fill(c == 0, -1e9).flatten(1); n = (c == 2).sum((1, 2)); rk = torch.empty_like(k).scatter_(1, k.argsort(1, descending=True), torch.arange(k.shape[1], device=k.device, dtype=k.dtype).expand_as(k)); return render(torch.where(c > 0, torch.where(rk.view_as(c) < n[:, None, None], 2., 1.), 0.), hw)
def profile():
    """비라벨 2,000장에서 잰 반지름별 상대 불량률 (이름 안 씀)."""
    j = np.arange(min(2000, len(un))); x, hw = P.unpack2bit(UP[j[0]:len(j)]).float(), torch.from_numpy(SZ[un[j]]).to(dev); c = cells(x, hw); e = torch.arange(96, device=dev) + .5; rad = (torch.hypot((e[None] / hw[:, :1] * 2 - 1)[:, :, None], (e[None] / hw[:, 1:] * 2 - 1)[:, None]) * 10).long().clamp(max=10)
    q = ((c == 2).sum((1, 2)) / (c > 0).sum((1, 2)).clamp(min=1)) < .3; f, d = (torch.stack([((rad == z) & m).sum((1, 2)).float()[q].sum() for z in range(11)]) for m in (c == 2, c > 0)); return torch.log((f / d.clamp(min=1)) / (f.sum() / d.sum()) + .05)
class Rev(torch.autograd.Function):
    @staticmethod
    def forward(c, x): return x.view_as(x)
    @staticmethod
    def backward(c, g): return -.1 * g
def nce(z, name):
    """두 회전본 짝짓기, 상대는 같은 임시 이름뿐."""
    n = len(z) // 2; a, b = F.normalize(z[:n].float(), dim=1), F.normalize(z[n:].float(), dim=1); s = (a @ b.T / .2).masked_fill(name[:, None] != name[None], -1e4); return F.cross_entropy(s, torch.arange(n, device=z.device))
def talk(m, h, hu, y):
    s = F.normalize(h.float(), dim=1) @ F.normalize(hu.float(), dim=1).T / .1; return F.cross_entropy(m.fc(s.softmax(1) @ hu.float()), y)
def train2(m, g, gu, p, kind, zero, o, sch, sc):
    """M4 veto: 임시 이름의 기울기와 부호가 어긋난 라벨 기울기를 지운다. M5 worst: 비라벨의 여유(1등-2등)를 가장 빨리 줄이는 쪽으로 가중치를 밀고 라벨 기울기를 잰다."""
    W = list(m.parameters()); bn = [(b, b.momentum) for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]; log = []; FU, FL = [torch.zeros_like(w) for w in W], [torch.zeros_like(w) for w in W]; amp = lambda: torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda")
    def hush(on):
        for b, k in bn: b.momentum = 0. if on else k
    for t in range(steps):
        m.train(); i = g.choice(len(lab), bs, p=p); y = torch.from_numpy(yl[i].astype(np.int64)).to(dev); j = gu.integers(0, len(lab) if zero else len(un), bs)
        with torch.no_grad(): u = ds.fetch(lab[j], dev) if zero else P.unpack2bit(UP[torch.from_numpy(j).to(dev)]); x, a, b = view(ds.fetch(lab[i], dev)), view(u), view(u)
        hush(True)
        if kind != "worst":
            with torch.no_grad(), amp(): z = m(a).float(); nm = z.argmax(1) if kind == "veto" else torch.multinomial(z.softmax(1), 1)[:, 0]
        with amp():
            if kind != "worst": lu = F.cross_entropy(m(b), nm)
            else: q = m(a).topk(2, 1).values; lu = (q[:, 0] - q[:, 1]).float().mean()
        gu_ = torch.autograd.grad(sc.scale(lu), W); hush(False); k = sc.get_scale(); gu_ = [z / k for z in gu_]; ok = all(torch.isfinite(z).all() for z in gu_)
        if kind == "worst" and ok:
            n = torch.sqrt(sum((z ** 2).sum() for z in gu_)) + 1e-12; d = [.05 * z / n for z in gu_]
            with torch.no_grad():
                for w, z in zip(W, d): w.sub_(z)
        o.zero_grad(set_to_none=True)
        with amp(): l = F.cross_entropy(m(x), y)
        sc.scale(l).backward(); kept = 1.
        with torch.no_grad():
            if kind == "worst" and ok:
                for w, z in zip(W, d): w.add_(z)
            if kind == "veto" and ok:
                M = [(w.grad * z) > 0 for w, z in zip(W, gu_)]; kept = (sum(q.sum() for q in M) / sum(q.numel() for q in M)).item()
                for w, q in zip(W, M): w.grad.mul_(q)
            if kind == "share" and ok and all(torch.isfinite(w.grad).all() for w in W):
                for w, z, fu, fl in zip(W, gu_, FU, FL): fu.mul_(.98).add_(z ** 2); fl.mul_(.98).add_((w.grad / k) ** 2)
                cu, cl = (sum(q.sum() for q in Z) for Z in (FU, FL)); rt = [2 * (fu / cu) / (fu / cu + fl / cl + 1e-20) for fu, fl in zip(FU, FL)]; old = [w.clone() for w in W]; kept = (sum(q.clamp(max=1).sum() for q in rt) / sum(q.numel() for q in rt)).item()
        sc.step(o); sc.update()
        if kind == "share" and ok and kept < 1:
            with torch.no_grad():
                for w, w0, q in zip(W, old, rt): w.copy_(w0 + (w - w0) * q)
        log.append((l.item(), lu.item(), kept)) if t % 210 == 0 or t == steps - 1 else None
        if sc.get_scale() >= k: sch.step()
    assert np.isfinite(log[-1]).all(); return m.eval(), np.round(log, 3).tolist()
def train3(m, g, gu, p, zero, o, sch):
    """M9 agree: 라벨 배치를 반으로 나눠 각각 한 걸음 가 본 두 모델이 비라벨에 같은 답을 하게 만든다. 벌의 기울기 크기는 라벨 기울기의 절반으로 맞춘다."""
    from torch.func import functional_call as fc; names, W = zip(*m.named_parameters()); bn = [(b, b.momentum) for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]; log = []; nrm = lambda G: torch.sqrt(sum((z.detach() ** 2).sum() for z in G)) + 1e-12
    amp = lambda: torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"); t0 = time.time()
    for t in range(steps):
        m.train(); i = g.choice(len(lab), bs, p=p); y = torch.from_numpy(yl[i].astype(np.int64)).to(dev); j = gu.integers(0, len(lab) if zero else len(un), bs)
        with torch.no_grad(): u = view(ds.fetch(lab[j], dev) if zero else P.unpack2bit(UP[torch.from_numpy(j).to(dev)])); x = view(ds.fetch(lab[i], dev))
        with amp(): z = m(x)
        z = z.float(); h = bs // 2; ga = torch.autograd.grad(F.cross_entropy(z[:h], y[:h]), W, retain_graph=True); gb = torch.autograd.grad(F.cross_entropy(z[h:], y[h:]), W); gl = [(c + d) / 2 for c, d in zip(ga, gb)]; e = .05 / nrm(gl)
        for q, k in bn: q.momentum = 0.
        pa, pb = ([(w.detach() - e * q).requires_grad_() for w, q in zip(W, G)] for G in (ga, gb)); o2 = []
        for pw in (pa, pb):
            with amp(): o2.append(fc(m, dict(zip(names, pw)), (u,)).float().log_softmax(1))
        for q, k in bn: q.momentum = k
        la, lb = o2; ex = ((la.exp() - lb.exp()) * (la - lb)).sum(1).mean() / 2; gp = torch.autograd.grad(ex, pa + pb); gp = [c + d for c, d in zip(gp[:len(W)], gp[len(W):])]; c = (.5 * nrm(gl) / nrm(gp)).clamp(max=100.)
        for w, a, b in zip(W, gl, gp): w.grad = a + c * b
        assert torch.isfinite(nrm([w.grad for w in W])) and (t != 60 or time.time() - t0 < 25), "너무 느림 또는 발산"; o.step(); sch.step()
        if t % 210 == 0 or t == steps - 1: log.append((F.cross_entropy(z, y).item(), ex.item(), c.item())); print("걸음", t, np.round(log[-1], 4).tolist(), "%.0fs" % (time.time() - t0), flush=True)
    return m.eval(), np.round(log, 5).tolist()
def train(arm):
    set_seed(seed); m = load_net(D + f"enc_s{seed}.pt", dev, encoder=True); g = np.random.default_rng(seed); gu = np.random.default_rng(seed + 50); p = sample_prob(yl, np.ones(len(yl)), .5); kind, zero = arm.rstrip("0"), arm.endswith("0")
    adv = nn.Sequential(nn.Linear(36, 128), nn.ReLU(), nn.Linear(128, 64)).to(dev); ps = [*m.parameters(), *(adv.parameters() if kind == "forget" else [])]; o = torch.optim.AdamW(ps, lr=1.5e-3, weight_decay=3e-4); sch, sc = T._make_scheduler(o, steps, max(1, steps // 12)), torch.amp.GradScaler(enabled=dev.type == "cuda"); log = []
    if kind == "agree": return train3(m, g, gu, p, zero, o, sch)
    if kind in ("veto", "worst", "share"): return train2(m, g, gu, p, kind, zero, o, sch, sc)
    for t in range(steps):
        m.train(); i = g.choice(len(lab), bs, p=p); y = torch.from_numpy(yl[i].astype(np.int64)).to(dev); ex = torch.zeros((), device=dev)
        with torch.no_grad():
            x = view(ds.fetch(lab[i], dev))
            if kind != "sup":
                n = nu if kind in ("talk", "mix") else nu // 2; j = gu.integers(0, len(lab) if zero else len(un), n); u = ds.fetch(lab[j], dev) if zero else P.unpack2bit(UP[torch.from_numpy(j).to(dev)])
                if kind == "twin": u = chance(u.float(), torch.from_numpy(SZ[(lab if zero else un)[j]]).to(dev))
                x = torch.cat([x, view(u)] + ([view(u)] if kind == "forget" else []))
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            h = m.encode_with_spatial(x)[0]; l = F.cross_entropy(m.fc(h[:bs]), y)
        if kind == "twin": ex = -(m.fc(h[bs:].float()).log_softmax(1)[:, [5, 7, 8]].logsumexp(1)).mean()
        if kind == "talk": ex = talk(m, h[:bs], h[bs:], y)
        if kind == "forget":
            with torch.no_grad(): nm = m.fc(h[bs:bs + nu // 2].float()).argmax(1)
            ex = nce(adv(Rev.apply(h[bs:].float())), nm)
        sc.scale(l + ex).backward(); v = sc.get_scale(); sc.step(o); sc.update(); log.append((l.item(), ex.item())) if t % 210 == 0 or t == steps - 1 else None
        if sc.get_scale() >= v: sch.step()
    assert np.isfinite(log[-1]).all(); return m.eval(), np.round(log, 3).tolist()
LW = profile(); print('반지름별 상대 불량률', LW.exp().cpu().numpy().round(2).tolist())
for a in arms:
    f = O + f"{a}_s{seed}"; t0 = time.time()
    if os.path.exists(f + ".json") and not smoke: print(a, "이미 있음"); continue
    m, lg = train(a)
    if smoke: print(a, lg); continue
    r = {n: T._stratify(ds.labels[i], predict_probs(m, ds, i, dev), ds.dies[i]) for n, i in (("hidden", hid), ("val", ds.va))}; r["log"] = lg; torch.save(m.state_dict(), f + ".pt"); json.dump(r, open(f + ".json", "w"))
    c = r["hidden"]["all"]["confusion"]; print(a, seed, "숨긴 %.4f Val %.4f | Scr %.3f/%.3f S>n %d n>S %d | %.0fs" % (r["hidden"]["all"]["macro_f1"], r["val"]["all"]["macro_f1"], r["hidden"]["all"]["per_class_f1"]["Scratch"], r["val"]["all"]["per_class_f1"]["Scratch"], c[6][8], c[8][6], time.time() - t0), lg, flush=True)
