"""1단계: 실제 결함 0장. 사용: gate0.py STEPS OUT.json SEEDS(예: 012)"""
import sys, time, json, importlib
sys.path.insert(0, r"F:\umm_export\capstone-WM-811K")
import numpy as np, torch, torch.nn.functional as F
from wafer import die_grid as G, augment as A, models as wm
from wafer.data import unpack2bit
M = 'F:/umm_export/umm_models/wafer_cache/'; dev = 'cuda'; S = 96
y = np.load(M + 'wm811k_labels.npy').astype(int)
HW = np.load('F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy')[:, :2].astype(np.int64)
P = np.load(M + 'wm811k_96_packed.npy', mmap_mode='r')
MAP = {8: 0, 6: 1, 4: 2, 2: 3, 0: 4, 1: 5, 3: 6}   # 0 none, 1..6 = P1..P6
NAMES = ['none', 'Scratch', 'Loc', 'Edge-Loc', 'Center', 'Donut', 'Edge-Ring']

# 분할은 이전 예비 실험(evo.py)과 같다. 숨긴 웨이퍼 = 학습 80% 중 세 시드의 5% 라벨에 안 든 것
g = np.random.default_rng(0)
tr = np.concatenate([(lambda i: i[:int(round(.8 * len(i)))])(g.permutation(np.nonzero(y == c)[0])) for c in range(9)])
hid = np.zeros(len(y), bool); hid[tr] = 1; LAB = []
for sd in range(3):
    g = np.random.default_rng(sd); L = []
    for c in range(9):
        i = g.permutation(tr[y[tr] == c]); i = i[:int(round(.05 * len(i)))]; L.append(i); hid[i] = 0
    LAB.append(np.concatenate(L))
r7 = np.random.default_rng(7); H = np.nonzero(hid)[0]
HI = np.concatenate([r7.permutation(H[y[H] == c])[:(4000 if c == 8 else 800)] for c in MAP])
TH = np.array([MAP[a] for a in y[HI]])


def load(i):
    o = np.argsort(i); a = np.empty((len(i),) + P.shape[1:], P.dtype); a[o] = P[i[o]]
    return torch.from_numpy(a).to(dev)


def cell_values(x, hw):
    i = torch.arange(S, device=dev) * 2 + 1
    r, c = (i * S) // (2 * hw[:, :1]), (i * S) // (2 * hw[:, 1:])
    inside = (r < S)[:, :, None] & (c < S)[:, None, :]
    b = torch.arange(len(x), device=dev)[:, None, None]
    return x[b, 0, r.clamp(max=S - 1)[:, :, None], c.clamp(max=S - 1)[:, None, :]] * inside


def fields(seed, hw, variants=2):
    """배경마다 결함 6종 x variants 장의 확률 그림 (uint8)."""
    draw = importlib.import_module(f'gen_{seed}').draw; rng = np.random.default_rng(1000 + seed)
    out = np.zeros((len(hw), 6, variants, S, S), np.uint8)
    for n, (R, C) in enumerate(hw):
        for k in range(6):
            for v in range(variants):
                p = draw(k + 1, int(R), int(C), rng); assert p.shape == (R, C) and np.isfinite(p).all()
                out[n, k, v, :R, :C] = np.round(p.clip(0, 1) * 255)
    return torch.from_numpy(out).to(dev)


def limit_scale(f, cv, lo=10., hi=30.):
    """기대 로그우도비가 U(lo,hi) nat 이 되는 배율. 원래 세기로도 lo 미만이면 0 (학습 제외)."""
    ok = cv > 0; N = ok.sum((1, 2)).clamp(min=1)
    r = ((cv == 2).sum((1, 2)) / N).clamp(max=.95).maximum(1. / N)[:, None, None]

    def llr(s):
        q = (r + s[:, None, None] * f * (1 - r)).clamp(max=1 - 1e-6)
        return ((q * (q / r).log() + (1 - q) * ((1 - q) / (1 - r)).log()) * ok).sum((1, 2))
    full = llr(torch.ones(len(f), device=dev)); t = lo + (hi - lo) * torch.rand(len(f), device=dev)
    a, b = torch.zeros(len(f), device=dev), torch.ones(len(f), device=dev)
    for _ in range(16):
        m = (a + b) / 2; up = llr(m) < t; a, b = torch.where(up, m, a), torch.where(up, b, m)
    return torch.where(full < lo, 0., b), full


def evaluate(m, X):
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(wm.to_input(unpack2bit(X[k:k + 1024]).float())) for k in range(0, len(X), 1024)]).argmax(1).cpu().numpy()
    m.train(); cm = np.zeros((7, 7), int); np.add.at(cm, (TH, p), 1)
    rc = cm.diagonal() / cm.sum(1) * 100
    return dict(mean7=rc.mean(), mean6=rc[1:].mean(), recall=rc.round(1).tolist(), confusion=cm.tolist())


def train(cond, seed, Xb, hb, fl, sc, steps, bs=256):
    torch.manual_seed(seed); m = wm.build_model('wmr131k_rzp', 7).to(dev)
    o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps)
    for _ in range(steps):
        with torch.no_grad():
            i = torch.randint(len(Xb), (bs,), device=dev); x = unpack2bit(Xb[i]).float(); hw = hb[i]; w = torch.ones(bs, device=dev)
            if cond == 'hand':
                d, t = G.draw_defects(hw)
            else:
                k, v = torch.randint(6, (bs,), device=dev), torch.randint(fl.shape[2], (bs,), device=dev); t = k + 1
                q = fl[i, k, v].float() / 255
                if cond == 'limit':
                    s = sc[i, k, v]; q = q * s[:, None, None]; w = (s > 0).float()
                d = torch.rand_like(q) < q
            none = torch.rand(bs, device=dev) < .25; t = torch.where(none, 0, t); w = torch.where(none, 1., w)
            c = G.to_pixels(d, hw) & (x[:, 0] == 1) & (t > 0)[:, None, None]
            t = torch.where(c.sum((1, 2)) > 0, t, 0)
            x = A.hflip(A.rotate(torch.where(c[:, None], 2., x)))
        l = (F.cross_entropy(m(wm.to_input(x)), t, reduction='none') * w).sum() / w.sum()
        o.zero_grad(); l.backward(); o.step(); sch.step()
    return m, l.item()


if __name__ == '__main__':
    steps, out, T0, res = int(sys.argv[1]), sys.argv[2], time.time(), []
    Xh = load(HI); print('hidden', np.bincount(TH), flush=True)
    for seed in map(int, sys.argv[3]):
        lab = LAB[seed]; bg = np.random.default_rng(7).permutation(lab[y[lab] == 8])[:3000]
        Xb, hb = load(bg), torch.from_numpy(HW[bg]).to(dev).clamp(max=S)
        fl = fields(seed, hb.cpu().numpy()); cv = cell_values(unpack2bit(Xb).float(), hb)
        sc = torch.zeros(fl.shape[:3], device=dev); full = torch.zeros_like(sc)
        torch.manual_seed(500 + seed)
        for k in range(6):
            for v in range(fl.shape[2]):
                for a in range(0, len(bg), 500):
                    sc[a:a + 500, k, v], full[a:a + 500, k, v] = limit_scale(fl[a:a + 500, k, v].float() / 255, cv[a:a + 500])
        info = dict(dropped_pct=(sc == 0).float().mean((0, 2)).mul(100).tolist(), median_scale=[sc[:, k][sc[:, k] > 0].median().item() for k in range(6)],
                    median_full_nats=full.permute(1, 0, 2).flatten(1).median(1).values.tolist())
        print(f'seed {seed} fields {time.time()-T0:.0f}s', {k: np.round(v, 2).tolist() for k, v in info.items()}, flush=True)
        for cond in ('hand', 'llm', 'limit'):
            m, l = train(cond, seed, Xb, hb, fl, sc, steps); e = evaluate(m, Xh)
            res.append(dict(cond=cond, seed=seed, steps=steps, loss=l, **e, info=info))
            json.dump(res, open(out, 'w'), indent=1)
            print(f"{cond:6} s{seed} mean7 {e['mean7']:.1f} defects6 {e['mean6']:.1f}", dict(zip(NAMES, e['recall'])), f'loss {l:.3f} {time.time()-T0:.0f}s', flush=True)
        del fl, sc, full
    print('peak GPU GB', torch.cuda.max_memory_allocated() / 1e9)
