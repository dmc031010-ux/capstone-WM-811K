"""2단계: 클래스당 실제 결함 10장. 사용: gate1.py STEPS OUT.json SEEDS SYN(llm|limit)"""
from gate0 import *
ENC = M + 'ver3/runs/wmr131k_rzp/p0.05/seed{}/diegrid_similar_die_wmr131k_rzp_e50.pt'
# 이름: (SSL, 추가 재료, 최고 학습률)
CONF = {'real': (0, None, 4e-3), 'real_cp': (0, 'cp', 4e-3), 'real_syn': (0, 'syn', 4e-3),
        'ssl_real_hi': (1, None, 4e-3), 'ssl_real_lo': (1, None, 1e-3),
        'ssl_cp_hi': (1, 'cp', 4e-3), 'ssl_cp_lo': (1, 'cp', 1e-3),
        'ssl_syn_hi': (1, 'syn', 4e-3), 'ssl_syn_lo': (1, 'syn', 1e-3)}


def init(ssl, seed):
    torch.manual_seed(seed); m = wm.build_model('wmr131k_rzp', 7)
    if ssl:
        ck = torch.load(ENC.format(seed), map_location='cpu', weights_only=True)
        sd = next((ck[k] for k in ('enc', 'model', 'state_dict', 'encoder') if k in ck and isinstance(ck[k], dict)), ck)
        sd = {k: v for k, v in sd.items() if not k.startswith('fc.')}
        miss, unexp = m.load_state_dict(sd, strict=False); print('  missing', miss, 'unexpected', unexp, flush=True)
        assert set(miss) <= {'fc.weight', 'fc.bias'}, 'encoder not loaded'
    return m.to(dev)


def train1(name, seed, Xb, hb, Xr, fl, sc, syn, steps, bs=256):
    ssl, extra, lr = CONF[name]; m = init(ssl, seed); torch.manual_seed(seed)
    o = torch.optim.AdamW(m.parameters(), lr / 2, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, lr, steps)
    for _ in range(steps):
        with torch.no_grad():
            i = torch.randint(len(Xb), (bs,), device=dev); x = unpack2bit(Xb[i]).float(); hw = hb[i]; w = torch.ones(bs, device=dev)
            k = torch.randint(6, (bs,), device=dev); t = k + 1
            xr = unpack2bit(Xr[k, torch.randint(Xr.shape[1], (bs,), device=dev)]).float()
            none = torch.rand(bs, device=dev) < .25
            use = (torch.rand(bs, device=dev) < .5) & ~none if extra else torch.zeros_like(none)
            if extra == 'cp':
                bad = A.hflip(A.rotate((xr == 2).float())) > 0
                c = bad & (x == 1)
            elif extra == 'syn':
                v = torch.randint(fl.shape[2], (bs,), device=dev); q = fl[i, k, v].float() / 255
                if syn == 'limit':
                    s = sc[i, k, v]; q = q * s[:, None, None]; w = torch.where(use, (s > 0).float(), w)
                c = (G.to_pixels(torch.rand_like(q) < q, hw) & (x[:, 0] == 1))[:, None]
            if extra:
                painted = torch.where(c, 2., x); w = torch.where(use & ~c.any((1, 2, 3)), 0., w)
                xr = torch.where(use[:, None, None, None], painted, xr)
            x = torch.where(none[:, None, None, None], x, xr); t = torch.where(none, 0, t)
            x = A.hflip(A.rotate(x))
        l = (F.cross_entropy(m(wm.to_input(x)), t, reduction='none') * w).sum() / w.sum()
        o.zero_grad(); l.backward(); o.step(); sch.step()
    return m, l.item()


if __name__ == '__main__':
    steps, out, syn, T0, res = int(sys.argv[1]), sys.argv[2], sys.argv[4], time.time(), []
    Xh = load(HI)
    for seed in map(int, sys.argv[3]):
        lab = LAB[seed]; bg = np.random.default_rng(7).permutation(lab[y[lab] == 8])[:3000]
        Xb, hb = load(bg), torch.from_numpy(HW[bg]).to(dev).clamp(max=S)
        rr = np.random.default_rng(10 + seed); inv = {v: k for k, v in MAP.items()}
        shots = np.concatenate([rr.permutation(lab[y[lab] == inv[t]])[:10] for t in range(1, 7)])
        X = load(shots); Xr = X.view(6, 10, *X.shape[1:])
        fl = fields(seed, hb.cpu().numpy()); cv = cell_values(unpack2bit(Xb).float(), hb); sc = torch.zeros(fl.shape[:3], device=dev)
        torch.manual_seed(500 + seed)
        if syn == 'limit':
            for k in range(6):
                for v in range(fl.shape[2]):
                    for a in range(0, len(bg), 500):
                        sc[a:a + 500, k, v] = limit_scale(fl[a:a + 500, k, v].float() / 255, cv[a:a + 500])[0]
        for name in CONF:
            m, l = train1(name, seed, Xb, hb, Xr, fl, sc, syn, steps); e = evaluate(m, Xh)
            res.append(dict(cond=name, seed=seed, steps=steps, syn=syn, loss=l, shots=shots.tolist(), **e)); json.dump(res, open(out, 'w'), indent=1)
            print(f"{name:12} s{seed} mean7 {e['mean7']:.1f} defects6 {e['mean6']:.1f}", e['recall'], f'loss {l:.3f} {time.time()-T0:.0f}s', flush=True)
        del fl, sc
