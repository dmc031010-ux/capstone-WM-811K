"""none 재현율을 맞춘 비교. 사용: check_threshold.py STEPS"""
from gate1 import *
from sklearn.metrics import f1_score
nat = np.array([(y[H] == c).sum() for c in MAP]); W = (nat / np.bincount(TH))[TH]; Xh = load(HI); res = []; T0 = time.time()
for seed in range(3):
    lab = LAB[seed]; bg = np.random.default_rng(7).permutation(lab[y[lab] == 8])[:3000]
    Xb, hb = load(bg), torch.from_numpy(HW[bg]).to(dev).clamp(max=S)
    rr = np.random.default_rng(10 + seed); inv = {v: k for k, v in MAP.items()}
    X = load(np.concatenate([rr.permutation(lab[y[lab] == inv[t]])[:10] for t in range(1, 7)])); Xr = X.view(6, 10, *X.shape[1:])
    fl = fields(seed, hb.cpu().numpy())
    for name in ('ssl_cp_lo', 'ssl_syn_lo'):
        m, _ = train1(name, seed, Xb, hb, Xr, fl, None, 'llm', int(sys.argv[1])); m.eval()
        with torch.no_grad(): z = torch.cat([m(wm.to_input(unpack2bit(Xh[k:k + 1024]).float())) for k in range(0, len(Xh), 1024)]).float().cpu().numpy()
        np.save(f'logits_{name}_{seed}.npy', z)
        gap = z[:, 1:].max(1) - z[:, 0]; d = z[:, 1:].argmax(1) + 1; e = dict(cond=name, seed=seed)
        for q in (.95, .99):
            p = np.where(gap > np.quantile(gap[TH == 0], q), d, 0); rc = np.array([(p[TH == k] == k).mean() * 100 for k in range(1, 7)])
            e[f'def6@{q}'] = rc.mean(); e[f'rec@{q}'] = rc.round(1).tolist()
        f = [f1_score(TH, np.where(gap > b, d, 0), average='macro', sample_weight=W) * 100 for b in [0.] + list(np.quantile(gap[TH == 0], np.linspace(.9, .9995, 60)))]
        e['macroF1_raw'], e['macroF1_best'] = f[0], max(f); res.append(e); json.dump(res, open('check_threshold.json', 'w'), indent=1); print(e, f'{time.time()-T0:.0f}s', flush=True)
    del fl
