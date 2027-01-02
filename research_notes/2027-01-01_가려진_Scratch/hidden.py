"""가려진 Scratch를 묻는 출력 (사전등록.md). 사용: hidden.py ARM --seed S --data D --out O [--steps N --cpu]   ARM: base full noloc"""
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from scipy import ndimage
from sklearn.metrics import roc_auc_score as auc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "문장으로 결함 가르치기", "code"))
import pick as P
from pick import wm, A, T

E8, K, H = np.ones((3, 3)), 7, 3
ax = lambda n: ((np.arange(96) + .5) * n / 96).astype(int)
up = lambda d: d[np.ix_(ax(d.shape[0]), ax(d.shape[1]))]


def native(x, h, w):
    return x[np.ix_(((np.arange(h) + .5) * 96 / h).astype(int), ((np.arange(w) + .5) * 96 / w).astype(int))]


def pieces(d):
    f = d == 2; l, _ = ndimage.label(f, E8); sz = np.bincount(l.ravel()); sz[0] = 0
    v = np.pad(np.where(f, 1, np.where(d > 0, -1, 0)).astype(np.int8), H)
    r, c = np.nonzero(f & (sz[l] >= 2))
    return np.array([v[y:y + K, z:z + K] for y, z in zip(r, c)], np.int8).reshape(-1, K, K), r, c, l, sz


def near(q, bank):
    b = torch.from_numpy(np.concatenate([np.rot90(z, r, (1, 2)) for z in (bank, bank[:, ::-1]) for r in range(4)]).reshape(-1, K * K).astype(np.float32))
    return (torch.from_numpy(q.reshape(-1, K * K).astype(np.float32)) @ b.T).max(1)[0].numpy() / (K * K)


def paste(base, pts, rng):
    """die 좌표 묶음을 돌리고 뒤집어 바탕의 아무 자리에 놓는다. 반환: 놓인 자리 (90% 이상 웨이퍼 안) 또는 None."""
    p = pts @ np.array([[[1, 0], [0, 1]], [[0, 1], [-1, 0]]])[rng.integers(2)] * np.array([rng.choice([-1, 1]), rng.choice([-1, 1])])
    p = p - p.min(0)
    room = np.array(base.shape) - p.max(0)
    for _ in range(30 if (room > 0).all() else 0):
        q = p + [rng.integers(room[0]), rng.integers(room[1])]
        ok = base[q[:, 0], q[:, 1]] > 0
        if ok.mean() >= .9:
            return q[ok]
    return None


def train_mix(ds, D, lab, rng, n):
    """라벨 5%만으로 만든 세 장 묶음 (n,3,96,96)과 Scratch가 놓인 칸 (n,12,12)."""
    y = ds.labels[ds.tr[lab]]
    small = lab[D[lab].max(1) <= 96]
    nat = lambda i: native(ds.fetch(ds.tr[[i]], None).cpu().numpy().reshape(96, 96), *D[i])
    by = {k: [nat(i) for i in rng.permutation(small[ds.labels[ds.tr[small]] == k])[:300]] for k in (0, 1, 2, 3, 4, 5, 6, 8)}
    bank = {}
    for k in by:
        q = np.concatenate([pieces(d)[0] for d in by[k][:50]])
        bank[k] = q[rng.permutation(len(q))[:1000]]
    S, B = [], []
    for d in by[6]:
        q, r, c, l, sz = pieces(d)
        g = near(q, bank[6]) - np.max([near(q, bank[k]) for k in bank if k != 6], 0)
        m = l == sz.argmax()                                                     # 가장 긴 덩어리 + Scratch에 더 닮은 덩어리
        for j in np.unique(l[r, c]):
            if sz[j] >= 3 and len(q) > 0 and g[l[r, c] == j].mean() > 0:
                m |= l == j
        S.append(np.argwhere(m))
    for k in (0, 2, 4):
        for d in by[k][:100]:
            l, _ = ndimage.label(d == 2, E8); sz = np.bincount(l.ravel()); sz[0] = 0
            B.append(np.argwhere(l == sz.argmax()))
    X, C = np.zeros((n, 3, 96, 96), np.uint8), np.zeros((n, 12, 12), np.float32)
    i, kinds = 0, [0, 1, 2, 3, 4, 5, 8, 8]
    while i < n:
        b = by[kinds[rng.integers(8)]]; b = b[rng.integers(len(b))]
        s, o = paste(b, S[rng.integers(len(S))], rng), paste(b, B[rng.integers(len(B))], rng)
        if s is None or o is None or len(s) < 4:
            continue
        on = np.argwhere(b > 0); r = on[rng.permutation(len(on))[:len(s)]]
        mark = np.zeros_like(b)
        for j, z in enumerate((s, r, o)):
            d = b.copy(); d[z[:, 0], z[:, 1]] = 2; X[i, j] = up(d)
        mark[s[:, 0], s[:, 1]] = 1
        C[i] = up(mark).reshape(12, 8, 12, 8).max((1, 3)); i += 1
    return X, C, len(S), float(np.mean([len(z) for z in S]))


def test_mix(ds, D, lab, seed, per):
    """숨긴 웨이퍼의 시험 짝: 같은 제품의 진짜 Scratch 웨이퍼 / 같은 수의 흩은 불량 / Loc 웨이퍼를 겹침."""
    rng, Y = np.random.default_rng(20 + seed), ds.labels[ds.tr]
    un = np.random.default_rng(77).random(len(Y)) < .5; un[lab] = False; un &= D.max(1) <= 96
    nat = lambda i: native(ds.fetch(ds.tr[[i]], None).cpu().numpy().reshape(96, 96), *D[i])
    key = D[:, 0] * 1000 + D[:, 1]; scr, loc = (np.nonzero(un & (Y == k))[0] for k in (6, 4))
    X, kind = [], []
    for k in (8, 0, 1, 2, 3, 4, 5):
        n = 0
        for b in rng.permutation(np.nonzero(un & (Y == k))[0]):
            i, j = scr[key[scr] == key[b]], loc[(key[loc] == key[b]) & (loc != b)]
            if len(i) and len(j) and n < per:
                db, di, dj = nat(b), nat(rng.choice(i)), nat(rng.choice(j))
                on = np.argwhere(db > 0); r = on[rng.permutation(len(on))[:int((di == 2).sum())]]
                sc = db.copy(); sc[r[:, 0], r[:, 1]] = 2
                X.append(np.stack([up(np.where((db > 0) & (o == 2), 2, db)) for o in (di, sc * (sc == 2), dj)])); kind.append(k); n += 1
    return np.array(X, np.uint8), np.array(kind)


class Ask(nn.Module):
    """12x12 칸마다 Scratch 점수 하나. 웨이퍼 답은 칸 점수의 부드러운 최댓값."""
    def __init__(self, ch):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(ch, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, f, v):
        z = self.c(f)[:, 0].float().masked_fill(v[:, 0] <= 0, -20.)
        return torch.logsumexp(z.flatten(1), 1) - np.log(5.), z


def bn_eval(m, on):
    for q in m.modules():
        if isinstance(q, nn.modules.batchnorm._BatchNorm):
            q.train(not on)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["base", "full", "noloc", "joint"]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1680); ap.add_argument("--n", type=int, default=3000); ap.add_argument("--per", type=int, default=120)
    ap.add_argument("--cpu", action="store_true"); a = ap.parse_args()
    js = os.path.join(a.out, f"{a.arm}_s{a.seed}.json")
    if os.path.exists(js):
        return print("이미 있음", js)
    t0, s = time.time(), a.seed
    dev = torch.device("cpu" if a.cpu else "cuda")
    ds = P.Pool(a.data, dev)
    D = np.load(os.path.join(a.data, "wm811k_shapes_dies.npy"))[ds.tr, :2].astype(int)
    lab = np.searchsorted(ds.tr, np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")))
    assert (ds.tr[lab] == np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy"))).all()
    TX, kind = test_mix(ds, D, lab, s, a.per)
    if a.arm != "base":
        X, C, ns, ms = train_mix(ds, D, lab, np.random.default_rng(300 + s), a.n)
        X, C = torch.from_numpy(X).to(dev), torch.from_numpy(C).to(dev)
        print(f"묶음 {len(X)}개, Scratch {ns}장(평균 {ms:.0f} die), 칸 비율 {C.mean():.3f}, {time.time()-t0:.0f}s", flush=True)
    idx, rng = ds.tr[lab], np.random.default_rng(s)                              # 여기부터 pick.fit 과 같은 순서
    P.set_seed(s)
    m = P.load_net(os.path.join(a.data, f"enc_s{s}.pt"), dev, encoder=True)
    st = torch.get_rng_state()
    ch = m.encode_with_spatial(wm.to_input(ds.fetch(idx[:2], dev)))[1].shape[1] if a.arm != "base" else 0
    ask = Ask(ch).to(dev) if ch else None
    torch.set_rng_state(st); P.set_seed(s)
    prob = P.sample_prob(ds.labels[idx], np.ones(len(idx)), 0.)
    par = list(m.parameters()) + (list(ask.parameters()) if ask else [])
    o = torch.optim.AdamW(par, lr=1.5e-3, weight_decay=3e-4)
    sch, sc = T._make_scheduler(o, a.steps, max(a.steps // 12, 1)), torch.amp.GradScaler(enabled=dev.type == "cuda")
    r2, best, every = np.random.default_rng(900 + s), -1., max(a.steps // 30, 1)

    def mixed():
        j = torch.from_numpy(r2.integers(len(X), size=48)).to(dev)
        xm, cm = X[j].float(), C[j]
        if r2.random() < .5:
            xm, cm = xm.flip(-1), cm.flip(-1)
        n90 = int(r2.integers(4)); xm, cm = torch.rot90(xm, n90, (-2, -1)), torch.rot90(cm, n90, (-2, -1))
        return wm.to_input(xm.flatten(0, 1)[:, None]), cm

    for t in range(1, a.steps + 1):
        m.train()
        b = idx[rng.choice(len(idx), 256, p=prob)]
        with torch.no_grad():
            x = wm.to_input(A.hflip(A.rotate(ds.fetch(b, dev))))
        y = torch.from_numpy(ds.labels[b]).to(dev)
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            if a.arm == "joint":                                                 # 겹친 웨이퍼를 같은 배치로 (BN 통계가 학습과 평가에서 같게)
                xm, cm = mixed()
                f, f12, v12 = m.encode_with_spatial(torch.cat([x, xm]))
                f, f12, v12, g12, u12 = f[:256], f12[:256], v12[:256], f12[256:], v12[256:]
            else:
                f, f12, v12 = m.encode_with_spatial(x)
            ce = F.cross_entropy(m.fc(f), y); loss = ce; q = torch.zeros(1)
            if ask:
                w, _ = ask(f12, v12)
                q = F.binary_cross_entropy_with_logits(w, (y == 6).float())
                if a.arm != "joint":
                    xm, cm = mixed()
                    bn_eval(m, True)
                    _, g12, u12 = m.encode_with_spatial(xm)
                    bn_eval(m, False)
                w, z = ask(g12, u12); w = w.view(-1, 3)
                tgt = torch.zeros_like(w); tgt[:, 0] = 1
                q = q + F.binary_cross_entropy_with_logits(w, tgt, pos_weight=torch.tensor(2., device=dev))
                if a.arm in ("full", "joint"):
                    z = z.view(-1, 3, 12, 12); ok = u12.view(-1, 3, 12, 12) > 0
                    ct = torch.zeros_like(z); ct[:, 0] = cm
                    q = q + F.binary_cross_entropy_with_logits(z[ok], ct[ok], pos_weight=torch.tensor(5., device=dev))
                loss = ce + .5 * q
        sc.scale(loss).backward()
        if t == 1:
            print("첫 손실", round(ce.item(), 3), round(q.item(), 3), "| 기울기 0인 묶음", [n for n, p_ in m.named_parameters() if p_.grad is None or p_.grad.abs().sum() == 0][:4], flush=True)
        k0 = sc.get_scale(); sc.step(o); sc.update()
        if sc.get_scale() >= k0:
            sch.step()
        if t % every == 0:
            v = P.compute_metrics(ds.labels[ds.va], P.predict_probs(m, ds, ds.va, dev)) if a.steps >= 100 else {"macro_f1": float(t)}
            if v["macro_f1"] > best:
                best, bt, keep = v["macro_f1"], t, {n: {k: q_.detach().clone() for k, q_ in z_.state_dict().items()} for n, z_ in (("m", m), ("ask", ask)) if z_}
                bv = v
    assert np.isfinite(loss.item())
    m.load_state_dict(keep["m"]); m.eval()
    if ask:
        ask.load_state_dict(keep["ask"])
    sco = {"logit": [], "prob": [], "ask": []}
    with torch.no_grad():
        for z in torch.from_numpy(TX).flatten(0, 1).split(256):
            f, f12, v12 = m.encode_with_spatial(wm.to_input(z[:, None].float().to(dev)))
            l = m.fc(f).float(); sco["logit"].append(l[:, 6]); sco["prob"].append(l.log_softmax(1)[:, 6])
            if ask:
                sco["ask"].append(ask(f12, v12)[0])
    res = dict(arm=a.arm, seed=s, val=bv, best_step=bt, auc={})
    for n, v in sco.items():
        if v:
            v = torch.cat(v).cpu().numpy().reshape(-1, 3)
            res["auc"][n] = {int(k): [auc([1] * (kind == k).sum() + [0] * (kind == k).sum(), np.r_[v[kind == k, 0], v[kind == k, j]]) for j in (1, 2)] for k in np.unique(kind)}
    torch.save(keep, js.replace(".json", ".pt")); json.dump(res, open(js, "w"))
    av = {n: np.mean([v[k] for k in range(6)], 0).round(3).tolist() for n, v in res["auc"].items()}
    cmx = np.array(bv["confusion"]) if "confusion" in bv else np.zeros((9, 9), int)
    print(f"[{a.arm} s{s}] Val {best:.4f}@{bt} Scratch {bv.get('per_class_f1', {}).get('Scratch')} S->none {cmx[6, 8]} none->S {cmx[8, 6]} | 결함 6종 바탕 AUC [흩은, Loc] {av} | {time.time()-t0:.0f}s"
          + (f" GPU {torch.cuda.max_memory_allocated()/2**30:.1f}GB" if dev.type == "cuda" else ""), flush=True)


if __name__ == "__main__":
    main()
