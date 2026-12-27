"""y21 집계·판정 (val 만). K4: 묶음 0 runs/y16, 1·2 runs/y20. A, B: runs/y21. ft.history·ft.val.all·ft.last_val.all·valprobs 만 읽는다. --selftest: 판정 함수 시험."""
import json, sys
import numpy as np
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]; I = C.index
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]; LS = [(L, s) for L in range(3) for s in range(3)]; ARM = ("K4", "A", "B")
LIM = {c: -.02 if c == "Near-full" else -.01 for c in MIN}; EPS = 1e-9  # 경계값 (>=) 의 부동소수점 오차만 흡수. 기준값은 그대로


def verdict(kind, dm, dmin, dn=None):
    """dm: 9쌍 macro 차 (LS 순서), dmin: {클래스: 9쌍 평균 차}, dn: 결함→none 9회 평균 차 (B−A)"""
    m = float(np.mean(dm)); g = np.asarray(dm).reshape(3, 3).mean(1); c = [m >= .005 - EPS and bool((g > EPS).all())] if kind == "A" else [m >= .003 - EPS and int((g > EPS).sum()) >= 2, dn < -EPS]
    c.append(all(dmin[k] >= LIM[k] - EPS for k in MIN)); return c, m, g, "통과" if all(c) else "보류" if m > EPS else "미달"


def selftest():
    z = {k: 0. for k in MIN}; bad = dict(z, Loc=-.011); nf = dict(z, **{"Near-full": -.019})
    T = [("A", [.005] * 9, z, None, "통과"), ("A", [.0049] * 9, z, None, "보류"), ("A", [.02] * 6 + [-.001] * 3, z, None, "보류"), ("A", [.01] * 9, bad, None, "보류"), ("A", [.01] * 9, nf, None, "통과"), ("A", [-.001] * 9, z, None, "미달"),
         ("B", [.003] * 9, z, -1, "통과"), ("B", [.003] * 9, z, 0, "보류"), ("B", [.01] * 6 + [-.005] * 3, z, -1, "통과"), ("B", [.03] * 3 + [-.001] * 6, z, -1, "보류"), ("B", [0.] * 9, z, -1, "미달"),
         ("A", [.815 - .810] * 9, z, None, "통과"), ("B", [.813 - .810] * 9, dict(z, Loc=.79 - .80), -1, "통과")]
    ok = True
    for k, d, mn, dn, e in T: g = verdict(k, d, mn, dn)[-1]; ok &= g == e; print("OK  " if g == e else "FAIL", k, e, g)
    print("selftest", ok); return ok


def f1(cm): t = np.diag(cm); return 2 * t / np.maximum(cm.sum(0) + cm.sum(1), 1)


def load(a, L, s):
    r = f"runs/{'y21' if a != 'K4' else 'y16' if L == 0 else 'y20'}"; t = f"{a}_lab{L}" if a != "K4" else f"K4_wc_lab{L}"; d = json.load(open(f"{r}/{t}_s{s}_eval.json", encoding="utf8")); f = d["ft"]; h = f["history"]
    assert d["label_seed"] == L and d["seed"] == s and d["n_labeled"] == 6919 and d["schedule"] == "warmcos" and d["no_test"] and [e["epoch"] for e in h] == list(range(1, 91))
    if a != "K4": assert d["sample_pow"] == .5 and d["shrink"] == (a == "B")
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[e["val_per_class_f1"][c] for c in C] for e in h]); assert np.isfinite(m).all() and abs(m.max() - f["val"]["all"]["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == f["best_epoch"]
    z = np.load(f"{r}/ver3ft_resnet18_{t}_s{s}_valprobs.npz"); cl = np.array(f["last_val"]["all"]["confusion"])
    return dict(best=m.max(), bep=f["best_epoch"], late=m[60:].mean(), sd=m[60:].std(), last=m[89], lpc=pc[60:].mean(0), bpc=f1(np.array(f["val"]["all"]["confusion"])), cl=cl, vi=z["val_idx"], P=z["last"].astype(float))


def err(cm): d = cm[:8, :8]; return np.array([cm[8, :8].sum(), cm[:8, 8].sum(), d.sum() - np.trace(d)])


def main():
    W = {(a, L, s): load(a, L, s) for a in ARM for L, s in LS}; vi = W[("K4", 0, 0)]["vi"]; assert all(np.array_equal(r["vi"], vi) for r in W.values()); print("val_idx 27개 모두 같음\n\n[첫 표] 묶음 seed 팔 | best (ep) | 61-90 | SD | ep90")
    for L, s in LS:
        for a in ARM: r = W[(a, L, s)]; print(f"{L} {s} {a:2s} | {r['best']:.6f} ({r['bep']}) | {r['late']:.6f} | {r['sd']:.4f} | {r['last']:.6f}")
    D = lambda x, y, g: np.array([g(W[(x, *q)]) - g(W[(y, *q)]) for q in LS]); dn = D("B", "A", lambda r: err(r["cl"])[1]).mean()
    for x, y in (("A", "K4"), ("B", "A"), ("B", "K4")):
        dm = D(x, y, lambda r: r["late"]); dc = D(x, y, lambda r: r["lpc"]); mn = {k: float(dc[:, I(k)].mean()) for k in MIN}
        print(f"\n[{x} - {y}] 61-90 macro " + " ".join(f"{v:+.6f}" for v in dm) + f" | 양수 {(dm > 0).sum()}/9 | 묶음 평균 " + " ".join(f"{v:+.6f}" for v in dm.reshape(3, 3).mean(1)) + f" | 평균 {dm.mean():+.6f}")
        for n, k in (("best", "best"), ("ep90", "last"), ("SD", "sd")): v = D(x, y, lambda r: r[k]); print(f"  {n}: " + " ".join(f"{u:+.4f}" for u in v) + f" | 평균 {v.mean():+.6f} 양수 {(v > 0).sum()}/9")
        print("  소수 61-90 평균 차 " + " ".join(f"{k} {v:+.6f}" for k, v in mn.items()))
        if y == "K4" and x == "B": print("  (참고, 판정 없음)"); continue
        c, m, g, v = verdict(x, dm, mn, dn); print(f"  조건 {c}" + (f" 결함->none 차 {dn:+.2f}" if x == "B" else "") + f" => {x} 판정: {v}")
    print("\n[클래스 F1 9회 평균±SD] 61-90 | best");
    for j, c in enumerate(C): print(f"  {c:9s} " + " ".join(f"{a} {np.mean([W[(a, *q)]['lpc'][j] for q in LS]):.4f}±{np.std([W[(a, *q)]['lpc'][j] for q in LS], ddof=1):.4f}" for a in ARM) + " | " + " ".join(f"{a} {np.mean([W[(a, *q)]['bpc'][j] for q in LS]):.4f}" for a in ARM))
    print("  macro     " + " ".join(f"{a} {np.mean([W[(a, *q)]['late'] for q in LS]):.4f}±{np.std([W[(a, *q)]['late'] for q in LS], ddof=1):.4f}" for a in ARM) + " | " + " ".join(f"{a} {np.mean([W[(a, *q)]['best'] for q in LS]):.4f}" for a in ARM))
    print("  61-90 클래스 차 개별 최저 쌍: " + "; ".join(f"{x}-{y} " + ", ".join(f"{k} {D(x, y, lambda r: r['lpc'][I(k)]).min():+.4f}" for k in MIN) for x, y in (("A", "K4"), ("B", "A"))))
    sys.path.insert(0, "C:/Users/annan/umm_y21"); sys.dont_write_bytecode = True
    from wafer.data import WM811K
    from scripts.shrink_aug import down_grid, largest
    ds = WM811K("C:/Users/annan/wafer_cache", size=96, split_seed=0); sh = np.load("C:/Users/annan/wafer_cache/wm811k_shapes_dies.npy"); y = ds.labels[vi]
    print("\n[마지막 epoch 오류 장수, 9회 평균] none->결함 / 결함->none / 결함끼리"); adj = {}
    for q in LS:
        n = np.bincount(ds.labels[ds.labeled_subset(.05, q[0])], minlength=9); p = (np.log(W[("K4", *q)]["P"] + 1e-30) + .5 * np.log(n / n.sum())).argmax(1); adj[q] = np.bincount(y * 9 + p, minlength=81).reshape(9, 9)
        assert np.array_equal(np.bincount(y * 9 + W[("K4", *q)]["P"].argmax(1), minlength=81).reshape(9, 9), W[("K4", *q)]["cl"])
    X = {**{a: {q: W[(a, *q)]["cl"] for q in LS} for a in ARM}, "K4+0.5log": adj}
    for a, d in X.items(): print(f"  {a:10s} " + " / ".join(f"{v:.1f}" for v in np.mean([err(d[q]) for q in LS], 0)) + f" | ep90 macro {np.mean([f1(d[q]).mean() for q in LS]):.4f} | " + " ".join(f"{c} {np.mean([f1(d[q])[j] for q in LS]):.3f}" for j, c in enumerate(C)))
    v = np.array([f1(X["A"][q]).mean() - f1(adj[q]).mean() for q in LS]); print("  A - (K4+0.5log) ep90 macro " + " ".join(f"{u:+.4f}" for u in v) + f" | 평균 {v.mean():+.6f} 양수 {(v > 0).sum()}/9"); v = np.array([f1(adj[q]).mean() - f1(X['K4'][q]).mean() for q in LS]); print(f"  (K4+0.5log) - K4 평균 {v.mean():+.6f} 양수 {(v > 0).sum()}/9")
    print("  회차별 결함->none A " + str([int(err(X['A'][q])[1]) for q in LS]) + " B " + str([int(err(X['B'][q])[1]) for q in LS]))
    print("\n[재현율, 가장 큰 덩어리 크기별, 마지막 epoch 9회 평균] <15 / 15-30 / >30 (장수)")
    for c in ("Scratch", "Loc", "Edge-Loc", "Center"):
        j = np.nonzero(y == I(c))[0]; n = np.array([len(largest(down_grid(ds.fetch([vi[i]], "cpu")[0, 0].numpy(), *sh[vi[i], :2]))) for i in j]); B = [n < 15, (n >= 15) & (n <= 30), n > 30]
        for a in ARM: print(f"  {c:8s} {a:2s} " + " / ".join(f"{np.mean([(W[(a, *q)]['P'][j[b]].argmax(1) == I(c)).mean() for q in LS]):.3f} ({b.sum()})" for b in B))


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1) if "--selftest" in sys.argv else main()
