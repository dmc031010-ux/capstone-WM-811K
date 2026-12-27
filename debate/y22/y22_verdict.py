"""y22 집계·판정 (val 만). K4: 묶음 0 runs/y16, 1·2 runs/y20. G: runs/y22. ft.history·ft.val.all·ft.last_val.all·valprobs 만 읽는다. --selftest: 판정 함수 시험."""
import json, sys
import numpy as np
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]; I = C.index; SC = 6
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]; LS = [(L, s) for L in range(3) for s in range(3)]; ARM = ("K4", "G"); LIM = {c: -.02 if c == "Near-full" else -.01 for c in MIN}; EPS = 1e-9  # 02 C1: 경계값 (>=) 의 부동소수점 오차만 흡수


def verdict(ds, dm, db, dmin):
    """9쌍 차 (LS 순서): ds = 500~1199 Scratch, dm = 61-90 macro, db = 1200+ Scratch; dmin = {클래스: 9쌍 평균 차}"""
    two = lambda v: int((np.asarray(v).reshape(3, 3).mean(1) > EPS).sum()) >= 2; a, b = float(np.mean(ds)), float(np.mean(dm))
    c = [a >= .02 - EPS and two(ds), b >= .003 - EPS and two(dm), float(np.mean(db)) >= -.02 - EPS, all(dmin[k] >= LIM[k] - EPS for k in MIN)]; return c, "통과" if all(c) else "보류" if a > EPS and b > EPS else "미달"


def selftest():
    z = {k: 0. for k in MIN}; u = lambda v: [v] * 9
    T = [(u(.021), u(.0031), u(0.), z, "통과"), (u(.019), u(.0031), u(0.), z, "보류"), (u(.021), u(.0029), u(0.), z, "보류"), (u(.03), u(.01), u(-.021), z, "보류"), (u(.03), u(.01), u(0.), dict(z, Loc=-.011), "보류"), (u(.03), u(.01), u(0.), dict(z, **{"Near-full": -.019}), "통과"),
         ([.1] * 3 + [-.001] * 6, u(.01), u(0.), z, "보류"), ([.06] * 6 + [-.01] * 3, u(.01), u(0.), z, "통과"), (u(.03), u(-.001), u(0.), z, "미달"), (u(-.001), u(.01), u(0.), z, "미달"), (u(.03), u(0.), u(0.), z, "미달"),
         (u(.03), u(.813 - .810), u(0.), z, "통과"), (u(.03), u(.01), u(0.), dict(z, Loc=.79 - .80), "통과"), (u(.62 - .60), u(.01), u(.74 - .76), z, "통과")]
    ok = True
    for a, b, c, d, e in T: g = verdict(a, b, c, d)[-1]; ok &= g == e; print("OK  " if g == e else "FAIL", e, g)
    print("selftest", ok); return ok


def cmx(y, p): return np.bincount(y * 9 + p, minlength=81).reshape(9, 9)
def f1(cm): return 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)


def load(a, L, s):
    r = f"runs/{'y22' if a == 'G' else 'y16' if L == 0 else 'y20'}"; t = f"G_lab{L}" if a == "G" else f"K4_wc_lab{L}"; d = json.load(open(f"{r}/{t}_s{s}_eval.json", encoding="utf8")); f = d["ft"]; h = f["history"]
    assert d["label_seed"] == L and d["seed"] == s and d["n_labeled"] == 6919 and d["schedule"] == "warmcos" and d["no_test"] and [e["epoch"] for e in h] == list(range(1, 91)) and (a == "K4" or d["coarsen"])
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[e["val_per_class_f1"][c] for c in C] for e in h]); assert np.isfinite(m).all() and abs(m.max() - f["val"]["all"]["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == f["best_epoch"]
    z = np.load(f"{r}/ver3ft_resnet18_{t}_s{s}_valprobs.npz"); return dict(best=m.max(), bep=f["best_epoch"], late=m[60:].mean(), sd=m[60:].std(), last=m[89], lpc=pc[60:].mean(0), cl=np.array(f["last_val"]["all"]["confusion"]), vi=z["val_idx"], p=z["last"].argmax(1), pb=z["best"].argmax(1), up=(f.get("coarsen") or {}).get("n_used", 0))


def main():
    W = {(a, L, s): load(a, L, s) for a in ARM for L, s in LS}; vi = W[("K4", 0, 0)]["vi"]; assert all(np.array_equal(r["vi"], vi) for r in W.values()); y = np.load("C:/Users/annan/wafer_cache/wm811k_labels.npy")[vi]; d = np.load("C:/Users/annan/wafer_cache/wm811k_shapes_dies.npy")[vi, 2]
    for r in W.values(): assert np.array_equal(cmx(y, r["p"]), r["cl"])
    S = {"500-1199": (d >= 500) & (d < 1200), "1200+": d >= 1200}; print("val_idx 18개 같음, 마지막 epoch 확률이 JSON 혼동 행렬과 일치. 칩 <500:", int((d < 500).sum()), "장\n\n[첫 표] 묶음 seed 팔 | best (ep) | 61-90 | SD | ep90")
    for L, s in LS:
        for a in ARM: r = W[(a, L, s)]; print(f"{L} {s} {a:2s} | {r['best']:.6f} ({r['bep']}) | {r['late']:.6f} | {r['sd']:.4f} | {r['last']:.6f}")
    for a in ARM:
        for (L, s) in LS:
            r = W[(a, L, s)]
            for k, m in S.items(): r[k] = cmx(y[m], r["p"][m]); r[k + "b"] = cmx(y[m], r["pb"][m])
    D = lambda g: np.array([g(W[("G", *q)]) - g(W[("K4", *q)]) for q in LS]); show = lambda n, v: print(f"  {n:28s} " + " ".join(f"{u:+.4f}" for u in v) + " | 묶음 " + " ".join(f"{u:+.4f}" for u in v.reshape(3, 3).mean(1)) + f" | 평균 {v.mean():+.6f} 양수 {(v > 0).sum()}/9")
    d1, d2, d3 = D(lambda r: f1(r["500-1199"])[SC]), D(lambda r: r["late"]), D(lambda r: f1(r["1200+"])[SC]); dl = D(lambda r: r["lpc"]); mn = {k: float(dl[:, I(k)].mean()) for k in MIN}
    print("\n[G - K4] 쌍 순서 = 묶음 0(s0,1,2), 1, 2"); show("1 Scratch 500-1199 (ep90)", d1); show("2 macro 61-90", d2); show("3 Scratch 1200+ (ep90)", d3); [show(f"4 {k} 61-90", dl[:, I(k)]) for k in MIN]
    c, v = verdict(d1, d2, d3, mn); print("  조건 1-4:", c, "=> 판정:", v); print("  참고"); show("best macro", D(lambda r: r["best"])); show("ep90 macro", D(lambda r: r["last"])); show("61-90 SD", D(lambda r: r["sd"])); show("Scratch 500-1199 (best ep)", D(lambda r: f1(r["500-1199b"])[SC])); show("Scratch 1200+ (best ep)", D(lambda r: f1(r["1200+b"])[SC])); show("macro 500-1199 (ep90)", D(lambda r: f1(r["500-1199"]).mean())); show("macro 1200+ (ep90)", D(lambda r: f1(r["1200+"]).mean()))
    print("  인코더 seed 하나 뺀 6쌍 평균: " + "; ".join(f"-s{o} Scratch작은칩 {np.mean([x for x, q in zip(d1, LS) if q[1] != o]):+.4f} macro {np.mean([x for x, q in zip(d2, LS) if q[1] != o]):+.4f}" for o in range(3)))
    print("\n[클래스 F1 61-90, 9회 평균±SD]"); [print(f"  {c_:9s} " + " ".join(f"{a} {np.mean([W[(a, *q)]['lpc'][j] for q in LS]):.4f}±{np.std([W[(a, *q)]['lpc'][j] for q in LS], ddof=1):.4f}" for a in ARM) + f" 차 {dl[:, j].mean():+.4f}") for j, c_ in enumerate(C)]
    av = lambda a, g: np.mean([g(W[(a, *q)]) for q in LS], 0)
    for k, m in S.items():
        print(f"\n[칩 {k}, 마지막 epoch 9회 평균] 클래스 (val 장수): F1 / P / R, K4 -> G")
        for j, c_ in enumerate(C):
            t = {a: (av(a, lambda r: f1(r[k])[j]), av(a, lambda r: r[k][j, j] / max(r[k][:, j].sum(), 1)), av(a, lambda r: r[k][j, j] / max(r[k][j].sum(), 1))) for a in ARM}; print(f"  {c_:9s} ({(y[m] == j).sum()}) " + " -> ".join("{:.3f}/{:.3f}/{:.3f}".format(*t[a]) for a in ARM) + f" | F1 차 {t['G'][0] - t['K4'][0]:+.3f}")
        for n, g in (("none->결함", lambda r: r[k][8, :8].sum()), ("결함->none", lambda r: r[k][:8, 8].sum()), ("none->Scratch", lambda r: r[k][8, SC]), ("Scratch->none", lambda r: r[k][SC, 8]), ("none->Edge-Loc", lambda r: r[k][8, 2]), ("none->Loc", lambda r: r[k][8, 4]), ("Loc->Scratch", lambda r: r[k][4, SC])): print(f"  {n:14s} K4 {av('K4', g):.1f} -> G {av('G', g):.1f} | 쌍별 차 " + " ".join(f"{u:+d}" for u in D(g).astype(int)))

    print("\n[02 C4 진단, 판정에 안 씀] 칩 500-1199 Scratch TP/FP/FN 쌍별 (K4 -> G)"); m = S["500-1199"]
    for q in LS: g = lambda a: (lambda x: f"{x[SC, SC]}/{x[:, SC].sum() - x[SC, SC]}/{x[SC].sum() - x[SC, SC]}")(W[(a, *q)]["500-1199"]); print(f"  L{q[0]} s{q[1]} {g('K4')} -> {g('G')}")
    hit = {a: np.stack([W[(a, *q)]["p"] == SC for q in LS]) for a in ARM}
    for n, u, sg in (("진짜 Scratch", m & (y == SC), 1), ("none", m & (y == 8), -1)):
        e = (hit["G"][:, u].astype(int) - hit["K4"][:, u].astype(int)) * sg; gain, loss = (e > 0).sum(0), (e < 0).sum(0); print(f"  {n}: 좋아진 고유 웨이퍼 {(gain > 0).sum()} (3쌍 이상 반복 {(gain >= 3).sum()}), 나빠진 고유 웨이퍼 {(loss > 0).sum()} (3쌍 이상 {(loss >= 3).sum()}), 순변화 합 {e.sum():+d} (9쌍)")
    for lo, hi in ((500, 800), (800, 1200)):
        u = (d >= lo) & (d < hi); x = {a: np.mean([cmx(y[u], W[(a, *q)]["p"][u]) for q in LS], 0) for a in ARM}; fd = np.mean([f1(cmx(y[u], W[("G", *q)]["p"][u])) - f1(cmx(y[u], W[("K4", *q)]["p"][u])) for q in LS], 0)
        print(f"  칩 {lo}-{hi - 1}: Scratch {(y[u] == SC).sum()}장 F1 차 {fd[SC]:+.4f}, TP {x['K4'][SC, SC]:.1f}->{x['G'][SC, SC]:.1f}, FP {x['K4'][:, SC].sum() - x['K4'][SC, SC]:.1f}->{x['G'][:, SC].sum() - x['G'][SC, SC]:.1f} | " + " ".join(f"{c_} {fd[j]:+.3f} ({(y[u] == j).sum()})" for j, c_ in enumerate(C) if j != SC))


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1) if "--selftest" in sys.argv else main()
