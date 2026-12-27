"""y20 집계·판정 (val 만). 묶음 0 = runs/y16, 1·2 = runs/y20, 고정 lr = runs/m6verify (묶음 0) · runs/label_subset (1·2).
ft.history·ft.val.all·ft.last_val.all 만 읽는다. --selftest: 판정 함수 경계값 시험.
판정 (01): K4-S, 묶음 1·2. 1 묶음별 61-90 macro 3 seed 평균 > 0  2 6쌍 평균 >= +0.008  3 묶음별 61-90 Scratch 3 seed 평균 > 0"""
import json, sys
import numpy as np
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]; I = C.index


def verdict(dm, ds):
    """dm, ds: {L: [3 seed 차이]} (macro, Scratch)"""
    c1 = {L: float(np.mean(dm[L])) > 0 for L in (1, 2)}; m6 = float(np.mean(dm[1] + dm[2])); c2 = m6 >= 0.008
    c3 = {L: float(np.mean(ds[L])) > 0 for L in (1, 2)}; a1, a3 = all(c1.values()), all(c3.values())
    return c1, m6, c2, c3, "유지됨" if a1 and c2 and a3 else "부분 유지" if a1 else "유지 안 됨"


def selftest():
    T = [([.008] * 3, [.008] * 3, [.1] * 3, [.1] * 3, "유지됨"), ([.0079] * 3, [.0079] * 3, [.1] * 3, [.1] * 3, "부분 유지"),
         ([.05] * 3, [0.] * 3, [.1] * 3, [.1] * 3, "유지 안 됨"), ([.05] * 3, [.05] * 3, [.1] * 3, [0.] * 3, "부분 유지"),
         ([.05] * 3, [-.001] * 3, [.1] * 3, [.1] * 3, "유지 안 됨"), ([.05, -.01, .01], [.01] * 3, [.1] * 3, [.1] * 3, "유지됨")]
    ok = True
    for a, b, c, d, e in T:
        g = verdict({1: a, 2: b}, {1: c, 2: d})[-1]; ok &= g == e; print("OK  " if g == e else "FAIL", e, g)
    print("selftest", ok); return ok


def f1(cm, c):
    k = I(c); tp = cm[k, k]; return 2 * tp / max(cm[k].sum() + cm[:, k].sum(), 1)


def prf(cm, c):
    k = I(c); tp = int(cm[k, k]); fp = int(cm[:, k].sum() - tp); fn = int(cm[k].sum() - tp); return f"{tp / max(tp + fp, 1):.3f}/{tp / max(tp + fn, 1):.3f} ({tp}/{fp}/{fn})"


def load(p, L, s, wc):
    d = json.load(open(p, encoding="utf8")); ft = d["ft"]; h = ft["history"]
    assert d["label_seed"] == L and d["seed"] == s and d["n_labeled"] == 6919 and [e["epoch"] for e in h] == list(range(1, 91)), p
    assert (d.get("schedule", "const") == "warmcos") == wc, p
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[e["val_per_class_f1"][c] for c in C] for e in h]); va = ft["val"]["all"]
    assert np.isfinite(m).all() and abs(m.max() - va["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == ft["best_epoch"], p
    cm = np.array(va["confusion"]); r = dict(best=va["macro_f1"], bep=ft["best_epoch"], late=m[60:].mean(), sd=m[60:].std(), last=m[89], cm=cm,
                                           lpc=dict(zip(C, pc[60:].mean(0))), bpc={c: f1(cm, c) for c in C})
    if wc:
        assert d["no_test"] and not any(k.startswith("test") for k in ft), p
        r["cl"] = np.array(ft["last_val"]["all"]["confusion"]); r["vi"] = np.load(p.replace(p.split("/")[-1], f"ver3ft_resnet18_{d['tag']}_s{s}_valprobs.npz"))["val_idx"]
    return r


def main():
    arms = ("S", "K4"); LS = [(L, s) for L in range(3) for s in range(3)]; NEW = LS[3:]
    W = {(a, L, s): load(f"runs/{'y16' if L == 0 else 'y20'}/{a}_wc_lab{L}_s{s}_eval.json", L, s, True) for a in arms for L, s in LS}
    K = {(a, L, s): load(f"runs/m6verify/{a}_e_lab0_s{s}_eval.json" if L == 0 else f"runs/label_subset/{a}_e_lab{L}_s{s}_eval.json", L, s, False) for a in arms for L, s in LS}
    vi = W[("S", 0, 0)]["vi"]; assert all(np.array_equal(r["vi"], vi) for r in W.values()); print("val_idx 18개 모두 같음")
    D = lambda T, L, s, g: float(g(T[("K4", L, s)]) - g(T[("S", L, s)])); late = lambda r: r["late"]; f = lambda v: " ".join(f"{x:+.6f}" for x in v)
    print("\nL s arm | best (ep) | 61-90 | SD | ep90 | Scratch 61-90 / best")
    for L, s in LS:
        for a in arms:
            r = W[(a, L, s)]; print(f"{L} {s} {a:2s} | {r['best']:.6f} ({r['bep']}) | {r['late']:.6f} | {r['sd']:.4f} | {r['last']:.6f} | {r['lpc']['Scratch']:.4f} / {r['bpc']['Scratch']:.4f}")
        print("     diff | " + " | ".join(f"{D(W, L, s, lambda r, k=k: r[k]):+.6f}" for k in ("best", "late", "sd", "last")) + f" | {D(W, L, s, lambda r: r['lpc']['Scratch']):+.4f} / {D(W, L, s, lambda r: r['bpc']['Scratch']):+.4f}")
    dm = {L: [D(W, L, s, late) for s in range(3)] for L in range(3)}; dsc = {L: [D(W, L, s, lambda r: r["lpc"]["Scratch"]) for s in range(3)] for L in range(3)}
    c1, m6, c2, c3, v = verdict(dm, dsc)
    print("\n[판정 묶음 1·2]"); [print(f"1 L{L} macro {f(dm[L])} mean {np.mean(dm[L]):+.6f} {c1[L]}") for L in (1, 2)]
    print(f"2 6쌍 mean {m6:+.6f} >= +0.008 {c2}"); [print(f"3 L{L} Scratch {f(dsc[L])} mean {np.mean(dsc[L]):+.6f} {c3[L]}") for L in (1, 2)]; print("결론:", v)
    print("L0 참고 macro", f(dm[0]), f"mean {np.mean(dm[0]):+.6f}")
    print("\n[양수 쌍 수] 9쌍 / 6쌍(L1·2)")
    for n, g in (("late", late), ("best", lambda r: r["best"]), ("ep90", lambda r: r["last"]), ("Scratch late", lambda r: r["lpc"]["Scratch"]), ("Scratch best", lambda r: r["bpc"]["Scratch"])):
        print(f"  {n}: {sum(D(W, L, s, g) > 0 for L, s in LS)}/9 {sum(D(W, L, s, g) > 0 for L, s in NEW)}/6 | mean6 {np.mean([D(W, L, s, g) for L, s in NEW]):+.6f} mean9 {np.mean([D(W, L, s, g) for L, s in LS]):+.6f}")
    print("[인코더 seed 하나 빼기, L1·2 4쌍] " + " ".join(f"-s{o}: macro {np.mean([D(W, L, s, late) for L, s in NEW if s != o]):+.6f} Scratch {np.mean([D(W, L, s, lambda r: r['lpc']['Scratch']) for L, s in NEW if s != o]):+.4f};" for o in range(3)))
    print("\n[고정 lr vs warmcos, 61-90 macro 차 / best 차]")
    for L, s in LS:
        print(f"  L{L} s{s} const {D(K, L, s, late):+.4f} / {D(K, L, s, lambda r: r['best']):+.4f} | warmcos {D(W, L, s, late):+.4f} / {D(W, L, s, lambda r: r['best']):+.4f}")
    for L in range(3): print(f"  L{L} mean const {np.mean([D(K, L, s, late) for s in range(3)]):+.4f} warmcos {np.mean(dm[L]):+.4f}")
    G = {"L0": LS[:3], "L1": LS[3:6], "L2": LS[6:], "L1+2": NEW, "9": LS}
    print("\n[논문용] mean ± SD (ddof=1)")
    for n, g in [("best macro", lambda r: r["best"]), ("61-90 macro", late), ("ep90 macro", lambda r: r["last"])] + [(f"61-90 {c}", lambda r, c=c: r["lpc"][c]) for c in C] + [(f"best {c}", lambda r, c=c: r["bpc"][c]) for c in C]:
        for a in arms:
            print(f"  {n:16s} {a:2s} " + " | ".join(f"{t} {np.mean([g(W[(a, *q)]) for q in Q]):.4f}±{np.std([g(W[(a, *q)]) for q in Q], ddof=1):.4f}" for t, Q in G.items()))
        print(f"  {n:16s} diff " + " | ".join(f"{t} {np.mean([D(W, *q, g) for q in Q]):+.4f}" for t, Q in G.items()))
    print("\n[소수 클래스] 경보 = 6쌍 평균 < -0.03; 개별 = 쌍 차 < -0.03")
    for key in ("lpc", "bpc"):
        for c in MIN:
            x = [(L, s, D(W, L, s, lambda r: r[key][c])) for L, s in LS]; m = np.mean([q[2] for q in x[3:]])
            print(f"  {key} {c:9s} " + " ".join(f"{q[2]:+.4f}" for q in x) + f" | mean6 {m:+.4f} {'경보' if m < -0.03 else ''} | 개별 {[(f'L{q[0]}s{q[1]}', round(q[2], 4)) for q in x if q[2] < -0.03]}")
    print("\n[Scratch P/R (TP/FP/FN) best ; ep90 | none->Scratch, none->Edge-Loc ep90 | Near-full best]")
    for L, s in LS:
        for a in arms:
            r = W[(a, L, s)]; print(f"  L{L} s{s} {a:2s} {prf(r['cm'], 'Scratch')} ; {prf(r['cl'], 'Scratch')} | {r['cl'][I('none'), I('Scratch')]} {r['cl'][I('none'), I('Edge-Loc')]} | {prf(r['cm'], 'Near-full')}")


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1) if "--selftest" in sys.argv else main()
