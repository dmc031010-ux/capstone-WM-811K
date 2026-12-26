"""y18 판정 (val 만). K4 = runs/y16/K4_wc_lab0_s*, A·B = runs/y18/{A,B}_wc_lab0_s*. ft.history·ft.val.all·ft.last_val 만 읽는다.
python -X utf8 debate/y18/y18_verdict.py            → 보고 + 판정 출력
python -X utf8 debate/y18/y18_verdict.py --gate     → A 판정 통과면 exit 0, 미달 exit 3, 입력 이상 exit 2 (큐의 B 실행 분기)
python -X utf8 debate/y18/y18_verdict.py --selftest → 경계값·누락 입력 시험 (02 C5)
판정 (01, 고정): 1 61-90 macro 차 세 seed 모두 > 0 이고 평균 ≥ +0.005  2 best macro 평균 차 ≥ 0
 3 Scratch·Edge-Loc 61-90 F1 (history 4자리) 평균 차 각각 ≥ 0  4 Near-full·Donut·Random·Loc 61-90 F1 평균 차 각각 ≥ −0.01"""
import json, os, sys
import numpy as np

C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
MIN4 = ["Near-full", "Donut", "Random", "Loc"]; MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]
I = C.index
pcg = lambda v, c: v[c] if isinstance(v, dict) else v[I(c)]
U = "C:/Users/annan/OneDrive/바탕 화면/umm"


def prf(cm, c):
    k = I(c); tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k, :].sum() - tp
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), p=tp / max(tp + fp, 1), r=tp / max(tp + fn, 1),
                f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)


def load(p, seed):
    d = json.load(open(p, encoding="utf8")); ft = d["ft"]; h = ft["history"]
    if d["seed"] != seed or d["label_seed"] != 0 or d["n_labeled"] != 6919 or d.get("schedule") != "warmcos" or not d.get("no_test"):
        raise ValueError(f"meta mismatch: {p}")
    if [e["epoch"] for e in h] != list(range(1, 91)) or any(k.startswith("test") for k in ft):
        raise ValueError(f"history/test field problem: {p}")
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[pcg(e["val_per_class_f1"], c) for c in C] for e in h])
    if not np.isfinite(m).all():
        raise ValueError(f"non-finite: {p}")
    va = ft["val"]["all"]
    if not (abs(m.max() - va["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == ft["best_epoch"]):
        raise ValueError(f"best mismatch: {p}")
    cm = np.array(va["confusion"]); cl = np.array(ft["last_val"]["all"]["confusion"]); late = m[60:90]
    return dict(best=va["macro_f1"], bep=ft["best_epoch"], late=late.mean(), sd=late.std(), last=m[89], low=float(late.min()),
                late_pc={c: pc[60:90, I(c)].mean() for c in C}, best_pc={c: prf(cm, c)["f1"] for c in C}, cm=cm, cl=cl,
                lr=[e.get("lr_end") for e in h], sig=d.get("sig"))


def verdict(D, arm="A"):
    dl = [D[(arm, s)]["late"] - D[("K4", s)]["late"] for s in range(3)]
    db = [D[(arm, s)]["best"] - D[("K4", s)]["best"] for s in range(3)]
    dc = {c: [D[(arm, s)]["late_pc"][c] - D[("K4", s)]["late_pc"][c] for s in range(3)] for c in C}
    c1 = all(x > 0 for x in dl) and np.mean(dl) >= 0.005
    c2 = np.mean(db) >= 0
    c3 = all(np.mean(dc[c]) >= 0 for c in ("Scratch", "Edge-Loc"))
    c4 = all(np.mean(dc[c]) >= -0.01 for c in MIN4)
    return dict(dl=dl, db=db, dc=dc, c1=bool(c1), c2=bool(c2), c3=bool(c3), c4=bool(c4), ok=bool(c1 and c2 and c3 and c4))


def load_all(arms):
    D = {}
    for s in range(3):
        D[("K4", s)] = load(f"{U}/runs/y16/K4_wc_lab0_s{s}_eval.json", s)
        for a in arms:
            D[(a, s)] = load(f"{U}/runs/y18/{a}_wc_lab0_s{s}_eval.json", s)
            if D[(a, s)]["lr"] != D[("K4", s)]["lr"]:
                raise ValueError(f"lr_end differs from K4: {a} s{s}")
    return D


def report(D, arms):
    print("arm seed | best (ep) | 61-90 mean | SD | min | ep90 | Scratch 61-90 | Edge-Loc 61-90")
    for s in range(3):
        for a in ["K4"] + arms:
            r = D[(a, s)]
            print(f"{a:3s} s{s} | {r['best']:.6f} ({r['bep']:2d}) | {r['late']:.6f} | {r['sd']:.4f} | {r['low']:.4f} | {r['last']:.4f} | "
                  f"{r['late_pc']['Scratch']:.6f} | {r['late_pc']['Edge-Loc']:.6f}")
    for a in arms:
        v = verdict(D, a); f = lambda xs: "[" + ", ".join(f"{x:+.6f}" for x in xs) + f"] mean {np.mean(xs):+.6f}"
        print(f"\n[판정 {a} vs K4]")
        print("1 61-90 macro diff", f(v["dl"]), v["c1"])
        print("2 best macro diff", f(v["db"]), v["c2"])
        for c in ("Scratch", "Edge-Loc"):
            print(f"3 {c} 61-90 diff (history 4dp)", f(v["dc"][c]), "| 반올림 때문에 방향 불확실" if abs(np.mean(v["dc"][c])) <= 1e-4 else "")
        print("  -> 3", v["c3"])
        for c in MIN4:
            print(f"4 {c} 61-90 diff", f(v["dc"][c]))
        print("  -> 4", v["c4"])
        print(f"{a} 결론:", "2단계 설계 가치 있음" if v["ok"] else "미달, K4 warmcos 유지")
        near = [f"seed {s} 61-90 diff {x:+.6f}" for s, x in enumerate(v["dl"]) if 0 <= x < 0.001] + \
               ([f"mean 61-90 {np.mean(v['dl']):+.6f}"] if abs(np.mean(v["dl"]) - 0.005) < 0.001 else [])
        if near:
            print("  경계 (판정 임계값 ±0.001 안, 02 C5 보고):", near)
        alarm = [f"{c} s{s} {D[(a, s)][key][c] - D[('K4', s)][key][c]:+.4f} ({key})" for c in MIN for s in range(3)
                 for key in ("late_pc", "best_pc") if D[(a, s)][key][c] - D[("K4", s)][key][c] <= -0.03]
        print("  소수 클래스 경보 (seed 하나라도 K4 대비 ≤ −0.03, val, 판정과 별개, 02 C4):", alarm if alarm else "없음")
    if "A" in arms and "B" in arms:
        g = [D[("A", s)]["late"] - D[("B", s)]["late"] for s in range(3)]
        print("\n[A - B 61-90 macro]", "[" + ", ".join(f"{x:+.6f}" for x in g) + f"] mean {np.mean(g):+.6f}", "세 seed 모두 A > B:", all(x > 0 for x in g))
    print("\n[report] class F1 diff vs K4 per seed s0/s1/s2 (worst): best (confusion) | 61-90 (history)")
    for a in arms:
        for c in C:
            b = [D[(a, s)]["best_pc"][c] - D[("K4", s)]["best_pc"][c] for s in range(3)]
            l = [D[(a, s)]["late_pc"][c] - D[("K4", s)]["late_pc"][c] for s in range(3)]
            print(f"  {a} {c:9s} best " + " ".join(f"{x:+.4f}" for x in b) + f" ({min(b):+.4f}) | 61-90 " + " ".join(f"{x:+.4f}" for x in l)
                  + f" ({min(l):+.4f}){'  *' if c in MIN else ''}")
    print("\n[report] Scratch / Edge-Loc P R (TP/FP/FN) best | last; confusion none->Scratch none->Edge-Loc Scratch->none Scratch->Loc (best | last)")
    for s in range(3):
        for a in ["K4"] + arms:
            r = D[(a, s)]; row = f"  {a:3s} s{s}"
            for c in ("Scratch", "Edge-Loc"):
                pb, pl = prf(r["cm"], c), prf(r["cl"], c)
                row += f" | {c} {pb['p']:.3f} {pb['r']:.3f} ({pb['tp']}/{pb['fp']}/{pb['fn']}) ; {pl['p']:.3f} {pl['r']:.3f} ({pl['tp']}/{pl['fp']}/{pl['fn']})"
            cx = lambda m: f"{m[I('none'), I('Scratch')]} {m[I('none'), I('Edge-Loc')]} {m[I('Scratch'), I('none')]} {m[I('Scratch'), I('Loc')]}"
            print(row + f" | conf {cx(r['cm'])} ; {cx(r['cl'])}")
    print("\n[report] Near-full val count:", int(D[("K4", 0)]["cm"][I("Near-full")].sum()))


def selftest():
    # K4 값을 0 으로 두어 차이가 입력값 그대로 (부동소수 뺄셈 오차 없이) 임계값에 놓이게 함
    def mk(dl, db=0.0, dpc=None):
        D = {}
        for s in range(3):
            D[("K4", s)] = dict(best=0.0, late=0.0, late_pc={c: 0.0 for c in C})
            pc = {c: (dpc.get(c, [0, 0, 0])[s] if dpc else 0.0) for c in C}
            D[("A", s)] = dict(best=db, late=dl[s], late_pc=pc)
        return D
    cases = [("all +0.005 exactly", mk([0.005, 0.005, 0.005]), True), ("one seed 0", mk([0.0, 0.01, 0.01]), False),
             ("mean 0.00499", mk([0.00499, 0.00499, 0.00499]), False), ("best -1e-6", mk([0.01] * 3, db=-1e-6), False),
             ("Scratch mean -1e-4", mk([0.01] * 3, dpc={"Scratch": [-1e-4] * 3}), False),
             ("Edge-Loc mean 0", mk([0.01] * 3, dpc={"Edge-Loc": [0.0] * 3}), True),
             ("Donut mean -0.01", mk([0.01] * 3, dpc={"Donut": [-0.01] * 3}), True),
             ("Donut mean -0.0101", mk([0.01] * 3, dpc={"Donut": [-0.0101] * 3}), False)]
    ok = True
    for nm, D, exp in cases:
        got = verdict(D)["ok"]; ok &= got == exp; print(("OK  " if got == exp else "FAIL"), nm, "expect", exp, "got", got)
    try:
        load(f"{U}/runs/y18/__missing__.json", 0); ok = False; print("FAIL missing file accepted")
    except FileNotFoundError:
        print("OK   missing file -> FileNotFoundError")
    try:
        load(f"{U}/runs/y16/K4_wc_lab0_s0_eval.json", 1); ok = False; print("FAIL seed mismatch accepted")
    except ValueError:
        print("OK   seed mismatch -> ValueError")
    print("selftest", ok); return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if "--gate" in sys.argv:
        try:
            D = load_all(["A"])
        except Exception as e:
            print("gate input error:", repr(e)); sys.exit(2)
        v = verdict(D, "A"); print("gate A ok =", v["ok"], {k: v[k] for k in ("c1", "c2", "c3", "c4")}); sys.exit(0 if v["ok"] else 3)
    arms = ["A"] + (["B"] if all(os.path.exists(f"{U}/runs/y18/B_wc_lab0_s{s}_eval.json") for s in range(3)) else [])
    D = load_all(arms); report(D, arms)
