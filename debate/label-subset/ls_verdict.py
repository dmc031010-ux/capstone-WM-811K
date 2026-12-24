"""label-subset 집계: ft.history 와 ft.val.all 만 읽음 (test 키 접근 없음)."""
import json, os, numpy as np
U = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs")
CL = ["Scratch", "Near-full", "Donut", "Random", "Loc"]
def path(arm, L, s):
    return os.path.join(U, "m6verify" if L == 0 else "label_subset", f"{arm}_lab{L}_s{s}_eval.json")
def load(arm, L, s):
    d = json.load(open(path(arm, L, s), encoding="utf-8")); ft = d["ft"]
    assert d["label_seed"] == L and d["n_labeled"] == 6919
    h = ft["history"]; assert [x["epoch"] for x in h] == list(range(1, 91))
    vals = [x["val_macro_f1"] for x in h]; first = int(np.argmax(vals)) + 1
    va = ft["val"]["all"]
    assert ft["best_epoch"] == first and abs(va["macro_f1"] - vals[first - 1]) < 1e-9, (arm, L, s)
    late = [x for x in h if x["epoch"] > 60]
    names = list(va["per_class_f1"].keys()); cm = np.array(va["confusion"])
    r = dict(best=vals[first - 1], ep=first, late=float(np.mean([x["val_macro_f1"] for x in late])))
    for c in CL:
        r[c] = va["per_class_f1"][c]; r["late_" + c] = float(np.mean([x["val_per_class_f1"][c] for x in late]))
        i = names.index(c); r["tpfpfn_" + c] = (int(cm[i, i]), int(cm[:, i].sum() - cm[i, i]), int(cm[i, :].sum() - cm[i, i]))
    return r
R = {(a, L, s): load(a, L, s) for a in ("S_e", "K4_e") for L in (0, 1, 2) for s in range(3)}
D = {(L, s): {k: R[("K4_e", L, s)][k] - R[("S_e", L, s)][k] for k in ["best", "late"] + CL} for L in (0, 1, 2) for s in range(3)}
print("== seed 별 val ==")
for L in (0, 1, 2):
    for a in ("S_e", "K4_e"):
        for s in range(3):
            r = R[(a, L, s)]
            print(f"L{L} {a:4s} s{s} best={r['best']:.4f} ep{r['ep']:2d} late={r['late']:.4f} " + " ".join(f"{c}={r[c]:.3f}" for c in CL)
              + f" | NF {r['tpfpfn_Near-full']} S {r['tpfpfn_Scratch']} | lateNF={r['late_Near-full']:.3f} lateS={r['late_Scratch']:.3f}")
        m = lambda k: np.mean([R[(a, L, s)][k] for s in range(3)])
        print(f"L{L} {a:4s} mean best={m('best'):.4f} late={m('late'):.4f} " + " ".join(f"{c}={m(c):.3f}" for c in CL) + f" lateNF={m('late_Near-full'):.3f} lateS={m('late_Scratch'):.3f}")
print("\n== K4-S 차 (L x seed) ==")
for k in ["best", "late"] + CL:
    print(f"{k:9s} " + " | ".join(f"L{L}: " + " ".join(f"{D[(L,s)][k]:+.4f}" for s in range(3)) + f" (mean {np.mean([D[(L,s)][k] for s in range(3)]):+.4f})" for L in (0, 1, 2)))
print("\n== 판정 (L1, L2) ==")
ok = True
for L in (1, 2):
    for k in ("best", "late", "Scratch"):
        v = np.mean([D[(L, s)][k] for s in range(3)]); ok &= v > 0; print(f"1. L{L} {k} mean {v:+.4f} > 0 {v > 0}")
for k, th in (("best", 0.01), ("late", 0.015), ("Scratch", 0.05)):
    v = np.mean([D[(L, s)][k] for L in (1, 2) for s in range(3)]); ok &= v >= th; print(f"2. 6쌍 {k} mean {v:+.4f} >= {th} {v >= th}")
print("PASS (다른 라벨 묶음에서도 유지됨)" if ok else "사전 기준 미충족")
print("\n== seed 하나 뺀 6쌍→4쌍 평균 ==")
for k in ("best", "late", "Scratch"):
    print(k, " ".join(f"-s{x}: {np.mean([D[(L,s)][k] for L in (1,2) for s in range(3) if s != x]):+.4f}" for x in range(3)))
print("\n== 소수 클래스 경고 (평균 차 < -0.03) ==")
for c in CL[1:]:
    per = {L: np.mean([D[(L, s)][c] for s in range(3)]) for L in (0, 1, 2)}
    comb = np.mean([D[(L, s)][c] for L in (1, 2) for s in range(3)])
    flag = [f"L{L}" for L in (1, 2) if per[L] < -0.03] + (["합산"] if comb < -0.03 else [])
    print(f"{c:9s} L0 {per[0]:+.4f} L1 {per[1]:+.4f} L2 {per[2]:+.4f} 합산(L1,2) {comb:+.4f}  경고: {flag or '-'}")
print("\n== 변동 분해 (9쌍, 서술용) ==")
for k in ("best", "late", "Scratch"):
    M = np.array([[D[(L, s)][k] for s in range(3)] for L in (0, 1, 2)])
    print(f"K4-S {k}: 라벨 묶음 평균 {np.round(M.mean(1),4)} sd {M.mean(1).std(ddof=1):.4f} | seed 평균 {np.round(M.mean(0),4)} sd {M.mean(0).std(ddof=1):.4f} | 전체 sd {M.std(ddof=1):.4f}")
    for a in ("S_e", "K4_e"):
        A_ = np.array([[R[(a, L, s)][k] for s in range(3)] for L in (0, 1, 2)])
        print(f"   {a} {k}: 라벨 평균 sd {A_.mean(1).std(ddof=1):.4f} | seed 평균 sd {A_.mean(0).std(ddof=1):.4f}")
