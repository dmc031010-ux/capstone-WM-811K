"""y12 (KB) seed 0 val-only verdict vs K4_e s0. Reads only ft.history and ft.val.all."""
import json, numpy as np
C = ["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
MIN = ["Near-full","Donut","Random","Scratch","Loc"]
def pc_get(v, c): return v[c] if isinstance(v, dict) else v[C.index(c)]
def load(p):
    ft = json.load(open(p, encoding="utf8"))["ft"]
    h = ft["history"]; ep = [e["epoch"] for e in h]
    assert ep == list(range(1, 91)), p
    m = np.array([e["val_macro_f1"] for e in h])
    pc = np.array([[pc_get(e["val_per_class_f1"], c) for c in C] for e in h])
    va = ft["val"]["all"]; assert abs(m.max() - va["macro_f1"]) < 1e-9 and ep[int(m.argmax())] == ft["best_epoch"], p
    late = slice(60, 90)
    return dict(best=va["macro_f1"], bep=ft["best_epoch"], late=m[late].mean(),
                late_pc={c: pc[late, C.index(c)].mean() for c in C},
                best_pc={c: pc_get(va["per_class_f1"], c) for c in C}, cm=np.array(va["confusion"]))
K = load("runs/m6verify/K4_e_lab0_s0_eval.json"); B = load("runs/clean_bg/KB_e_lab0_s0_eval.json")
d1 = B["late"] - K["late"]; d2 = B["best"] - K["best"]; d3 = B["late_pc"]["Scratch"] - K["late_pc"]["Scratch"]
for n, r in (("K4", K), ("KB", B)):
    print(f"{n} best {r['best']:.4f} ep{r['bep']} 61-90 {r['late']:.4f} 61-90 Scratch {r['late_pc']['Scratch']:.3f}")
print(f"C1 61-90 diff {d1:+.4f} (>= +0.005) {'PASS' if d1 >= 0.005 else 'FAIL'}")
print(f"C2 best diff  {d2:+.4f} (>= -0.005) {'PASS' if d2 >= -0.005 else 'FAIL'}")
print(f"C3 Scratch    {d3:+.3f} (>= -0.02) {'PASS' if d3 >= -0.02 else 'FAIL'}")
if all([d1 >= 0.005, d2 >= -0.005, d3 >= -0.02]): print("verdict: 3 seed 로 확인할 가치 있음 (seed 0 탐색값)")
elif 0 <= d1 < 0.005 and d2 >= -0.005 and d3 >= -0.02: print("verdict: 61-90 차 [0, +0.005) -> 멈추고 KB OFF 실행 여부 질문")
else: print("verdict: 기준 미달 -> 멈추고 보고")
i = C.index
for n, r in (("K4", K), ("KB", B)):
    cm = r["cm"]
    print(n, "none->EL", cm[i("none"), i("Edge-Loc")], "EL->none", cm[i("Edge-Loc"), i("none")],
          "Scr->none", cm[i("Scratch"), i("none")], "none->Scr", cm[i("none"), i("Scratch")])
    for c in ("Scratch", "Near-full", "Edge-Loc"):
        k = i(c); print(f"   {c} TP/FP/FN {cm[k,k]}/{cm[:,k].sum()-cm[k,k]}/{cm[k,:].sum()-cm[k,k]}")
for c in C:
    a, b, x, y = K["best_pc"][c], B["best_pc"][c], K["late_pc"][c], B["late_pc"][c]
    fl = "  FLAG >0.05 drop" if c in MIN and (b - a < -0.05 or y - x < -0.05) else ""
    print(f"{c:9s} best {a:.3f}->{b:.3f} ({b-a:+.3f}) | 61-90 {x:.3f}->{y:.3f} ({y-x:+.3f}){fl}")
