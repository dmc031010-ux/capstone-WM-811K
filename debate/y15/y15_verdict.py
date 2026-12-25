"""y15 (hide_fail) seed 0 val 판정 (y14_verdict.py 바탕). ft.history·ft.val.all 만 읽음."""
import json, numpy as np
C = ["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
MIN = ["Near-full","Donut","Random","Scratch","Loc"]
pcg = lambda v, c: v[c] if isinstance(v, dict) else v[C.index(c)]
def load(p):
    ft = json.load(open(p, encoding="utf8"))["ft"]; h = ft["history"]; assert [e["epoch"] for e in h] == list(range(1, 91))
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[pcg(e["val_per_class_f1"], c) for c in C] for e in h])
    va = ft["val"]["all"]; assert abs(m.max() - va["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == ft["best_epoch"]
    return dict(best=va["macro_f1"], bep=ft["best_epoch"], late=m[60:90].mean(), late_pc={c: pc[60:90, C.index(c)].mean() for c in C},
                best_pc={c: pcg(va["per_class_f1"], c) for c in C}, cm=np.array(va["confusion"]))
S = load("runs/m6verify/S_e_lab0_s0_eval.json"); K = load("runs/m6verify/K4_e_lab0_s0_eval.json")
Y13 = load("runs/y13/y13_HF_e_lab0_s0_eval.json"); Y14 = load("runs/y14/y14_e_lab0_s0_eval.json"); Y = load("runs/y15/y15_e_lab0_s0_eval.json")
for n, r in (("S", S), ("K4", K), ("y13", Y13), ("y14", Y14), ("y15", Y)):
    print(f"{n:4s} best {r['best']:.6f} ep{r['bep']} 61-90 {r['late']:.6f} Scratch(best) {r['best_pc']['Scratch']:.4f} Scratch(61-90) {r['late_pc']['Scratch']:.6f}")
d1 = Y["late"] - K["late"]; d2 = Y["best"] - K["best"]; d3 = Y["late_pc"]["Scratch"] - K["late_pc"]["Scratch"]
print(f"crit1 61-90 diff {d1:+.6f} (>=+0.005) {d1>=0.005} | crit2 best diff {d2:+.6f} (>=-0.005) {d2>=-0.005} | crit3 61-90 Scratch diff {d3:+.6f} (>=0) {d3>=0}")
print("ALL PASS:", d1>=0.005 and d2>=-0.005 and d3>=0)
m5 = lambda r, k: np.mean([r[k][c] for c in MIN])
for n, r in (("K4", K), ("y13", Y13), ("y14", Y14), ("y15", Y)): print(n, f"minority5 F1 best {m5(r,'best_pc'):.4f} 61-90 {m5(r,'late_pc'):.4f}")
for n, p in (("K4", "runs/m6verify/K4_e_lab0_s0_eval.json"), ("y15", "runs/y15/y15_e_lab0_s0_eval.json")):
    h = json.load(open(p, encoding="utf8"))["ft"]["history"]; m = np.array([e["val_macro_f1"] for e in h])[60:90]
    print(n, "61-90 std %.4f min %.4f (ep %d) median %.4f" % (m.std(), m.min(), m.argmin() + 61, np.median(m)))
i = C.index
for n, r in (("K4", K), ("y13", Y13), ("y14", Y14), ("y15", Y)):
    cm = r["cm"]; k = i("Scratch")
    print(n, "none->EL", cm[i("none"), i("Edge-Loc")], "none->Scr", cm[i("none"), k], "Scr->none", cm[k, i("none")], "Scr TP/FP/FN", cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k])
for c in C:
    a, b, x, y = K["best_pc"][c], Y["best_pc"][c], K["late_pc"][c], Y["late_pc"][c]
    print(f"{c:9s} best K4 {a:.4f} y15 {b:.4f} ({b-a:+.4f}) | 61-90 K4 {x:.4f} y15 {y:.4f} ({y-x:+.4f}){'  (minority)' if c in MIN else ''}")
