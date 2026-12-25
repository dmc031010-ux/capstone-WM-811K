"""y13 (HF) seed 0 val 판정. ft.history·ft.val.all 만 읽음."""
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
S = load("runs/m6verify/S_e_lab0_s0_eval.json"); K = load("runs/m6verify/K4_e_lab0_s0_eval.json"); Y = load("runs/y13/y13_HF_e_lab0_s0_eval.json")
for n, r in (("S", S), ("K4", K), ("y13", Y)):
    print(f"{n:4s} best {r['best']:.4f} ep{r['bep']} 61-90 {r['late']:.4f} Scratch(best) {r['best_pc']['Scratch']:.4f} Scratch(61-90) {r['late_pc']['Scratch']:.4f}")
A = Y["best"] >= 0.8400 and Y["late"] >= 0.8094
B = (not A) and Y["late"] > 0.7889 and Y["best_pc"]["Scratch"] > 0.547
print("A (best>=0.8400 & 61-90>=0.8094):", A, "| B (61-90>0.7889 & Scratch>0.547):", B, "| verdict:", "A" if A else "B" if B else "C")
i = C.index
for n, r in (("K4", K), ("y13", Y)):
    cm = r["cm"]; k = i("Scratch")
    print(n, "none->EL", cm[i("none"), i("Edge-Loc")], "none->Scr", cm[i("none"), k], "Scr->none", cm[k, i("none")], "Scr TP/FP/FN", cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k])
for c in C:
    a, b, x, y = K["best_pc"][c], Y["best_pc"][c], K["late_pc"][c], Y["late_pc"][c]
    fl = "  FLAG >0.05 drop vs K4" if c in MIN and (b - a < -0.05 or y - x < -0.05) else ""
    print(f"{c:9s} best K4 {a:.3f} y13 {b:.3f} ({b-a:+.3f}) | 61-90 K4 {x:.3f} y13 {y:.3f} ({y-x:+.3f}){fl}")
