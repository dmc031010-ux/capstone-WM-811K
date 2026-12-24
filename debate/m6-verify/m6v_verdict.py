"""m6-verify 집계: val 만 읽음 (history, ft['val']['all']). test 필드는 열지 않음."""
import json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "m6verify")
CL = ["Scratch", "Near-full", "Donut", "Random", "Loc"]
def load(arm, s):
    d = json.load(open(os.path.join(D, f"{arm}_lab0_s{s}_eval.json"), encoding="utf-8"))
    ft = d["ft"] if "ft" in d else d["ver3_ft"]
    h = ft["history"]; assert [x["epoch"] for x in h] == list(range(1, 91))
    b = max(h, key=lambda x: x["val_macro_f1"])
    va = ft["val"]["all"]
    assert abs(va["macro_f1"] - b["val_macro_f1"]) < 1e-6 and ft["best_epoch"] == b["epoch"], (arm, s)
    late = sum(x["val_macro_f1"] for x in h if x["epoch"] > 60) / 30
    return dict(best=b["val_macro_f1"], ep=b["epoch"], late=late, **{c: va["per_class_f1"][c] for c in CL})
arms = sys.argv[1:] or ["S_e", "K4_e", "m6"]
R = {a: [load(a, s) for s in range(3)] for a in arms}
mean = lambda a, k: sum(r[k] for r in R[a]) / 3
for a in arms:
    print(f"\n[{a}]")
    for s, r in enumerate(R[a]):
        print(f"  s{s} best={r['best']:.4f} ep{r['ep']:2d} late={r['late']:.4f} " + " ".join(f"{c}={r[c]:.3f}" for c in CL))
    print(f"  mean best={mean(a,'best'):.4f} late={mean(a,'late'):.4f} " + " ".join(f"{c}={mean(a,c):.3f}" for c in CL))
def diff(a, b, k): return [R[a][s][k] - R[b][s][k] for s in range(3)]
FLOOR = {"Near-full": 0.8589, "Donut": 0.7867, "Random": 0.7987, "Loc": 0.6319}
if {"m6", "S_e"} <= R.keys():
    db, dl, dsc = diff("m6", "S_e", "best"), diff("m6", "S_e", "late"), diff("m6", "S_e", "Scratch")
    c1 = sum(db)/3 >= 0.02; c2 = all(x > 0 for x in dl); c3 = sum(dsc)/3 >= 0.05
    c4 = {c: (sum(diff("m6", "S_e", c))/3 >= -0.03, all(R["m6"][s][c] >= FLOOR[c] for s in range(3))) for c in FLOOR}
    print("\nQ1 M6-S_e")
    print(f"  best mean diff {sum(db)/3:+.4f} (>= +0.02) {c1}  per-seed {[f'{x:+.4f}' for x in db]}")
    print(f"  late diffs {[f'{x:+.4f}' for x in dl]} all>0 {c2}  mean {sum(dl)/3:+.4f}")
    print(f"  Scratch mean diff {sum(dsc)/3:+.4f} (>= +0.05) {c3}  per-seed {[f'{x:+.3f}' for x in dsc]}")
    for c in FLOOR:
        print(f"  {c}: mean diff {sum(diff('m6','S_e',c))/3:+.4f} ok={c4[c][0]} | per-seed {[round(R['m6'][s][c],4) for s in range(3)]} >= {FLOOR[c]} ok={c4[c][1]}")
    q1 = c1 and c2 and c3 and all(a and b for a, b in c4.values())
    print(f"  Q1 PASS={q1}")
if {"m6", "K4_e"} <= R.keys():
    db, dl = diff("m6", "K4_e", "best"), diff("m6", "K4_e", "late")
    print("\nQ2 M6-K4_e")
    print(f"  late mean diff {sum(dl)/3:+.4f} (>= +0.005) {sum(dl)/3 >= 0.005}  per-seed {[f'{x:+.4f}' for x in dl]}")
    print(f"  best mean diff {sum(db)/3:+.4f} (>= 0) {sum(db)/3 >= 0}  per-seed {[f'{x:+.4f}' for x in db]}")
    for c in CL:
        dc = diff("m6", "K4_e", c); print(f"  {c}: mean diff {sum(dc)/3:+.4f} (>= -0.03) {sum(dc)/3 >= -0.03}  per-seed {[f'{x:+.3f}' for x in dc]}")
if {"m6", "m6_notwin"} <= R.keys():
    dsc = diff("m6", "m6_notwin", "Scratch")
    print("\nQ3 M6-noTwin")
    print(f"  Scratch diffs {[f'{x:+.3f}' for x in dsc]} all>0 {all(x > 0 for x in dsc)}  mean {sum(dsc)/3:+.4f} (>= +0.05) {sum(dsc)/3 >= 0.05}")
    for k in ["best", "late"] + CL[1:]:
        dk = diff("m6", "m6_notwin", k); print(f"  (ref) {k}: mean {sum(dk)/3:+.4f} per-seed {[f'{x:+.4f}' for x in dk]}")
