"""y16 판정 (val 만). const = 기존 JSON (runs/m6verify, runs/y14), warmcos = runs/y16. ft.history·ft.val.all 만 읽음.
best Scratch F1 은 ft.val.all.confusion 의 TP·FP·FN 으로 다시 계산 (02 C4)."""
import json, numpy as np
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]
I = C.index
pcg = lambda v, c: v[c] if isinstance(v, dict) else v[I(c)]


def f1_cm(cm, c):
    k = I(c); tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k, :].sum() - tp
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def load(p):
    ft = json.load(open(p, encoding="utf8"))["ft"]; h = ft["history"]; assert [e["epoch"] for e in h] == list(range(1, 91))
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[pcg(e["val_per_class_f1"], c) for c in C] for e in h])
    va = ft["val"]["all"]; assert abs(m.max() - va["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == ft["best_epoch"]
    cm = np.array(va["confusion"])
    late = m[60:90]
    return dict(best=va["macro_f1"], bep=ft["best_epoch"], late=late.mean(), sd=late.std(), med=float(np.median(late)), last=m[89],
                blocks=[m[60:70].mean(), m[70:80].mean(), m[80:90].mean()], low=float(late.min()),
                late_pc={c: pc[60:90, I(c)].mean() for c in C}, best_pc={c: f1_cm(cm, c) for c in C}, cm=cm,
                last_scr=pc[89, I("Scratch")])


R = "runs"
P = {("K4", "const", s): f"{R}/m6verify/K4_e_lab0_s{s}_eval.json" for s in range(3)}
P.update({("S", "const", s): f"{R}/m6verify/S_e_lab0_s{s}_eval.json" for s in range(3)})
P[("y14", "const", 0)] = f"{R}/y14/y14_e_lab0_s0_eval.json"
for a, ss in (("K4", range(3)), ("S", range(3)), ("y14", [0])):
    for s in ss:
        P[(a, "wc", s)] = f"{R}/y16/{a}_wc_lab0_s{s}_eval.json"
D = {k: load(v) for k, v in P.items()}

print("arm  sched  seed | best (ep) | 61-90 mean | SD | median | min | ep90 | blocks 61-70/71-80/81-90 | Scratch best(cm) / 61-90")
for k in sorted(D, key=lambda k: (["K4", "S", "y14"].index(k[0]), k[2], k[1])):
    r = D[k]
    print(f"{k[0]:3s} {k[1]:5s} s{k[2]} | {r['best']:.6f} ({r['bep']:2d}) | {r['late']:.6f} | {r['sd']:.4f} | {r['med']:.4f} | {r['low']:.4f} | {r['last']:.4f} | "
          + "/".join(f"{b:.4f}" for b in r["blocks"]) + f" | {r['best_pc']['Scratch']:.6f} / {r['late_pc']['Scratch']:.4f}")

d = lambda a, s, key: D[(a, "wc", s)][key] - D[(a, "const", s)][key]
dl = [d("K4", s, "late") for s in range(3)]; db = [d("K4", s, "best") for s in range(3)]
ds = [D[("K4", "wc", s)]["best_pc"]["Scratch"] - D[("K4", "const", s)]["best_pc"]["Scratch"] for s in range(3)]
A1 = all(x > 0 for x in dl) and np.mean(dl) >= 0.015; A2 = np.mean(db) >= 0; A3 = np.mean(ds) >= -0.01
print("\nA1 K4 61-90 diff", [f"{x:+.6f}" for x in dl], f"mean {np.mean(dl):+.6f}", A1)
print("A2 K4 best diff", [f"{x:+.6f}" for x in db], f"mean {np.mean(db):+.6f}", A2)
print("A3 K4 best Scratch diff", [f"{x:+.6f}" for x in ds], f"mean {np.mean(ds):+.6f}", A3)
print("A:", "채택" if (A1 and A2 and A3) else "미채택")
gB = [D[("K4", "wc", s)]["late"] - D[("S", "wc", s)]["late"] for s in range(3)]
gC = [D[("K4", "const", s)]["late"] - D[("S", "const", s)]["late"] for s in range(3)]
print("B K4-S 61-90 (warmcos)", [f"{x:+.6f}" for x in gB], all(x > 0 for x in gB), "| const", [f"{x:+.6f}" for x in gC])

print("\n[report] per-seed effects (warmcos - const)")
for a in ("K4", "S"):
    for key in ("late", "best", "sd", "med", "last"):
        v = [d(a, s, key) for s in range(3)]
        print(f"  {a:3s} {key:4s}", [f"{x:+.5f}" for x in v], f"mean {np.mean(v):+.5f}")
print("  K4 effect - S effect (61-90)", [f"{d('K4', s, 'late') - d('S', s, 'late'):+.5f}" for s in range(3)])
print("  y14 s0 wc - K4 s0 wc: best %+.5f 61-90 %+.5f Scratch(best) %+.5f" % (
    D[("y14", "wc", 0)]["best"] - D[("K4", "wc", 0)]["best"], D[("y14", "wc", 0)]["late"] - D[("K4", "wc", 0)]["late"],
    D[("y14", "wc", 0)]["best_pc"]["Scratch"] - D[("K4", "wc", 0)]["best_pc"]["Scratch"]))
print("  y14 s0 wc - const: best %+.5f 61-90 %+.5f" % (d("y14", 0, "best"), d("y14", 0, "late")))

print("\n[report] class F1, 3-seed mean (best via confusion | 61-90 history)")
for a in ("K4", "S"):
    for c in C:
        bc = np.mean([D[(a, "const", s)]["best_pc"][c] for s in range(3)]); bw = np.mean([D[(a, "wc", s)]["best_pc"][c] for s in range(3)])
        lc = np.mean([D[(a, "const", s)]["late_pc"][c] for s in range(3)]); lw = np.mean([D[(a, "wc", s)]["late_pc"][c] for s in range(3)])
        worst = min(D[(a, "wc", s)]["best_pc"][c] - D[(a, "const", s)]["best_pc"][c] for s in range(3))
        print(f"  {a:3s} {c:9s} best {bc:.4f} -> {bw:.4f} ({bw-bc:+.4f}, worst seed {worst:+.4f}) | 61-90 {lc:.4f} -> {lw:.4f} ({lw-lc:+.4f}){'  *' if c in MIN else ''}")
    m5 = lambda sc, s, key: np.mean([D[(a, sc, s)][key][c] for c in MIN])
    print(f"  {a:3s} minority5 best", [f"{m5('const', s, 'best_pc'):.4f}->{m5('wc', s, 'best_pc'):.4f}" for s in range(3)],
          "61-90", [f"{m5('const', s, 'late_pc'):.4f}->{m5('wc', s, 'late_pc'):.4f}" for s in range(3)])

print("\n[report] best-checkpoint confusion: none->Scratch, none->Edge-Loc, Scratch->none, Scratch->Loc")
for k in sorted(D, key=lambda k: (["K4", "S", "y14"].index(k[0]), k[2], k[1])):
    cm = D[k]["cm"]
    print(f"  {k[0]:3s} {k[1]:5s} s{k[2]}", cm[I("none"), I("Scratch")], cm[I("none"), I("Edge-Loc")], cm[I("Scratch"), I("none")], cm[I("Scratch"), I("Loc")])
