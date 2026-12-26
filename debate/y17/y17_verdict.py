"""y17 판정 (val 만). y14 warmcos (seed 1·2: runs/y17, seed 0 참고: runs/y16) vs 같은 seed K4 warmcos (runs/y16).
ft.history·ft.val.all 만 읽음. best 클래스 F1·Scratch P/R 은 ft.val.all.confusion 에서 재계산. 판정은 seed 1·2 만 (01, 03 C2)."""
import json, numpy as np
C = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
MIN = ["Near-full", "Donut", "Random", "Scratch", "Loc"]
I = C.index
pcg = lambda v, c: v[c] if isinstance(v, dict) else v[I(c)]


def load(p):
    ft = json.load(open(p, encoding="utf8"))["ft"]; h = ft["history"]; assert [e["epoch"] for e in h] == list(range(1, 91))
    m = np.array([e["val_macro_f1"] for e in h]); pc = np.array([[pcg(e["val_per_class_f1"], c) for c in C] for e in h])
    va = ft["val"]["all"]; assert abs(m.max() - va["macro_f1"]) < 1e-9 and int(m.argmax()) + 1 == ft["best_epoch"]
    cm = np.array(va["confusion"]); late = m[60:90]
    def prf(c):
        k = I(c); tp = cm[k, k]; fp = cm[:, k].sum() - tp; fn = cm[k, :].sum() - tp
        return dict(tp=int(tp), fp=int(fp), fn=int(fn), p=tp / max(tp + fp, 1), r=tp / max(tp + fn, 1),
                    f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return dict(best=va["macro_f1"], bep=ft["best_epoch"], late=late.mean(), sd=late.std(), last=m[89],
                blocks=[m[60:70].mean(), m[70:80].mean(), m[80:90].mean()], low=float(late.min()),
                late_pc={c: pc[60:90, I(c)].mean() for c in C}, best_pc={c: prf(c)["f1"] for c in C}, scr=prf("Scratch"), cm=cm)


P = {("K4", s): f"runs/y16/K4_wc_lab0_s{s}_eval.json" for s in range(3)}
P[("y14", 0)] = "runs/y16/y14_wc_lab0_s0_eval.json"
P.update({("y14", s): f"runs/y17/y14_wc_lab0_s{s}_eval.json" for s in (1, 2)})
D = {k: load(v) for k, v in P.items()}
tag = lambda s: " (seed 0 참고)" if s == 0 else ""

print("arm seed | best (ep) | 61-90 mean | SD | min | ep90 | blocks 61-70/71-80/81-90 | Scratch 61-90 | Scratch best F1 P R (TP/FP/FN)")
for s in range(3):
    for a in ("K4", "y14"):
        r = D[(a, s)]; q = r["scr"]
        print(f"{a:3s} s{s} | {r['best']:.6f} ({r['bep']:2d}) | {r['late']:.6f} | {r['sd']:.4f} | {r['low']:.4f} | {r['last']:.4f} | "
              + "/".join(f"{b:.4f}" for b in r["blocks"]) + f" | {r['late_pc']['Scratch']:.6f} | {q['f1']:.4f} {q['p']:.4f} {q['r']:.4f} ({q['tp']}/{q['fp']}/{q['fn']}){tag(s)}")

d = lambda s, f: f(D[("y14", s)]) - f(D[("K4", s)])
LATE = lambda r: r["late"]; BEST = lambda r: r["best"]; SCRL = lambda r: r["late_pc"]["Scratch"]
print("\n[per-seed diff y14 - K4]")
for s in range(3):
    print(f"  s{s}: 61-90 {d(s, LATE):+.6f}  best {d(s, BEST):+.6f}  Scratch 61-90 {d(s, SCRL):+.6f}  ep90 {d(s, lambda r: r['last']):+.6f}  SD {d(s, lambda r: r['sd']):+.5f}{tag(s)}")

dl = [d(s, LATE) for s in (1, 2)]; db = [d(s, BEST) for s in (1, 2)]; dsc = [d(s, SCRL) for s in (1, 2)]
c1 = all(x > 0 for x in dl) and np.mean(dl) >= 0.005; c2 = np.mean(db) >= 0; c3 = np.mean(dsc) >= 0
print("\n[판정, seed 1·2 만]")
print("1 61-90 diff", [f"{x:+.6f}" for x in dl], f"mean {np.mean(dl):+.6f}", c1)
print("2 best diff", [f"{x:+.6f}" for x in db], f"mean {np.mean(db):+.6f}", c2)
print("3 Scratch 61-90 diff (history 4dp)", [f"{x:+.6f}" for x in dsc], f"mean {np.mean(dsc):+.6f}", c3,
      "| 반올림 때문에 방향 불확실" if abs(np.mean(dsc)) <= 1e-4 else "")
print("결론:", "다른 라벨 묶음으로 확인할 가치 있음" if (c1 and c2 and c3) else "y14 종료, K4 유지")
print("[report only] 3-seed mean diff incl. seed 0: 61-90 %+.6f best %+.6f Scratch 61-90 %+.6f" % (
    np.mean([d(s, LATE) for s in range(3)]), np.mean([d(s, BEST) for s in range(3)]), np.mean([d(s, SCRL) for s in range(3)])))

print("\n[report] class F1 y14 - K4: best (confusion) per seed s0*/s1/s2, worst of s1-2 | 61-90 (history) per seed, worst of s1-2")
for c in C:
    b = [D[("y14", s)]["best_pc"][c] - D[("K4", s)]["best_pc"][c] for s in range(3)]
    l = [D[("y14", s)]["late_pc"][c] - D[("K4", s)]["late_pc"][c] for s in range(3)]
    print(f"  {c:9s} best " + " ".join(f"{x:+.4f}" for x in b) + f" worst {min(b[1:]):+.4f} | 61-90 " + " ".join(f"{x:+.4f}" for x in l)
          + f" worst {min(l[1:]):+.4f}{'  *' if c in MIN else ''}")
for s in range(3):
    m5 = lambda a, key: np.mean([D[(a, s)][key][c] for c in MIN])
    print(f"  minority5 s{s}: best K4 {m5('K4', 'best_pc'):.4f} y14 {m5('y14', 'best_pc'):.4f} | 61-90 K4 {m5('K4', 'late_pc'):.4f} y14 {m5('y14', 'late_pc'):.4f}{tag(s)}")

print("\n[report] best-checkpoint confusion: none->Scratch, none->Edge-Loc, Scratch->none, Scratch->Loc")
for s in range(3):
    for a in ("K4", "y14"):
        cm = D[(a, s)]["cm"]
        print(f"  {a:3s} s{s}", cm[I("none"), I("Scratch")], cm[I("none"), I("Edge-Loc")], cm[I("Scratch"), I("none")], cm[I("Scratch"), I("Loc")], tag(s))
