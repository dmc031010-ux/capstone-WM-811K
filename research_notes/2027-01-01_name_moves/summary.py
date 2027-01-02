"""Gate table for step 1 (prereg: 사전등록.md). Reads only the metrics files."""
import json
import os
from statistics import mean

O = "F:/umm_export/capstone-WM-811K/results/name_moves"
R3 = ("Donut", "Random", "Near-full")
S, N = 6, 8
rows = {}
for k in (0, 1):
    for s in range(3):
        for arm in ("base", "copy", "move"):
            f = f"{O}/seed{s}_k{k}/{arm}_metrics.json"
            if os.path.exists(f):
                rows[arm, s, k] = json.load(open(f, encoding="utf-8"))
get = {
    "Val Macro": lambda r: r["val"]["all"]["macro_f1"] * 100,
    "Val Scratch": lambda r: r["val"]["all"]["per_class_f1"]["Scratch"] * 100,
    "Val S->none": lambda r: r["val"]["all"]["confusion"][S][N],
    "Val none->S": lambda r: r["val"]["all"]["confusion"][N][S],
    "Hid Macro": lambda r: r["hidden"]["all"]["macro_f1"] * 100,
    "Hid rare3": lambda r: mean(r["hidden"]["all"]["per_class_f1"][c] for c in R3) * 100,
    "Hid Scratch": lambda r: r["hidden"]["all"]["per_class_f1"]["Scratch"] * 100,
    "Hid Small": lambda r: r["hidden"]["small_lt1200"]["macro_f1"] * 100,
    "Hid Large": lambda r: r["hidden"]["large_ge1200"]["macro_f1"] * 100,
}
full = [(s, k) for k in (0, 1) for s in range(3) if all((a, s, k) in rows for a in ("base", "copy", "move"))]
print("complete trios:", full)
print(f"{'':12}" + "".join(f"{a:>9}" for a in ("base", "copy", "move")) + "   move-copy (per seed)          move-base (per seed)")
for name, f in get.items():
    v = {a: mean(f(rows[a, s, k]) for s, k in full) for a in ("base", "copy", "move")}
    line = f"{name:12}" + "".join(f"{v[a]:9.2f}" for a in v)
    for ref in ("copy", "base"):
        d = [mean(f(rows["move", s, k]) - f(rows[ref, s, k]) for s2, k in full if s2 == s) for s in sorted({s for s, _ in full})]
        line += f"   {v['move'] - v[ref]:+6.2f} (" + " ".join(f"{x:+.2f}" for x in d) + ")"
    print(line)
if len(full) == 6:
    d = lambda n, ref: [mean(get[n](rows["move", s, k]) - get[n](rows[ref, s, k]) for k in (0, 1)) for s in range(3)]
    g = [mean(d("Hid Macro", "copy")) >= 0.5 and min(d("Hid Macro", "copy")) > 0, mean(d("Hid Macro", "base")) >= 0.5 and min(d("Hid Macro", "base")) > 0,
         mean(d("Val Macro", "copy")) > 0 and mean(d("Val Macro", "base")) > 0, mean(d("Hid Scratch", "base")) >= -0.5]
    print("gate 1-4:", g, "PASS -> keep" if all(g) else "FAIL -> discard")
