"""Same statistic and same gates as blocks_judge.py, read at a finer row of lines (the gate says 'at some line'), plus how often the F1 period agrees at lower lines."""
import contextlib
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open("blocks_judge.py", encoding="utf-8").read(), "blocks_judge.py", "exec"))
print("G1 finer: line | products regular / null mean / null max | ratio")
for t in np.arange(1.6, 3.3, 0.2):
    k = (same & (low >= t)).sum((1, 2))
    print(f"   {t:.1f} | {k[0]:3} / {k[1:].mean():5.2f} / {k[1:].max():2} | {k[0] / max(k[1:].mean(), .05):.1f}")
print("G2 finer: line | directions with an F1 repeat | multiple of the block period | products shuffled")
keys = list(f1)
for t in (1.5, 2.0, 2.5, 3.0):
    c = [(int(ok[i]), ax, PH[int(R[0, ax, i, 0, 1])][0]) for ax in (0, 1) for i in range(len(ok)) if same[0, ax, i] and low[0, ax, i] >= t and int(ok[i]) in f1]
    real = [fit(a, f1[p], ax) >= .5 for p, ax, a in c]
    null = [np.mean([fit(a, f1[keys[rng.integers(len(keys))]], ax) >= .5 for p, ax, a in c]) for _ in range(1000)]
    eq = [np.mean([q[ax] == a for q in f1[p]]) >= .5 for p, ax, a in c]
    print(f"   {t:.1f} | {len(c):3} | {100 * np.mean(real):.0f} % | {100 * np.mean(null):.0f} % (chance of at least the real share {np.mean(np.array(null) >= np.mean(real)):.3f}) | equal {sum(eq)}")
    if t == 2.0:
        for p, ax, a in c:
            print("       ", size[p], "rows" if ax == 0 else "cols", "block", a, "F1", sorted(f1[p])[:8])
