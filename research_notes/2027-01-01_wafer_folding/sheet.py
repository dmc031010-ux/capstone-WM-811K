"""Picture check: repeating wafers from different products (top: map, bottom: same map with the repeated positions marked)."""
from cap import cap

J = cap(1.6)
import numpy as np
from PIL import Image, ImageDraw

import maps as M

z = np.load("wafer_scan.npz"); T, ARG, AB = z["T"][0], z["ARG"][0], z["AB"]
hit = np.load("hit.npy")
code = M.SHAPES[:, 0].astype(np.int64) * 10 ** 9 + M.SHAPES[:, 1] * 10 ** 6 + M.SHAPES[:, 2]
names = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
pick, seen = [], {}
rng = np.random.default_rng(3)
lab = hit[np.isin(M.LABELS[hit], [5, 1, 8, 0])]
for q in list(lab[np.argsort(-T[lab])][:60]) + list(hit[np.argsort(-T[hit])]):
    k = (code[q], M.LABELS[q])
    if seen.get(code[q], 0) >= 2 or q in pick:
        continue
    seen[code[q]] = seen.get(code[q], 0) + 1
    pick.append(int(q))
    if len(pick) == 16:
        break
want = np.zeros(M.N, bool); want[pick] = True
img = {}
for idx, h, w, x in M.stream(want):
    for i, y in zip(idx, x):
        img[int(i)] = y
C = np.array([[255, 255, 255], [205, 214, 222], [200, 30, 40]], np.uint8)
S = 230
sheet = Image.new("RGB", (8 * S, 4 * (S + 16)), "white")
d = ImageDraw.Draw(sheet)
for n, q in enumerate(pick):
    y = img[q]; h, w = y.shape
    a, b = AB[ARG[q, 0]]; i, j = ARG[q, 1], ARG[q, 2]
    a1 = C[y]
    a2 = a1.copy()
    on = (np.arange(h) % a == i)[:, None] & (np.arange(w) % b == j)[None]
    a2[on & (y == 2)] = (20, 90, 220); a2[on & (y == 1)] = (250, 200, 60)
    r, c = n // 8, n % 8
    for k, v in enumerate((a1, a2)):
        s = Image.fromarray(v).resize((S - 8, S - 8), Image.NEAREST)
        sheet.paste(s, (c * S + 4, (2 * r + k) * (S + 16) + 14))
    lb = names[M.LABELS[q]] if M.LABELS[q] >= 0 else "no label"
    d.text((c * S + 4, 2 * r * (S + 16) + 1), f"{lb} {h}x{w} period {a}x{b} T={T[q]:.1f}", fill="black")
    d.text((c * S + 4, (2 * r + 1) * (S + 16) + 1), "blue=fail, yellow=pass at repeated spot", fill="gray")
sheet.save("examples.png")
print([(q, round(float(T[q]), 1)) for q in pick])
