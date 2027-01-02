"""Added-up maps of whole lots whose two halves independently found the same period and the same position. One lot per product."""
from cap import cap

J = cap(0.5)
import numpy as np
from PIL import Image, ImageDraw

import maps as M

z = np.load("lots.npz")
T, A, AB, meta, gid, beg, end, prod = z["T"][0], z["ARG"][0], z["AB"], z["meta"], z["gid"], z["beg"], z["end"], z["prod"]
lo = np.minimum(T[0::2], T[1::2])
same = (A[0::2] == A[1::2]).all(1)
c = np.nonzero(same & (lo >= 4))[0]
c = c[np.argsort(-lo[c])]
seen, pick = set(), []
for l in c:
    p = prod[beg[meta[2 * l, 0]]]
    if p not in seen:
        seen.add(p); pick.append(l)
print("lots", len(c), "products", len({int(prod[beg[meta[2 * l, 0]]]) for l in c}), "wafers", int(meta[2 * c, 2].sum() + meta[2 * c + 1, 2].sum()))
S, sheet = 220, None
pick = pick[:21]
sheet = Image.new("RGB", (7 * S, 3 * (S + 14)), "white")
d = ImageDraw.Draw(sheet)
for n, l in enumerate(pick):
    g = meta[2 * l, 0]
    q = np.arange(beg[g], end[g]); q = q[gid[q] == l]
    h, w = M.SHAPES[q[0], :2]
    x = M.native(M.read(beg[g], end[g] - beg[g])[q - beg[g]], h, w)
    r = (x == 2).mean(0); v = x[0] > 0
    r = np.clip(r / max(np.quantile(r[v], 0.98), 0.05), 0, 1)
    img = np.stack([255 - 40 * r, 255 - 215 * r, 255 - 225 * r], -1); img[~v] = 235
    row, col = n // 7, n % 7
    sheet.paste(Image.fromarray(img.astype(np.uint8)).resize((S - 6, S - 6), Image.NEAREST), (col * S + 3, row * (S + 14) + 13))
    a, b = AB[A[2 * l, 0]]
    lab = np.unique(M.LABELS[q], return_counts=True)
    d.text((col * S + 3, row * (S + 14) + 1), f"{h}x{w} period {a}x{b} z={lo[l]:.1f} n={len(q)}", fill="black")
sheet.save("lots_examples.png")
