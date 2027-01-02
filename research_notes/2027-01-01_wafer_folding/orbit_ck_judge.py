import numpy as np

a, b = np.load("orbit_ck_0.npz"), np.load("orbit_ck_1.npz")
off = np.load("lots.npz")
T = off["T"][0].reshape(-1, 2)
for k in (2, 3, 4, 5, 6):
    o = a[f"k{k}"] + b[f"k{k}"]                                  # each half is filled by exactly one part
    x, y = o[:, 0::2], o[:, 1::2]                                # (5 searches, lots, [score, radius, angle])
    n = 360 // k
    d = np.abs(x[..., 2] - y[..., 2]); d = np.minimum(d, n - d)
    agree = (np.abs(x[..., 1] - y[..., 1]) <= 1) & (d <= 6)
    lo = np.minimum(x[..., 0], y[..., 0])
    row = []
    for line in (2, 2.5, 3, 4, 5):
        c = (agree & (lo >= line)).sum(1)
        row.append(f"line {line}: {c[0]:5d} vs {c[1:].mean():6.1f} (x{c[0] / max(c[1:].mean(), 0.5):.1f})")
    print(f"k={k}  lots named twice, equal angles vs random angles | " + " | ".join(row))
