"""Edge-Loc·Loc: K4 와 S 의 순위 능력(AP)과 기준선 차이. val, 마지막 epoch 9회."""
import sys, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from sklearn.metrics import average_precision_score as ap
L_ = np.load("C:/Users/annan/wafer_cache/wm811k_labels.npy"); N = {2: "Edge-Loc", 4: "Loc", 6: "Scratch"}
def f1(y, q, c): return 2 * ((y == c) & (q == c)).sum() / ((y == c).sum() + (q == c).sum())
for c in N:
    for a in ("K4", "S"):
        r = []
        for l in range(3):
            for s in range(3):
                z = np.load(f"runs/{'y16' if l == 0 else 'y20'}/ver3ft_resnet18_{a}_wc_lab{l}_s{s}_valprobs.npz"); y = L_[z["val_idx"]]; P = z["last"].astype(float)
                m = np.isin(y, [c, 8]); ratio = np.log(P[:, c] + 1e-9) - np.log(P[:, 8] + 1e-9); G = [f1(y, (P * np.where(np.arange(9) == c, np.exp(b), 1)).argmax(1), c) for b in np.arange(-4, 2.1, .5)]
                r.append((ap(y == c, P[:, c]), ap(y[m] == c, ratio[m]), f1(y, P.argmax(1), c), max(G), np.arange(-4, 2.1, .5)[int(np.argmax(G))]))
        r = np.array(r); print(f"{N[c]:8s} {a:2s} AP {r[:,0].mean():.3f} | none 상대 AP {r[:,1].mean():.3f} | F1 {r[:,2].mean():.3f} | 기준선을 val 에 맞춘 상한 F1 {r[:,3].mean():.3f} (이동 {r[:,4].mean():+.1f})")
