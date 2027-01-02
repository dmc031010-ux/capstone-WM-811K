import json, sys, numpy as np
C = "Center Donut Edge-Loc Edge-Ring Loc Random Scratch Near-full none".split()
W = dict(Center=1747, Donut=502, Edge=3430, Loc=1830, Random=555, Scratch=936)
P = dict(P1=6, P2=4, P3=2, P4=0, P5=1, P6=3, P7=5)
name = np.array(["Edge" if c.startswith("Edge") else c for c in C])
d = np.load(sys.argv[1]); y = name[d["y"]]
def show(tag, h):
    a = {c: float((h[y == c] == c).mean()) for c in W}
    print(f"{tag:22s} macro {np.mean(list(a.values()))*100:5.1f}  weighted {sum(a[c]*W[c] for c in W)/sum(W.values())*100:5.1f} ", {c: round(v*100, 1) for c, v in a.items()}); return a
ours = []
for s, p in enumerate(d["prob"]):
    q = p.copy(); q[:, 7:] = -1; h = name[q.argmax(1)]; ours.append(h == y); show(f"ours free s{s}", h)
ours = np.array(ours).mean(0)
for f in sys.argv[2:]:
    j = json.load(open(f)); a = np.full(len(y), -1)
    for k, v in j.items():
        a[int(k):int(k)+len(v["ans"])] = [P[t] for t in v["ans"]]
    ok = a >= 0; h = name[a]; assert ok.all(), (~ok).sum()
    show("judge " + f.split("/")[-1], h)
    diff = ours - (h == y); per = [diff[y == c].mean() for c in W]
    rng = np.random.default_rng(0); idx = [np.nonzero(y == c)[0] for c in W]
    bs = [np.mean([diff[rng.choice(i, len(i))].mean() for i in idx]) for _ in range(4000)]
    print(f"   ours - judge = {np.mean(per)*100:+.1f}%p  95% CI [{np.quantile(bs,.025)*100:+.1f}, {np.quantile(bs,.975)*100:+.1f}]", {c: round(v*100, 1) for c, v in zip(W, per)})
    print("   judge confusion (row true):"); L = list(W)
    for c in L: print("    ", f"{c:8s}", [int(((y == c) & (h == k)).sum()) for k in L])
