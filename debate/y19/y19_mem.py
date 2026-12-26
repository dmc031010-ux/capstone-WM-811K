"""y19 메모리·시간 측정: python y19_mem.py K. 균형 배치 (실제 샘플러) 학습 step 과 val 일부 예측."""
import sys, time
sys.path.insert(0, "C:/Users/annan/umm_y19/scripts")
from y19_ft import *
k = int(sys.argv[1]); P = Points("C:/Users/annan/OneDrive/바탕 화면/umm/runs/y19/points_lab0_p0.05.npz"); d = torch.device("cuda"); set_seed(0)
m = PointNetY19(k=k).to(d); o = torch.optim.AdamW(m.parameters(), lr=1e-3); sc = torch.amp.GradScaler(); s = BalancedSampler(P.labels[:P.n_lab], 0, power=0.); r = np.random.default_rng(0); mp = 0
for i in range(14):
    if i == 4: torch.cuda.synchronize(); t = time.time()
    rr = s(256); X = P.batch(rr, d, r, True); mp = max(mp, int(X[1].sum())); o.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16): lg = m(*X)
    l = F.cross_entropy(lg, torch.from_numpy(P.labels[rr]).to(d)); sc.scale(l).backward(); sc.step(o); sc.update()
torch.cuda.synchronize(); st = (time.time() - t) / 10
print(f"k={k} step={st:.3f}s alloc={torch.cuda.max_memory_allocated() / 2**20:.0f}MB reserved={torch.cuda.max_memory_reserved() / 2**20:.0f}MB max_points={mp} loss={l.item():.3f}", flush=True)
t = time.time(); p = predict(m, P, P.val_rows[:3072], d); ev = (time.time() - t) * len(P.val_rows) / 3072
print(f"val={ev:.1f}s epoch={28 * st + ev:.1f}s 3seed={(28 * st + ev) * 270 / 3600:.2f}h finite={np.isfinite(p).all()}")
