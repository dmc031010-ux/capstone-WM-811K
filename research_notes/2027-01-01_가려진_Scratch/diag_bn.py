"""진단: 저장된 모델의 BN 통계만 라벨 5%로 다시 재면 Val이 돌아오는가. 학습 배치에서의 정확도도 본다."""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden import P, A, wm
D = sys.argv[1]; dev = torch.device("cuda"); ds = P.Pool(D, dev)
idx = np.load(f"{D}/splits/random_lab_s0.npy"); p = P.sample_prob(ds.labels[idx], np.ones(len(idx)), 0.)
for arm in ("base", "full"):
    m = wm.build_model("wmr131k_rzp", 9).to(dev); m.load_state_dict(torch.load(f"results/hidden_scratch/{arm}_s0.pt", map_location=dev)["m"])
    f = lambda: (lambda v: f"Val {v['macro_f1']:.4f} Scratch {v['per_class_f1']['Scratch']:.3f} none->S {np.array(v['confusion'])[8, 6]}")(P.compute_metrics(ds.labels[ds.va], P.predict_probs(m, ds, ds.va, dev)))
    print(arm, "그대로", f())
    tr = P.compute_metrics(ds.labels[idx], P.predict_probs(m, ds, idx, dev)); print("  학습 라벨 Macro", round(tr["macro_f1"], 4))
    bn = [q for q in m.modules() if isinstance(q, torch.nn.modules.batchnorm._BatchNorm)]
    old = [(q.running_mean.clone(), q.running_var.clone()) for q in bn]
    for q in bn: q.reset_running_stats(); q.momentum = None
    m.train(); rng = np.random.default_rng(0); hit = []
    with torch.no_grad():
        for _ in range(100):
            b = idx[rng.choice(len(idx), 256, p=p)]
            hit.append((m.fc(m.encode_with_spatial(wm.to_input(A.hflip(A.rotate(ds.fetch(b, dev)))))[0]).argmax(1).cpu().numpy() == ds.labels[b]).mean())
    print("  학습 방식 배치 정확도", round(float(np.mean(hit)), 4), "| BN 다시 잰 뒤", f(), "| 분산 비", round(float(torch.cat([(a[1] / q.running_var.clamp(min=1e-8)) for a, q in zip(old, bn)]).median()), 3))
