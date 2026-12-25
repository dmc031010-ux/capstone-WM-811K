"""y15 (y14_val_breakdown.py 복사, 02 대응으로 칩 구간 Scratch FP 추가): K4 s0 와 y15 best FT 체크포인트의 val 예측으로 구간별 Scratch 지표. val 만 계산.
- 불량률 구간 (실행 전 고정): val 웨이퍼의 96 맵 불량 픽셀 / 유효 픽셀 < 3%, 3–8%, ≥ 8%
- 칩 수 구간: dies < 1200 / ≥ 1200
python -X utf8 debate/y15/y15_val_breakdown.py → runs/y15/y15_val_breakdown.json
"""
import json, os, sys
import numpy as np
import torch
W6 = "C:/Users/annan/umm_m6"
sys.path.insert(0, W6); sys.path.insert(0, os.path.join(W6, "scripts"))
from run_spwnet_bench import compute_metrics, predict_probs  # noqa: E402
from scripts.run_wafer_recl import _build_resnet18_encoder  # noqa: E402
from wafer.data import CLASSES, NUM_CLASSES, WM811K  # noqa: E402

U = "C:/Users/annan/OneDrive/바탕 화면/umm"; C = "C:/Users/annan/wafer_cache"
ARMS = {"K4": (f"{U}/runs/m6verify/ver3ft_resnet18_K4_e_lab0_s0_best.pt", f"{U}/runs/m6verify/K4_e_lab0_s0_eval.json"),
        "y15": (f"{U}/runs/y15/ver3ft_resnet18_y15_e_lab0_s0_best.pt", f"{U}/runs/y15/y15_e_lab0_s0_eval.json")}
dev = torch.device("cuda")
ds = WM811K(C, size=96, split_seed=0); vi = ds.val; yv = ds.labels[vi]
dies = np.load(f"{C}/wm811k_shapes_dies.npy")[vi, 2]
fr = []
for s0 in range(0, len(vi), 2048):
    x = ds.fetch(vi[s0:s0 + 2048], dev)[:, 0]
    fr.append(((x > 1.5).flatten(1).sum(1) / (x > 0.5).flatten(1).sum(1).clamp_min(1)).cpu().numpy())
fr = np.concatenate(fr); fbin = np.digitize(fr, [0.03, 0.08]); FB = ["fr<3%", "fr3-8%", "fr>=8%"]
S, N = CLASSES.index("Scratch"), CLASSES.index("none")
out = {"bins_n": {FB[b]: dict(all=int((fbin == b).sum()), scratch=int(((fbin == b) & (yv == S)).sum())) for b in range(3)}}
for k, (pt, js) in ARMS.items():
    m = _build_resnet18_encoder(num_classes=NUM_CLASSES).to(dev)
    m.load_state_dict(torch.load(pt, map_location=dev, weights_only=True))
    pr = predict_probs(m, ds, vi, dev); pred = pr.argmax(1)
    ref = json.load(open(js, encoding="utf8"))["ft"]["val"]["all"]["macro_f1"]
    mac = compute_metrics(yv, pr)["macro_f1"]; assert abs(mac - ref) < 2e-3, (k, mac, ref)
    r = dict(val_macro_recomputed=mac, json_val_macro=ref)
    for b in range(3):
        mb = fbin == b
        r[FB[b]] = dict(scratch_tp=int(((yv == S) & (pred == S) & mb).sum()), scratch_n=int(((yv == S) & mb).sum()),
                        scratch_to_none=int(((yv == S) & (pred == N) & mb).sum()), none_to_scratch=int(((yv == N) & (pred == S) & mb).sum()))
    for nm, mb in (("chips<1200", dies < 1200), ("chips>=1200", dies >= 1200)):
        tp = int(((yv == S) & (pred == S) & mb).sum()); n = int(((yv == S) & mb).sum())
        fp = int(((yv != S) & (pred == S) & mb).sum())
        r[nm] = dict(scratch_tp=tp, scratch_n=n, scratch_fp=fp, scratch_fn=n - tp, scratch_recall=tp / n if n else None,
                     scratch_f1=2 * tp / (2 * tp + fp + n - tp) if (tp + fp + n) else None)
    out[k] = r
json.dump(out, open(f"{U}/runs/y15/y15_val_breakdown.json", "w", encoding="utf8"), indent=2)
print(json.dumps(out, indent=1))
