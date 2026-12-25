"""y13: K4 s0 와 y13 best FT 체크포인트의 val 확률 평균 앙상블 (참고값). val 만 계산.

python -X utf8 debate/y13/y13_ensemble.py  → runs/y13/y13_ensemble_val.json
"""
import json, os, sys
import numpy as np
import torch
W6 = "C:/Users/annan/umm_m6"
sys.path.insert(0, W6); sys.path.insert(0, os.path.join(W6, "scripts"))
from run_spwnet_bench import compute_metrics, predict_probs  # noqa: E402
from scripts.run_wafer_recl import _build_resnet18_encoder  # noqa: E402
from wafer.data import CLASSES, NUM_CLASSES, WM811K  # noqa: E402

U = "C:/Users/annan/OneDrive/바탕 화면/umm"
C = "C:/Users/annan/wafer_cache"
ARMS = {"K4": (f"{U}/runs/m6verify/ver3ft_resnet18_K4_e_lab0_s0_best.pt", f"{U}/runs/m6verify/K4_e_lab0_s0_eval.json"),
        "y13": (f"{U}/runs/y13/ver3ft_resnet18_y13_HF_e_lab0_s0_best.pt", f"{U}/runs/y13/y13_HF_e_lab0_s0_eval.json")}
dev = torch.device("cuda")
ds = WM811K(C, size=96, split_seed=0)
yv = ds.labels[ds.val]
probs, out = {}, {}
for k, (pt, js) in ARMS.items():
    m = _build_resnet18_encoder(num_classes=NUM_CLASSES).to(dev)
    m.load_state_dict(torch.load(pt, map_location=dev, weights_only=True))
    probs[k] = predict_probs(m, ds, ds.val, dev)
    met = compute_metrics(yv, probs[k])
    ref = json.load(open(js, encoding="utf8"))["ft"]["val"]["all"]["macro_f1"]
    assert abs(met["macro_f1"] - ref) < 2e-3, (k, met["macro_f1"], ref)  # 재계산 = JSON val
    out[k] = dict(macro_f1=met["macro_f1"], json_val_macro=ref, per_class_f1=met["per_class_f1"])
ens = compute_metrics(yv, (probs["K4"] + probs["y13"]) / 2)
out["ensemble_mean"] = dict(macro_f1=ens["macro_f1"], per_class_f1=ens["per_class_f1"], confusion=np.asarray(ens["confusion"]).tolist())
wk = probs["K4"].argmax(1) != yv; wy = probs["y13"].argmax(1) != yv
out["error_overlap"] = dict(both_wrong=int((wk & wy).sum()), only_K4_wrong=int((wk & ~wy).sum()),
                            only_y13_wrong=int((~wk & wy).sum()), n_val=int(len(yv)),
                            pred_agree=float((probs["K4"].argmax(1) == probs["y13"].argmax(1)).mean()))
nonnone = yv != CLASSES.index("none")
out["error_overlap_non_none"] = dict(both_wrong=int((wk & wy & nonnone).sum()), only_K4_wrong=int((wk & ~wy & nonnone).sum()),
                                     only_y13_wrong=int((~wk & wy & nonnone).sum()), n=int(nonnone.sum()))
json.dump(out, open(f"{U}/runs/y13/y13_ensemble_val.json", "w", encoding="utf8"), indent=2, default=float)
print(json.dumps({k: (v["macro_f1"] if "macro_f1" in v else v) for k, v in out.items()}, indent=1, default=float))
