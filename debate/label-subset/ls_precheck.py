"""label-subset 사전 검사 (CPU, 학습 없음): 인코더·라벨 해시 manifest, 인코더 키 검사."""
import hashlib, json, os, sys, time
sys.path.insert(0, "C:/Users/annan/umm_m6")
import numpy as np, torch
from scripts.run_wafer_recl import _build_resnet18_encoder
from wafer.data import WM811K, NUM_CLASSES
C = "C:/Users/annan/wafer_cache"; out = sys.argv[1]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = {"encoders": {}, "label_idx_sha256": {}}
ok = True
for s in range(3):
    for f in ("simclr_random_cut_e50.pt", "k13_4_lab0_e50.pt"):
        p = f"{C}/ver3/runs/resnet18/p0.05/seed{s}/{f}"
        sd = torch.load(p, map_location="cpu", weights_only=True)
        m = _build_resnet18_encoder(num_classes=NUM_CLASSES)
        mis, unx = m.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=False)
        good = set(mis) == {"fc.weight", "fc.bias"} and len(unx) == 0
        ok &= good
        man["encoders"][p] = {"sha256": sha(p), "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(p))), "missing": list(mis), "unexpected": list(unx), "ok": good}
ds = WM811K(C, size=96, split_seed=0)
for L in (0, 1, 2):
    a = np.sort(ds.labeled_subset(0.05, L)).astype(np.int64)
    man["label_idx_sha256"][str(L)] = {"n": int(len(a)), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
man["all_ok"] = bool(ok)
json.dump(man, open(out, "w", encoding="utf-8"), indent=2)
print("precheck all_ok", ok, {L: v["sha256"][:12] for L, v in man["label_idx_sha256"].items()})
sys.exit(0 if ok else 1)
