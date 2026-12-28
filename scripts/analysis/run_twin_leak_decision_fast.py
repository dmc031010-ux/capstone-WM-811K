import json, os, sys, time
sys.path.insert(0, r"F:\umm_export\capstone-WM-811K")
import numpy as np
import torch
import torch.nn.functional as F
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, cache_paths, unpack2bit

t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(1)
print(f"DEVICE={dev}", flush=True)

# Exact same random split (seed=0) as WM811K without loading 1.87GB into RAM!
cache_dir = r"F:\umm_export\umm_models\wafer_cache"
packed_path, label_path = cache_paths(cache_dir, 96)
labels_all = np.load(label_path)
rng0 = np.random.default_rng(0)
tr_l, va_l, te_l = [], [], []
for c in range(NUM_CLASSES):
    idx = rng0.permutation(np.nonzero(labels_all == c)[0])
    n_tr = int(round(0.8 * len(idx)))
    n_va = int(round(0.1 * len(idx)))
    tr_l.append(idx[:n_tr]); va_l.append(idx[n_tr:n_tr + n_va]); te_l.append(idx[n_tr + n_va:])
rand_tr, rand_va, rand_te = np.concatenate(tr_l), np.concatenate(va_l), np.concatenate(te_l)

# Load ONLY labeled wafers (~398MB uint8) straight into GPU VRAM via mmap!
lab_global = np.nonzero(labels_all >= 0)[0]
g2l = np.full(len(labels_all), -1, dtype=np.int32)
g2l[lab_global] = np.arange(len(lab_global), dtype=np.int32)

mm = np.load(packed_path, mmap_mode="r")
lab_packed_np = np.array(mm[lab_global], dtype=np.uint8, copy=True)
del mm
gpu_packed = torch.from_numpy(lab_packed_np).to(dev)
del lab_packed_np
gpu_labels = torch.from_numpy(labels_all[lab_global].astype(np.int64)).to(dev)
print(f"Loaded {len(lab_global)} labeled wafers to VRAM ({gpu_packed.nbytes/1024**2:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

# Sanity check against unpack2bit output range
test_x = unpack2bit(gpu_packed[:4])
assert test_x.shape == (4, 1, 96, 96) and test_x.min() >= 0 and test_x.max() <= 2

spz = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lot_twin_splits.npz"))
tr_clean = spz["tr_clean"]
va_idx = spz["va_idx"]
te_idx = spz["te_idx"]
tr_twin = spz["tr_twin"]
te_twin = spz["te_twin"]

rng_ctrl = np.random.default_rng(123)
tr_y_clean = labels_all[tr_clean]
rand_drop = np.zeros(len(tr_clean), dtype=bool)
for c in range(NUM_CLASSES):
    n_drop = int(((tr_y_clean == c) & tr_twin).sum())
    if n_drop > 0:
        cand = np.nonzero(tr_y_clean == c)[0]
        rand_drop[rng_ctrl.choice(cand, size=n_drop, replace=False)] = True

def to_local_t(gidx):
    loc = g2l[gidx]
    assert (loc >= 0).all()
    return torch.from_numpy(loc.astype(np.int64)).to(dev)

splits = [
    ("RandomSplit",   to_local_t(rand_tr),              to_local_t(rand_va), to_local_t(rand_te), None),
    ("LotExactClean", to_local_t(tr_clean),             to_local_t(va_idx),  to_local_t(te_idx),  torch.from_numpy(te_twin).to(dev)),
    ("RandDropCtrl",  to_local_t(tr_clean[~rand_drop]), to_local_t(va_idx),  to_local_t(te_idx),  torch.from_numpy(te_twin).to(dev)),
    ("TwinClean",     to_local_t(tr_clean[~tr_twin]),   to_local_t(va_idx),  to_local_t(te_idx),  torch.from_numpy(te_twin).to(dev)),
]

def d4_aug(x):
    g = torch.randint(8, (len(x),), device=x.device)
    o = torch.empty_like(x)
    for k in range(8):
        s = g == k
        if s.any():
            o[s] = torch.rot90(x[s].flip(-1) if k > 3 else x[s], k % 4, (2, 3))
    return o

@torch.no_grad()
def evaluate(model, loc_idx, bs=512):
    model.eval()
    preds = []
    for i in range(0, len(loc_idx), bs):
        x = wm.to_input(unpack2bit(gpu_packed[loc_idx[i:i+bs]]))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            preds.append(model(x).argmax(1))
    preds = torch.cat(preds).cpu().numpy()
    y = gpu_labels[loc_idx].cpu().numpy()
    f1s = []
    for c in range(NUM_CLASSES):
        tp = ((y == c) & (preds == c)).sum()
        fp = ((y != c) & (preds == c)).sum()
        fn = ((y == c) & (preds != c)).sum()
        f1s.append(float(2 * tp / max(1, 2 * tp + fp + fn)))
    return float(np.mean(f1s)), f1s, preds, y

def train_and_eval(arch, split_name, tr, va, te, te_exp_mask, epochs=15, bs=256, seed=0):
    t1 = time.time()
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = wm.build_model(arch, NUM_CLASSES).to(dev)
    lr = 2e-3 if arch == "wmr131k_rzp" else 1e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_ep = len(tr) // bs
    total_steps = epochs * steps_per_ep
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    best_va = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(tr), device=dev)
        for b in range(steps_per_ep):
            bi = tr[perm[b*bs:(b+1)*bs]]
            x = d4_aug(wm.to_input(unpack2bit(gpu_packed[bi])))
            y = gpu_labels[bi]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                loss = F.cross_entropy(model(x), y)
            scaler.scale(loss).backward()
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sch.step()
        if ep in (epochs - 4, epochs - 3, epochs - 2, epochs - 1):
            va_m, _, _, _ = evaluate(model, va)
            if va_m > best_va:
                best_va = va_m
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_m, te_f1s, te_preds, te_y = evaluate(model, te)
    exp_center_rec = unexp_center_rec = None
    if te_exp_mask is not None:
        exp_np = te_exp_mask.cpu().numpy()
        m_ec = (te_y == 0) & exp_np
        m_uc = (te_y == 0) & (~exp_np)
        exp_center_rec = float((te_preds[m_ec] == 0).mean()) if m_ec.any() else None
        unexp_center_rec = float((te_preds[m_uc] == 0).mean()) if m_uc.any() else None

    rec = {
        "arch": arch,
        "split": split_name,
        "n_train": int(len(tr)),
        "val_macro": round(best_va, 4),
        "test_macro": round(te_m, 4),
        "per_class_f1": {CLASSES[c]: round(te_f1s[c], 4) for c in range(NUM_CLASSES)},
        "exp_center_rec": round(exp_center_rec, 4) if exp_center_rec is not None else None,
        "unexp_center_rec": round(unexp_center_rec, 4) if unexp_center_rec is not None else None,
        "sec": round(time.time() - t1, 1),
    }
    print(
        f"{arch:12s} | {split_name:13s} | Val={best_va:.4f} | Test={te_m:.4f} | "
        f"Cen={te_f1s[0]:.4f} EL={te_f1s[2]:.4f} Loc={te_f1s[4]:.4f} Rnd={te_f1s[5]:.4f} Scr={te_f1s[6]:.4f} | "
        f"CenRec(exp/unexp)={rec['exp_center_rec']}/{rec['unexp_center_rec']} | {rec['sec']:.1f}s",
        flush=True,
    )
    return rec

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin_leak_decision_results.json")
results = json.load(open(out_path, "r", encoding="utf-8")) if os.path.exists(out_path) else []
done = {(r["arch"], r["split"]) for r in results}
print(f"Resuming with {len(done)} already completed: {sorted(done)}", flush=True)

for arch in ("wmr131k_rzp", "resnet18"):
    for split_name, tr, va, te, te_exp in splits:
        if (arch, split_name) in done:
            print(f"SKIP {arch} | {split_name}", flush=True)
            continue
        results.append(train_and_eval(arch, split_name, tr, va, te, te_exp))
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

print(f"\nALL_8_DONE elapsed={time.time()-t0:.1f}s", flush=True)
