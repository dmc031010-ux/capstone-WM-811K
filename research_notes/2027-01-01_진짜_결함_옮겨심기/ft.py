"""R1과 같은 미세조정(dg1/run_ft.py 레시피, 같은 코드 사본) + 숨긴 풀 채점. usage: ft.py <unlab|lab> <seed>"""
import json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__)); R = r"C:\Users\HoMe\AppData\Roaming\orca\chat-scratch\f42998fa33b0a255106a199141395654\tft\repo"; sys.path[:0] = [R, HERE]
import numpy as np, torch
import run_spwnet_v2_tournament as T
from peakmem import peak
from wafer import models as wm
from wafer.data import WM811K, NUM_CLASSES
assert os.path.abspath(T.__file__).startswith(R) and os.path.abspath(wm.__file__).startswith(R)
C = r"F:\umm_export\umm_models\wafer_cache"; RES = r"F:\umm_export\capstone-WM-811K\results"
arm = sys.argv[1]; s = int(sys.argv[2]); ck = os.path.join(C, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{s}", f"real_{arm}_die_wmr131k_rzp_e50.pt")
def net():
    wm.USE_SA = False; wm.SOFT_STEM = False; wm.POOL_MODE = None; wm.INPUT_DILATE = 0; wm.IMAGENET = False
    return wm.build_model("wmr131k_rzp", NUM_CLASSES)
def build(spec, args):
    m = net(); miss, unx = m.load_state_dict({k: v for k, v in torch.load(ck, map_location="cpu", weights_only=True).items() if not k.startswith("fc.")}, strict=False)
    assert set(miss) == {"fc.weight", "fc.bias"} and not unx, (miss, unx)
    print(f"loaded {ck} missing={miss} unexpected={unx}", flush=True); return m
T.build_model_from_spec = build
d = torch.device("cuda"); ds = WM811K(C, size=96, split_seed=0); lab = ds.labeled_subset(0.05, seed=s); dies = np.load(T.DEFAULT_DIES)[:, 2]
out = os.path.join(RES, "ssl_real_defects", arm, f"seed{s}")
spec = dict(arch="wmr131k_rzp", wd=3e-4, warmup_epochs=5, label_smoothing=0.0, init=f"real_{arm}", frac=0.05, n_lab=len(lab), enc_ckpt=ck, recipe="spwnet_v2_tournament_60ep")
args = types.SimpleNamespace(out_dir=out, overwrite=False, seed=s, epochs=60, batch_size=256, lr=1.5e-3, wd=1e-4, warmup_epochs=0, sample_pow=0.35, label_smoothing=0.0, gate_reg=1e-3, dropout=0.1)
T.run_one_config(f"wmr131k_rzp_real_{arm}", spec, ds, lab, dies[ds.val], dies[ds.test], args, d)
pool = np.setdiff1d(ds.train, np.concatenate([ds.labeled_subset(0.05, seed=k) for k in range(3)])); y = ds.labels[pool]; r = {"n": len(pool)}
for n, p in dict(nossl=f"{RES}/tourney_ft_wmr131k_rzp/seed{s}/wmr131k_rzp_nossl_best.pt", r1=f"{RES}/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt", t=f"{out}/wmr131k_rzp_real_{arm}_best.pt").items():
    m = net(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); q = T.predict_probs(m.to(d).eval(), ds, pool, d); q = (q.cpu().numpy() if torch.is_tensor(q) else q).argmax(1)
    cm = np.zeros((9, 9), int); np.add.at(cm, (y, q), 1); f = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))
    r[n] = dict(macro=float(f.mean()), per_class=f.round(4).tolist(), s_to_n=int(cm[6, 8]), n_to_s=int(cm[8, 6]))
json.dump(r, open(os.path.join(out, "hidden_pool.json"), "w"), indent=1); print("hidden pool", r["n"], {k: round(r[k]["macro"], 4) for k in ("nossl", "r1", "t")}, "peak RAM/commit GB %.2f %.2f" % peak(), flush=True)
