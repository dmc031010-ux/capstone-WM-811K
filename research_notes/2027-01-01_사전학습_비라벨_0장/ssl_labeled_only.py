"""대조군 Z: scripts/run_diegrid_ssl.py --hn similar --grid die 와 같고, 비라벨 10만 장 대신 그 시드의 라벨 5% 웨이퍼를 반복해 넣는다(이름은 안 씀).
usage: ssl_labeled_only.py <seed> [--smoke out.pt]   (smoke: CPU, 걸음 2개)"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), HERE]
import numpy as np, torch
from peakmem import peak
from scripts import run_diegrid_ssl as D
from wafer.selfsup import V3

CACHE = r"F:\umm_export\umm_models\wafer_cache"; DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"

def fail_ratio(packed):
    """wafer.selfsup.fail_ratio 와 같은 식, 주어진 웨이퍼만."""
    v = np.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], -1)
    return (v == 2).sum((1, 2, 3)) / np.maximum((v > 0).sum((1, 2, 3)), 1)

def labeled_only(ds, seed):
    lab = ds.labeled_subset(0.05, seed); keep = lab[fail_ratio(ds.packed[lab]) >= V3["r0"]]; sub = np.resize(keep, V3["n_sub"])
    assert np.isin(sub, lab).all() and not np.isin(sub, np.concatenate([ds.unlabeled, ds.val, ds.test])).any()
    print(f"[Z] 라벨 {len(lab)}장 중 불량 2% 이상 {len(keep)}장을 {len(sub)}장으로 반복, 비라벨 0장, 결함 {(ds.labels[keep] != 8).sum()}장", flush=True)
    return sub

p = argparse.ArgumentParser(); p.add_argument("seed", type=int); p.add_argument("--smoke"); a = p.parse_args()
tag = "labonly_diegrid_similar_die"
out = a.smoke or os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{a.seed}", f"{tag}_wmr131k_rzp_e50.pt")
if os.path.exists(out): sys.exit(print(f"이미 있음: {out}"))
ds = D.SizedWM811K(CACHE, DIES); ds.packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r"); sub = labeled_only(ds, a.seed)  # mmap: 같은 값, RAM만 절약
if a.smoke:
    ref = np.load(os.path.join(CACHE, "ver3", "ssl_subset_random.npy")); print("R1 풀", len(ref), "최소 불량 비율 %.4f" % fail_ratio(ds.packed[ref[:3000]]).min()); sub = sub[:512]
D.H.make_hybrid_batch = lambda x, coords, **kw: D.make_diegrid_batch(x, ds.last_hw, hn="similar", grid="die", hn_prob=kw["hn_prob"], bg_noise_max=kw["bg_noise_max"])
# run_diegrid_ssl.main 의 값 그대로
args = argparse.Namespace(mode=tag, seed=a.seed, ssl_epochs=1 if a.smoke else 50, no_resume=False, batch_size=128, ssl_lr=1e-3, ssl_wd=1e-4, temp=0.2, bg_noise_max=0.04, hn_prob=0.80, grad_clip=1.0,
    lam_vicreg=1.0, lam_twin=1.0, no_grain=False, no_cmv=True, two_view_cd=False, hn_mode=tag, nested_hn=True, count_match_hn=False, cross_twin=False)
device = torch.device("cpu" if a.smoke else "cuda")
if not a.smoke:
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
D.H.pretrain_hybrid("wmr131k_rzp", None, ds, sub, args, 0.0, 0.0, True, tag, device, out)
print("peak RAM/commit GB %.2f %.2f" % peak(), flush=True)
