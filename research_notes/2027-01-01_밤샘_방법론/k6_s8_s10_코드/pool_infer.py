"""Val answers of one stored model (CPU, one view). usage: pool_infer.py <name> <seed>"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="3"
import numpy as np, torch
torch.set_num_threads(3); R="F:/umm_export/capstone-WM-811K/"; C="F:/umm_export/umm_models/wafer_cache/"; sys.path.insert(0,R)
from wafer.models import build_model, to_input
from wafer.data import unpack2bit
n,s=sys.argv[1],sys.argv[2]; path={"kd":f"{C}teacher_unlabeled_ft/p0.05/seed{s}/tu_soft_kd_best.pt","b0":f"{C}dual_metric_ft/p0.05/seed{s}/dm_b0_best.pt","r1":f"{R}results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_best.pt","no":f"{R}results/tourney_ft_wmr131k_rzp/seed{s}/wmr131k_rzp_nossl_best.pt","kd2":f"{C}teacher_unlabeled_ft/p0.05/seed{s}/tu_label_prop_best.pt"}[n]
va=np.load("pool_cover.npz")["va"]; net=build_model("wmr131k_rzp",9).eval(); net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)); P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); o=np.argsort(va); L=np.zeros((len(va),9),np.float32); t=time.time()
with torch.no_grad():
    for a in range(0,len(va),128): L[o[a:a+128]]=net(to_input(unpack2bit(torch.from_numpy(np.array(P[va[o[a:a+128]]])))).contiguous()).numpy()
np.save(f"val_{n}_s{s}.npy",L); y=np.load(C+"wm811k_labels.npy")[va]; q=L.argmax(1); f=[2*((q==c)&(y==c)).sum()/((q==c).sum()+(y==c).sum()) for c in range(9)]; print(n,s,"Val Macro F1 %.4f in %.0fs"%(np.mean(f),time.time()-t))
