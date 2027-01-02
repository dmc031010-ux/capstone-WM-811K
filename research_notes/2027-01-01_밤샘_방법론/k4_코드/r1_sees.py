"""Does our best classifier (R1, seed 0) see the odd/even split? 36 features and 9 scores of all wafers of random full lots. (CPU)"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="5"
import numpy as np, torch
from peakmem import peak
Q=os.path.dirname(os.path.abspath(__file__))+"/"; t0=time.time(); torch.set_num_threads(5); sys.path[:0]=["F:/umm_export/capstone-WM-811K"]
from wafer.models import build_model, to_input
from wafer.data import unpack2bit
m=np.load(Q+"s1_meta.npz"); T,rows=m["T"],m["rows"]; n=np.bincount(T); st=np.r_[0,np.cumsum(n)[:-1]]; O=np.load(Q+"f1.npz")["O"]; st,n=st[O],n[O]; pick=np.sort(np.random.default_rng(3).choice(np.flatnonzero(n==25),int(sys.argv[1]),replace=False)); idx=(st[pick][:,None]+np.arange(25)).reshape(-1)
net=build_model("wmr131k_rzp",9).eval(); net.load_state_dict(torch.load("F:/umm_export/capstone-WM-811K/results/tourney_ft_wmr131k_rzp_diegrid/seed0/wmr131k_rzp_diegrid_best.pt",map_location="cpu",weights_only=True)); feat=np.zeros((len(idx),36),np.float32); logit=np.zeros((len(idx),9),np.float32)
with torch.no_grad():
    for a in range(0,len(idx),100):
        P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); f,_,_=net.encode_with_spatial(to_input(unpack2bit(torch.from_numpy(np.array(P[rows[idx[a:a+100]]]))))); del P; feat[a:a+100]=f.numpy(); logit[a:a+100]=net.fc(f).numpy()
        if a==0: print("first batch, RAM %.2f GB (commit %.2f), %.0fs"%(*peak(),time.time()-t0),flush=True)
np.savez(Q+"r1_sees.npz",pick=pick,feat=feat,logit=logit); print("features of %d wafers, peak RAM %.2f GB (commit %.2f), %.0fs"%(len(idx),*peak(),time.time()-t0))
