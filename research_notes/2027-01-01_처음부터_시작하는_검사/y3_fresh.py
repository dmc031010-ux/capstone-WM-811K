"""Fresh pool never looked at: blob sizes + R1 features. usage: y3_fresh.py <seed>"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
from scipy.ndimage import label
from peakmem import cap,peak
torch.set_num_threads(4); cap(2.0); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
from wafer.data import unpack2bit,WM811K
s=int(sys.argv[1]); t=time.time(); C="F:/umm_export/umm_models/wafer_cache/"; Y=np.load(C+"wm811k_labels.npy"); d=WM811K.__new__(WM811K); d.labels=Y; d.train,d.val,d.test=d._split(0)
hid=np.setdiff1d(d.train,np.concatenate([d.labeled_subset(.05,k) for k in range(3)])); o=np.load("v1_r1_s0.npz"); hid=np.setdiff1d(hid,np.r_[o["Ui"],o["Ei"]]); iu=np.sort(np.random.default_rng(77).choice(hid,24000,replace=False))
P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r")[iu]; HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[iu]
m=build_model("wmr131k_rzp",9); m.fc=torch.nn.Identity(); r=m.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/diegrid_similar_die_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r.missing_keys; m.eval()
with torch.inference_mode(): F=np.concatenate([m(to_input(unpack2bit(torch.from_numpy(P[a:a+256])))).numpy() for a in range(0,len(P),256)])
B=np.zeros(len(P)); sh=np.array([0,2,4,6])
if s==0:
    for q in range(len(P)):
        M=((P[q][:,:,None]>>sh)&3).reshape(96,96); H,W=min(HW[q,0],96),min(HW[q,1],96); f=M[np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W))]==2
        if f.any(): L,_=label(f,np.ones((3,3))); B[q]=np.bincount(L.ravel())[1:].max()
    np.save("y3_blob.npy",B)
np.savez(f"y3_s{s}.npz",U=F,Ui=iu); print(s,"%.0fs %.2fGB"%(time.time()-t,peak()[0]))
