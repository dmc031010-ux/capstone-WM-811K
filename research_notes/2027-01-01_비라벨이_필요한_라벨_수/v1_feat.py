"""Frozen features (pretrained encoder, before any fine-tuning). usage: v1_feat.py name:seed ...   Val/Test not used."""
import os, sys, time
os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
from peakmem import peak
torch.set_num_threads(4); C="F:/umm_export/umm_models/wafer_cache/"; sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model, to_input
from wafer.data import unpack2bit, WM811K
L=np.load(C+"wm811k_labels.npy"); d=WM811K.__new__(WM811K); d.labels=L; d.train,d.val,d.test=d._split(0); labs=[d.labeled_subset(.05,s) for s in range(3)]; hid=np.setdiff1d(d.train,np.concatenate(labs)); U=np.random.default_rng(1).choice(hid,24000,replace=False); ev=np.setdiff1d(np.load("m1_sel.npz")["s"],U)
P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r")
for ns in sys.argv[1:]:
    n,s=ns.split(":"); s=int(s); t=time.time(); f={"r1":"diegrid_similar_die","z":"labonly_diegrid_similar_die"}[n]; m=build_model("wmr131k_rzp",9); m.fc=torch.nn.Identity(); r=m.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/{f}_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r.missing_keys,r; m.eval(); o={}
    with torch.inference_mode():
        for k,ix in(("L",labs[s]),("U",U),("E",ev)):
            o[k]=np.concatenate([m(to_input(unpack2bit(torch.from_numpy(np.array(P[ix[a:a+256]]))))).numpy() for a in range(0,len(ix),256)]); o[k+"i"]=ix
    np.savez(f"v1_{n}_s{s}.npz",**o); print(ns,{k:o[k].shape for k in"LUE"},"%.0fs %.2fGB"%(time.time()-t,peak()[0]),flush=True)
