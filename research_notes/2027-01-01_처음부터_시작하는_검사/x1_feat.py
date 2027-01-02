import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
from peakmem import cap,peak
torch.set_num_threads(4); cap(2.5); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
from wafer.data import unpack2bit
s=int(sys.argv[1]); t=time.time(); C="F:/umm_export/umm_models/wafer_cache/"; m=build_model("wmr131k_rzp",9); m.fc=torch.nn.Identity(); r=m.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/diegrid_similar_die_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r.missing_keys; m.eval()
M=np.load("x1_maps.npz"); o={}
with torch.inference_mode():
    for k in M.files:
        X=torch.from_numpy(M[k]); o[k]=np.concatenate([m(to_input(unpack2bit(X[a:a+256]))).numpy() for a in range(0,len(X),256)])
np.savez(f"x1_f{s}.npz",**o); print(s,"%.0fs %.2fGB"%(time.time()-t,peak()[0]))
