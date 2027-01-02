"""Name-free 'how striking is this wafer' scores on die cells, each against its own chance twin. Writes y1.npz"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
from scipy.ndimage import uniform_filter,label
from peakmem import cap,peak
cap(2.0); t0=time.time(); iu=np.load("v1_r1_s0.npz")["Ui"]; HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[iu]
P={"real":np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r")[iu],"twin":np.load("x1_maps.npz")["rad"]}
sh=np.array([0,2,4,6]); a,b=int(sys.argv[1]),int(sys.argv[2]); O={k:np.zeros((b-a,3),"f4") for k in P}
for k,M in P.items():
    for q in range(a,b):
        m=((M[q][:,:,None]>>sh)&3).reshape(96,96); H,W=min(HW[q,0],96),min(HW[q,1],96); c=m[np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W))]; ok=(c>0).astype("f4"); f=(c==2).astype("f4"); p=f.sum()/ok.sum()
        if p==0: continue
        z=0
        for r in(3,5,9,15):
            n=uniform_filter(ok,r,mode="constant")*r*r; h=uniform_filter(f,r,mode="constant")*r*r; n=np.maximum(n,1); z=max(z,((h-n*p)/np.sqrt(n*p*(1-p)+.25)).max())
        L,_=label(f,np.ones((3,3))); O[k][q-a]=(z,np.log1p(np.bincount(L.ravel())[1:].max()),p)
np.savez(f"y1_{a}.npz",**O); print(a,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
