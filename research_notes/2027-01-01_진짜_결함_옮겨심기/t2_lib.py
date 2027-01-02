"""Library of real clusters: every wafer's largest 8-connected failing cluster if >=8 dies and >=2x the largest cluster of 5 chance shuffles (t1 rule). Unlabelled wafers + the 5% labelled of seeds 0-2. usage: t2_lib.py <part> <parts>"""
import os, sys, time
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy import ndimage as nd
from peakmem import cap, peak
cap(1.0); part,parts=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.data import WM811K
C="F:/umm_export/umm_models/wafer_cache/"; L=np.load(C+"wm811k_labels.npy"); S=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); rng=np.random.default_rng(part)
d=WM811K.__new__(WM811K); d.labels=L; d.train,d.val,d.test=d._split(0); I=np.sort(np.concatenate([np.flatnonzero(L<0)]+[np.unique(np.concatenate([d.labeled_subset(.05,s) for s in range(3)]))]))[part::parts]
sh=np.array([0,2,4,6]); E=np.ones((3,3),bool); ids,mask,geo=[],[],[]
for i in I:
    h,w,n=S[i]
    if h>96 or w>96 or h<12 or w<12: continue
    X=((P[i][:,:,None]>>sh)&3).reshape(96,96)[((np.arange(h)+.5)*96/h).astype(int)][:,((np.arange(w)+.5)*96/w).astype(int)]; M=X==2; m=int(M.sum())
    if m<8: continue
    l,_=nd.label(M,E); c=np.bincount(l.ravel()); c[0]=0; b=c.argmax()
    if c[b]<8: continue
    D=X>0; Z=np.zeros_like(M); z=np.zeros(D.sum(),bool); z[:m]=1; ok=True
    for _ in range(5):
        Z[D]=rng.permutation(z)
        if 2*np.bincount(nd.label(Z,E)[0].ravel())[1:].max()>c[b]: ok=False; break
    if not ok: continue
    K=l==b; y,x=np.nonzero(K); e=np.maximum(np.linalg.eigvalsh(np.cov(np.c_[y,x].T)),0); F=np.zeros((96,96),bool); F[:h,:w]=K; ids.append(i); mask.append(np.packbits(F)); geo.append((h,w,c[b],np.sqrt(12*e[1])+1,np.sqrt(12*e[0])+1))
np.savez(f"t2_{part}.npz",ids=np.array(ids),mask=np.array(mask),geo=np.array(geo,np.float32)); print(part,len(I),"->",len(ids),"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
