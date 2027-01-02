"""Real clusters in unlabelled vs 5%-labelled wafers, on the die grid. usage: t1_parts.py <part> <parts>"""
import os, sys, time
os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy import ndimage as nd
from peakmem import cap, peak
cap(1.0); part,parts=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.data import WM811K
C="F:/umm_export/umm_models/wafer_cache/"; L=np.load(C+"wm811k_labels.npy"); S=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); rng=np.random.default_rng(0)
d=WM811K.__new__(WM811K); d.labels=L; d.train,d.val,d.test=d._split(0); lab=d.labeled_subset(.05,0); hid=np.setdiff1d(d.train,np.concatenate([d.labeled_subset(.05,s) for s in range(3)]))
un=rng.choice(np.flatnonzero(L<0),24000,replace=False); hs=np.concatenate([rng.permutation(hid[L[hid]==c])[:800] for c in range(9)]); I=np.concatenate([un,lab,hs]); G=np.r_[np.zeros(len(un)),np.ones(len(lab)),np.full(len(hs),2)]
k=np.arange(part,len(I),parts); R=[]; sh=np.array([0,2,4,6]); E=np.ones((3,3),bool)
def comp(M):
    """largest 8-connected failing cluster: size, length, width (die units, from second moments), dies"""
    l,n=nd.label(M,E)
    if n==0: return 0,0.,0.
    c=np.bincount(l.ravel()); c[0]=0; b=c.argmax(); y,x=np.nonzero(l==b)
    if len(y)<3: return len(y),0.,0.
    e=np.linalg.eigvalsh(np.cov(np.c_[y,x].T)); return len(y),float(np.sqrt(12*max(e[1],0))+1),float(np.sqrt(12*max(e[0],0))+1)
for q in k:
    i=I[q]; h,w,n=S[i]
    if h>96 or w>96 or h<12 or w<12: continue
    X=((P[i][:,:,None]>>sh)&3).reshape(96,96); Y=X[((np.arange(h)+.5)*96/h).astype(int)][:,((np.arange(w)+.5)*96/w).astype(int)]; M=Y==2; D=Y>0; s,a,b=comp(M); Z=np.zeros_like(M); z=np.zeros(D.sum(),bool); z[:M.sum()]=1; null=0
    for _ in range(5): Z[D]=rng.permutation(z); null=max(null,np.bincount(nd.label(Z,E)[0].ravel())[1:].max() if z.any() else 0)
    R.append((G[q],L[i],s,a,b,null,M.sum(),D.sum()))
np.save(f"t1_{part}.npy",np.array(R,float)); print(part,len(R),"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
