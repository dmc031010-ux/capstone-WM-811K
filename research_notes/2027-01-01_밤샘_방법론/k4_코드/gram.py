"""25 x 25 likeness table of the wafers of every full lot (unit excess maps, 48x48). Order of lots = f1_borrow order. (CPU, memory capped)"""
import os, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="5"
from peakmem import cap, peak
cap(1.2)
import numpy as np
Q=os.path.dirname(os.path.abspath(__file__))+"/"; t0=time.time(); D=2304
m=np.load(Q+"s1_meta.npz"); T,rows,slot=(m[k] for k in ("T","rows","slot")); n=np.bincount(T); st=np.r_[0,np.cumsum(n)[:-1]]; nl=len(n); shape=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); prod=np.unique(shape[rows[st]],axis=0,return_inverse=True)[1].reshape(-1); O=np.load(Q+"f1.npz")["O"]; n,st,prod=n[O],st[O],prod[O]; cnt=np.bincount(prod,n); S=np.load(Q+"f3_sums.npz")["S"]; tot=np.zeros((prod.max()+1,D),np.float32); np.add.at(tot,prod,S.astype(np.float32)); fail=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
pool=lambda x: x.reshape(-1,48,2,48,2).sum((2,4)).reshape(len(x),-1); C=np.full((nl,25,25),np.nan,np.float32); f=np.full((nl,25),np.nan,np.float32)
for a in range(0,nl,64):
    b=min(a+64,nl); idx=np.concatenate([np.arange(st[i],st[i]+n[i]) for i in range(a,b)]); l=np.repeat(np.arange(b-a),n[a:b]); first=np.r_[0,np.cumsum(n[a:b])[:-1]]; P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); p=np.array(P[rows[idx]]); del P
    c=np.stack([(p>>s)&3 for s in (0,2,4,6)],-1).reshape(len(p),9216); x=pool((c==2).astype(np.uint8)).astype(np.float32); V=pool((c[first]>0).astype(np.uint8)).astype(np.float32); V1=np.maximum(V,1); w=(V>1).astype(np.float32); base=(tot[prod[a:b]]-S[a:b])/V1/np.maximum(cnt[prod[a:b]]-n[a:b],1)[:,None]
    y=(x/V1[l]-base[l].astype(np.float32))*w[l]; y-=(y.sum(1)/w.sum(1)[l])[:,None]*w[l]; y/=np.sqrt((y*y).sum(1)+1e-12)[:,None]
    for i in range(b-a):
        if n[a+i]==25: k=slice(first[i],first[i]+25); C[a+i]=y[k]@y[k].T; f[a+i]=fail[rows[idx[k]]]
np.savez(Q+"gram48.npz",C=C,f=f,prod=prod); print("lots with all 25 wafers: %d of %d, peak RAM %.2f GB, %.0fs"%(np.isfinite(C[:,0,0]).sum(),nl,peak()[0],time.time()-t0))
