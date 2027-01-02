"""Odd-minus-even maps of every full lot, made twice: from slots 0-11 (A) and from slots 12-24 (B). 48x48 cells, unit length, plus the exact shuffle p-value of half A. (CPU, memory capped)"""
import os, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
from peakmem import cap, peak
cap(1.4)
import numpy as np
Q=os.path.dirname(os.path.abspath(__file__))+"/"; t0=time.time(); D=2304
m=np.load(Q+"s1_meta.npz"); T,rows,slot=(m[k] for k in ("T","rows","slot")); n=np.bincount(T); st=np.r_[0,np.cumsum(n)[:-1]]; nl=len(n); shape=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); prod=np.unique(shape[rows[st]],axis=0,return_inverse=True)[1].reshape(-1); O=np.load(Q+"f1.npz")["O"]; n,st,prod=n[O],st[O],prod[O]; cnt=np.bincount(prod,n); S=np.load(Q+"f3_sums.npz")["S"]; tot=np.zeros((prod.max()+1,D)); np.add.at(tot,prod,S)
pool=lambda x: x.reshape(-1,48,2,48,2).sum((2,4)).reshape(len(x),-1); pA=np.ones(nl); fa,fb=open(Q+"k4_dA.f16","wb"),open(Q+"k4_dB.f16","wb")
for a in range(0,nl,64):
    b=min(a+64,nl); idx=np.concatenate([np.arange(st[i],st[i]+n[i]) for i in range(a,b)]); l=np.repeat(np.arange(b-a),n[a:b]); first=np.r_[0,np.cumsum(n[a:b])[:-1]]; P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); p=np.array(P[rows[idx]]); del P
    c=np.stack([(p>>s)&3 for s in (0,2,4,6)],-1).reshape(len(p),9216); x=pool((c==2).astype(np.float32)); V=pool((c[first]>0).astype(np.float32)); V1=np.maximum(V,1); w=(V>1).astype(np.float32); base=(tot[prod[a:b]]-S[a:b])/V1/np.maximum(cnt[prod[a:b]]-n[a:b],1)[:,None]
    y=(x/V1[l]-base[l])*w[l]; y-=(y.sum(1)/w.sum(1)[l])[:,None]*w[l]; y=(y/np.sqrt((y*y).sum(1)+1e-12)[:,None]).astype(np.float32); out=np.zeros((2,b-a,D),np.float32)
    for i in range(b-a):
        k=slice(first[i],first[i]+n[a+i]); s=slot[idx[k]]; o=s%2==1; Y=y[k]
        for h,A in enumerate((s<12,s>=12)):
            if min((A&o).sum(),(A&~o).sum())<3: continue
            d=Y[A&o].mean(0)-Y[A&~o].mean(0); out[h,i]=d/np.sqrt((d*d).sum()+1e-12)
            if h==0: r=np.random.default_rng(a+i); C=Y[A]@Y[A].T; q=o[A]; zz=np.where(q,1/q.sum(),-1/(~q).sum()); Z=np.stack([zz]+[r.permutation(zz) for _ in range(400)]); t=((Z@C)*Z).sum(1); pA[a+i]=(1+(t[1:]>=t[0]*(1-1e-7)).sum())/401
    fa.write(out[0].astype(np.float16).tobytes()); fb.write(out[1].astype(np.float16).tobytes())
fa.close(); fb.close(); np.savez(Q+"k4_half.npz",pA=pA); print("half A splits: p <= 0.05 %.1f%%, p <= 0.01 %.1f%% of lots | peak RAM %.2f GB, %.0fs"%(100*(pA<=.05).mean(),100*(pA<=.01).mean(),peak()[0],time.time()-t0))
