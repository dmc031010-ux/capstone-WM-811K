"""K7f (looking only). Blind scan for parallel-test groups: for every product and every die step, how often does a run of failures have exactly n dies? Chance and real scratches give smoothly falling counts; a probe card with n sites gives a spike at n. usage: k7f.py <part> <parts>"""
import sys, time
import numpy as np
from peakmem import cap, peak
cap(0.5); t0=time.time(); part,parts=int(sys.argv[1]),int(sys.argv[2]); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy",mmap_mode="r"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8); P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); rng=np.random.default_rng(0)
key=s[:,0].astype(np.int64)*10**8+s[:,1].astype(np.int64)*10**5+s[:,2]; u,c=np.unique(key,return_counts=True); S=[(int(k//10**8),int(k//10**5%1000),int(k%10**5),int(n),int(k)) for k,n in zip(u,c)]; big=sorted([p for p in S if p[3]>=150 and p[0]<=96 and p[1]<=96 and p[2]>=100],key=lambda p:-p[3]); del s; D=[(a,b) for a in range(5) for b in range(-4,5) if a or b>0]; X=24; out=[]; meta=[]
def load(r,h,w):
    ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); M=np.empty((len(r),h,w),np.uint8)
    for a in range(0,len(r),500): M[a:a+500]=V[np.asarray(P[r[a:a+500]])].reshape(-1,96,96)[:,ri][:,:,ci]
    return M
def ends(F,a,b):
    """run length at the last die of every run of failures along the step (a,b), zero elsewhere"""
    N,h,w=F.shape; L=F.astype(np.uint8)
    if a: 
        for i in range(a,h):
            if b>=0: L[:,i,b:]=np.where(F[:,i,b:],L[:,i-a,:w-b]+1,0)
            else: L[:,i,:w+b]=np.where(F[:,i,:w+b],L[:,i-a,-b:]+1,0)
        nx=np.zeros_like(F)
        if b>=0: nx[:,:h-a,:w-b]=F[:,a:,b:]
        else: nx[:,:h-a,-b:]=F[:,a:,:w+b]
    else:
        for j in range(b,w): L[:,:,j]=np.where(F[:,:,j],L[:,:,j-b]+1,0)
        nx=np.zeros_like(F); nx[:,:,:w-b]=F[:,:,b:]
    return np.where(nx,0,L)
if __name__=="__main__":
    for h,w,d,n0,k in big[part::parts]:
        r=np.flatnonzero(key==k); r=np.sort(rng.choice(r,min(len(r),4500),replace=False)); H=np.zeros((len(D),X+1),np.int64); m=0
        for a in range(0,len(r),1500):
            M=load(r[a:a+1500],h,w); F=M==2; q=F.sum((1,2)); F=F[(q>=2)&(q<=.15*d)]; m+=len(F)
            if len(F): H+=np.stack([np.bincount(np.minimum(ends(F,*v).reshape(-1),X),minlength=X+1) for v in D])
        H[:,0]=0; out.append(H); meta.append((h,w,d,n0,m))
    np.savez(f"k7f_{part}.npz",H=np.array(out),meta=np.array(meta),D=np.array(D)); print("part",part,"products",len(out),"of",len(big),"wafers used",sum(x[4] for x in meta),"%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
