"""K7a (looking only, no gate). Does a wafer map contain the order in which the dies were tested? Residual correlation between dies at each offset, and the turn-around sign of a back-and-forth path. usage: k7a.py <part> <parts>"""
import sys, time
import numpy as np
from peakmem import cap, peak
cap(1.0); t0=time.time(); part,parts=int(sys.argv[1]),int(sys.argv[2]); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8); P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); rng=np.random.default_rng(0)
u,g,c=np.unique(s,axis=0,return_inverse=True,return_counts=True); g=g.reshape(-1); big=[k for k in np.argsort(-c) if c[k]>=2500 and u[k][0]<=96 and u[k][1]<=96 and u[k][2]>=250][:48]; out=[]
def load(r,h,w):
    ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); M=np.empty((len(r),h,w),np.uint8)
    for a in range(0,len(r),1000): M[a:a+1000]=V[np.asarray(P[r[a:a+1000]])].reshape(-1,96,96)[:,ri][:,:,ci]
    return M
def resid(F,die):
    F=F.astype(np.float32); p=F.mean(0); n=F.sum((1,2)); e=np.clip(p[None]*(n/p.sum())[:,None,None],1e-4,.95); R=(F-e)/np.sqrt(e*(1-e)); R=np.clip(R,-3,12); R[:,~die|(p<.002)|(p>.9)]=0; return R,(die&(p>=.002)&(p<=.9))
def auto(R,ok,dr,dc):
    h,w=ok.shape; a=(slice(0,h-dr),slice(max(0,-dc),w-max(0,dc))); b=(slice(dr,h),slice(max(0,dc),w-max(0,-dc))); k=(ok[a]&ok[b]).sum(); return (R[(slice(None),)+a]*R[(slice(None),)+b]).sum((1,2))/max(k,1)
def turn(R,ok):
    """even minus odd row pairs, right end minus left end: nonzero only when the path runs back and forth along rows"""
    h,w=ok.shape; T=np.zeros(len(R)); n=0
    for r in range(h-1):
        a,b=np.flatnonzero(ok[r]),np.flatnonzero(ok[r+1])
        if len(a)<8 or len(b)<8: continue
        for k in range(3): T+=(1 if r%2==0 else -1)*(R[:,r,a[-1-k]]*R[:,r+1,b[-1-k]]-R[:,r,a[k]]*R[:,r+1,b[k]]); n+=2
    return T/max(n,1)
for k in big[part::parts]:
    r=np.flatnonzero(g==k); r=np.sort(rng.choice(r,min(len(r),5000),replace=False)); h,w,d=u[k]; M=load(r,h,w); die=(M>0).mean(0)>.5; F=(M==2)&die; n=F.sum((1,2)); q=(n>=3)&(n<=np.quantile(n,.6)); F=F[q]; l=lot[r[q]]; R,ok=resid(F,die); D=np.zeros((7,13)); 
    for dr in range(7):
        for dc in range(-6,7):
            if dr or dc>0: D[dr,dc+6]=auto(R,ok,dr,dc).mean()
    tr,tc=turn(R,ok),turn(R.transpose(0,2,1),ok.T); ul,li=np.unique(l,return_inverse=True); nl=np.bincount(li); z=[]
    for t in (tr,tc): m=np.bincount(li,t); z.append(m.sum()/np.sqrt((m**2).sum()+1e-12))
    out.append((int(k),h,w,d,len(F),len(ul),tr.mean(),z[0],tc.mean(),z[1],*D.reshape(-1))); print("%3dx%-3d %4d dies %5d wafers %4d lots | along row +1 %.3f +2 %.3f +3 %.3f +4 %.3f | along column +1 %.3f +2 %.3f +3 %.3f +4 %.3f | diagonal %.3f %.3f | turn: rows z %+.1f, columns z %+.1f"%(h,w,d,len(F),len(ul),D[0,7],D[0,8],D[0,9],D[0,10],D[1,6],D[2,6],D[3,6],D[4,6],D[1,7],D[1,5],z[0],z[1]),flush=True)
np.save(f"k7a_{part}.npy",np.array(out,float)); print("part",part,"%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
