"""S8-b. Can one map alone reveal that it is mirrored or off by one die? Naive Bayes against where the product usually fails (other lots, 5 neighbours each side left out). usage: s8b.py <part> <parts>"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="2"
import numpy as np
from peakmem import cap, peak
cap(1.5); part,parts=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); P="F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy"
s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p,c=np.unique(s,axis=0,return_inverse=True,return_counts=True); p=p.reshape(-1); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8)
SH=[(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)]
def src(h,w,t):
    """index of the true die behind each observed die under hypothesis t (-1: outside)"""
    i,j=np.mgrid[:h,:w]
    if t<3: a,b=[(h-1-i,j),(i,w-1-j),(h-1-i,w-1-j)][t]; return (a*w+b).reshape(-1)
    d,e=SH[t-3]; a,b=i-d,j-e; return np.where((a>=0)&(a<h)&(b>=0)&(b<w),a*w+b,-1).reshape(-1)
big=np.flatnonzero((c>=300)&(up[:,0]<=96)&(up[:,1]<=96)&(up[:,2]>=100)); big=big[np.argsort(-c[big])][part::parts]; out=[]
for g in big:
    r=np.flatnonzero((p==g)&(f>0)&(f<.6)); L,l=np.unique(lot[r],return_inverse=True)
    if len(L)<30: continue
    h,w,n=up[g]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); M=np.load(P,mmap_mode="r"); X=np.empty((len(r),h*w),bool); D=np.zeros(h*w,bool)
    for a in range(0,len(r),2000):
        x=V[np.asarray(M[r[a:a+2000]])].reshape(-1,96,96)[:,ri][:,:,ci].reshape(-1,h*w); X[a:a+2000]=x==2; D|=(x>0).any(0)
    del M; S=np.zeros((len(L),h*w),np.float32); st=np.r_[np.searchsorted(l,np.arange(len(L))),len(r)]
    for q in range(len(L)): S[q]=X[st[q]:st[q+1]].sum(0)
    m=np.diff(st).astype(np.float32); cs=np.vstack([np.zeros((1,h*w),np.float64),np.cumsum(S,0,dtype=np.float64)]); cm=np.r_[0,np.cumsum(m)]; T=[src(h,w,t) for t in range(11)]; Z=np.zeros((len(r),11),np.float32)
    for q in range(len(L)):
        a,b=max(0,q-5),min(len(L),q+6); k=cs[-1]-cs[b]+cs[a]; N=cm[-1]-cm[b]+cm[a]; pr=(k+.5)/(N+1); lo,l1=np.log(pr/(1-pr)),np.log(1-pr); x=X[st[q]:st[q+1]].astype(np.float32)
        for t in range(11):
            u=T[t]; ok=D&(u>=0)&D[u]; Z[st[q]:st[q+1],t]=x[:,ok]@(lo[u[ok]]-lo[ok]).astype(np.float32)+(l1[u[ok]]-l1[ok]).sum()
    out.append(np.c_[r,np.full(len(r),g),Z]); 
np.save(f"s8b_{part}.npy",np.concatenate(out)); print("part %d: %d products, %d wafers, %.0fs, peak RAM %.2f GB"%(part,len(out),sum(map(len,out)),time.time()-t0,peak()[0]))
