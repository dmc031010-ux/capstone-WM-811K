"""S8-a. Was any wafer recorded twice with its map shifted by one die, turned or mirrored? Same product, same wafer number, different lots. Control: wafer number + 1. (CPU)
usage: s8_scan.py <part> <parts>"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="3"
import numpy as np
from peakmem import cap, peak
cap(1.6); part,parts=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); P="F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy"
s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); num=np.load("wm811k_waferno.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p,c=np.unique(s,axis=0,return_inverse=True,return_counts=True); p=p.reshape(-1); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8)
def move(x,m):
    if m<8:
        a,b=[(0,1),(1,0),(1,1),(1,-1),(0,-1),(-1,0),(-1,-1),(-1,1)][m]; y=np.zeros_like(x); h,w=x.shape[1:]; y[:,max(a,0):h+min(a,0),max(b,0):w+min(b,0)]=x[:,max(-a,0):h+min(-a,0),max(-b,0):w+min(-b,0)]; return y
    return [x[:,::-1,::-1],x[:,:,::-1],x[:,::-1],x.transpose(0,2,1),x.transpose(0,2,1)[:,:,::-1],x.transpose(0,2,1)[:,::-1],x.transpose(0,2,1)[:,::-1,::-1]][m-8]
NAME=["right 1","down 1","down-right 1","down-left 1","left 1","up 1","up-left 1","up-right 1","turn 180","mirror left-right","mirror up-down","transpose","quarter turn A","quarter turn B","anti-transpose"]
big=np.flatnonzero((c>=50)&(up[:,0]<=96)&(up[:,1]<=96)&(up[:,2]>=100)); big=big[np.argsort(-c[big])][part::parts]; O=[]; seen=0; pairs=[0,0]; same=[0,0]; chk=[0,0]
for g in big:
    r=np.flatnonzero((p==g)&(f>0)&(f<.6))
    if len(r)<2: continue
    h,w,n=up[g]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); assert (((ri+.5)*h/96).astype(int)==np.arange(h)).all() and (((ci+.5)*w/96).astype(int)==np.arange(w)).all(); M=np.load(P,mmap_mode="r"); X=np.empty((len(r),h,w),bool)
    for a in range(0,len(r),2000): X[a:a+2000]=V[np.asarray(M[r[a:a+2000]])].reshape(-1,96,96)[:,ri][:,:,ci]==2
    del M; mu=X.mean(0,dtype=np.float32); k=X.reshape(len(r),-1).sum(1)>=8; r,X=r[k],X[k]; seen+=len(r)
    if len(r)<2: continue
    by=[np.flatnonzero(num[r]==q) for q in range(1,26)]
    def unit(x): x=x.astype(np.float32)-mu; return x/np.sqrt((x**2).sum((1,2),keepdims=True))
    for q in range(25):
        a=by[q]
        if not len(a): continue
        A=unit(X[a]).reshape(len(a),-1)
        for ctrl,b in ((0,a),(1,by[(q+1)%25])):
            if not len(b): continue
            B=unit(X[b]); c0=A@B.reshape(len(b),-1).T; other=lot[r[a]][:,None]!=lot[r[b]][None]; pairs[ctrl]+=int(other.sum())//(1 if ctrl else 2)
            z=(c0>=.6)&other; same[ctrl]+=int(z.sum())//(1 if ctrl else 2)
            if not ctrl:  # does the rule catch a known repeat once one of its maps is really shifted?
                for u,v in list(zip(*np.nonzero(z)))[:20]:
                    x=move(X[b[v]][None].astype(np.float32),0); x=(x-mu)/np.sqrt(((x-mu)**2).sum()); y=move(x,4).reshape(-1); chk[0]+=1; chk[1]+=int(A[u]@y>=.6 and A[u]@y-A[u]@x.reshape(-1)>=.3)
            for m in range(15 if h==w else 11):
                if not ctrl and 4<=m<8: continue  # the opposite shift is the same pair seen from the other side
                cs=A@move(B,m).reshape(len(b),-1).T; i,j=np.nonzero((cs>=.6)&(cs-c0>=.3)&other)
                for u,v in zip(i,j):
                    if ctrl or m<4 or r[a[u]]<r[b[v]]: O.append((ctrl,m,r[a[u]],r[b[v]],cs[u,v],c0[u,v]))
O=np.array(O,float).reshape(-1,6); np.save(f"s8_hits_{part}.npy",O); print("part %d: %d products, %d wafers, pairs compared %d (control %d), hits real %d, control %d, %.0fs, peak RAM %.2f GB"%(part,len(big),seen,*pairs,(O[:,0]==0).sum(),(O[:,0]==1).sum(),time.time()-t0,peak()[0]))
print("   repeats in place: real %d, control %d; known repeats shifted on purpose: %d of %d caught"%(*same,chk[1],chk[0]))
for m in range(15): (O[:,1]==m).any() and print("   %-18s real %5d   control %5d"%(NAME[m],((O[:,1]==m)&(O[:,0]==0)).sum(),((O[:,1]==m)&(O[:,0]==1)).sum()))
