"""S10. All wafers recorded in more than one lot: same product, same wafer number, excess maps alike (correlation >= .5). Keeps counts so that 'the later map only adds failures' can be checked. usage: s10_pairs.py <part> <parts>"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="2"
import numpy as np
from peakmem import cap, peak
cap(1.2); part,parts=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); P="F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy"
s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); num=np.load("wm811k_waferno.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p,c=np.unique(s,axis=0,return_inverse=True,return_counts=True); p=p.reshape(-1); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8)
big=np.flatnonzero((c>=50)&(up[:,0]<=96)&(up[:,1]<=96)&(up[:,2]>=100)); big=big[np.argsort(-c[big])][part::parts]; O=[]; seen=0
for g in big:
    r=np.flatnonzero((p==g)&(f>0)&(f<.6))
    if len(r)<2: continue
    h,w,n=up[g]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); M=np.load(P,mmap_mode="r"); X=np.empty((len(r),h*w),bool)
    for a in range(0,len(r),2000): X[a:a+2000]=(V[np.asarray(M[r[a:a+2000]])].reshape(-1,96,96)[:,ri][:,:,ci]==2).reshape(-1,h*w)
    del M; mu=X.mean(0,dtype=np.float32); k=X.sum(1)>=8; r,X=r[k],X[k]; seen+=len(r)
    for q in range(1,26):
        a=np.flatnonzero(num[r]==q)
        if len(a)<2: continue
        Y=X[a].astype(np.float32); C=Y@Y.T; m=Y.sum(1); Y-=mu; Y/=np.sqrt((Y**2).sum(1,keepdims=True)); G=Y@Y.T; i,j=np.nonzero(np.triu(G>=.5,1)); z=lot[r[a[i]]]!=lot[r[a[j]]]; i,j=i[z],j[z]; O.append(np.c_[r[a[i]],r[a[j]],m[i],m[j],C[i,j],G[i,j],np.full(len(i),g)])
O=np.concatenate(O); np.save(f"s10_{part}.npy",O); print("part %d: %d products, %d wafers, pairs %d, %.0fs, peak RAM %.2f GB"%(part,len(big),seen,len(O),time.time()-t0,peak()[0]))
