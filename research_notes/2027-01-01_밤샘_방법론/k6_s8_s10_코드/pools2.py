"""Which wafers did each earlier use of unlabelled data really see, and how far are they from the Val wafers? (no maps)"""
import sys
import numpy as np
from peakmem import cap, peak
cap(0.8); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
C="F:/umm_export/umm_models/wafer_cache/"; y=np.load(C+"wm811k_labels.npy"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p=np.unique(s,axis=0,return_inverse=True); p=p.reshape(-1); K=len(up)
rng=np.random.default_rng(0); tr,va,te=[],[],[]
for c in range(9):
    i=rng.permutation(np.nonzero(y==c)[0]); a=int(round(.8*len(i))); b=int(round(.1*len(i))); tr.append(i[:a]); va.append(i[a:a+b]); te.append(i[a+b:])
tr,va,te=map(np.concatenate,(tr,va,te)); U=np.flatnonzero(y<0); rng=np.random.default_rng(0); lab=[]
for c in range(9):
    i=rng.permutation(tr[y[tr]==c]); lab.append(i[:max(1,int(round(.05*len(i))))])
lab=np.concatenate(lab); hid=np.setdiff1d(tr,lab); print("train %d val %d test %d, labelled 5%% %d, hidden %d, unlabelled %d"%tuple(map(len,(tr,va,te,lab,hid,U))))
pools={"random 100k, seed 0 (R1)":np.load(C+"ver3/ssl_subset_random.npy"),"random 100k, seed 1 (R1)":np.load(C+"ver3/runs/resnet18/p0.05/seed1/ssl_subset_random.npy"),"random 100k, seed 2 (R1)":np.load(C+"ver3/runs/resnet18/p0.05/seed2/ssl_subset_random.npy"),"first 100k (soft_kd)":U[:100000],"hidden training wafers":hid,"5% labelled":lab,"Test":te}
mix=lambda i:np.bincount(p[i],minlength=K)/len(i); vm=mix(va); vd=mix(va[y[va]<8]); ks=lambda a,b:np.abs(np.searchsorted(np.sort(a),g:=np.unique(np.r_[a,b]),side="right")/len(a)-np.searchsorted(np.sort(b),g,side="right")/len(b)).max()
print("%-26s %7s %9s %9s %9s %9s %9s %9s %9s"%("pool","wafers","products","mix~Val","mix~defV","KS dies","KS fail","fail<.5%","dies>2000"))
for n,i in pools.items(): m=mix(i); print("%-26s %7d %9d %9.3f %9.3f %9.3f %9.3f %9.3f %9.3f"%(n,len(i),(m>0).sum(),np.minimum(m,vm).sum(),np.minimum(m,vd).sum(),ks(s[i,2],s[va,2]),ks(f[i],f[va]),(f[i]<.005).mean(),(s[i,2]>2000).mean()))
print("Val itself: fail<.5%% %.3f, dies>2000 %.3f, products %d"%((f[va]<.005).mean(),(s[va,2]>2000).mean(),(vm>0).sum()))
r0=pools["random 100k, seed 0 (R1)"]; c0=np.bincount(p[r0],minlength=K)[p[va]]; c1=np.bincount(p[U[:100000]],minlength=K)[p[va]]; ch=np.bincount(p[hid],minlength=K)[p[va]]; print("same-product wafers in the pool for a Val wafer, 10/25/50/75/90%%: random %s, first %s, hidden %s"%tuple(np.quantile(c,[.1,.25,.5,.75,.9]).astype(int).tolist() for c in (c0,c1,ch))); print("Val wafers with none of their product in the pool: random %.1f%%, first %.1f%%, hidden %.1f%%"%tuple(100*(c==0).mean() for c in (c0,c1,ch)))
np.savez("pool_cover.npz",va=va,te=te,lab=lab,hid=hid,cov=np.c_[c0,c1,ch]); print("peak",peak())
