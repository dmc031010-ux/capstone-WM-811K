"""S10 gate 1. Can the dies that will fail in the next test step be told from the current map, and is there more to learn than counting failing neighbours?"""
import os, sys, time
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
import numpy as np
from scipy import ndimage as nd
from scipy.stats import rankdata
from peakmem import cap, peak
cap(1.3); t0=time.time(); rng=np.random.default_rng(0); P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r")
s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p=np.unique(s,axis=0,return_inverse=True); p=p.reshape(-1); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8)
O=np.concatenate([np.load(f"s10_{i}.npy") for i in range(12)]); a,b=O[:,0].astype(int),O[:,1].astype(int); gap=lot[b]-lot[a]; k=(O[:,4]/O[:,2]>=.98)&(gap>0); O,a,b,gap=O[k],a[k],b[k],gap[k]; o=np.lexsort((gap,a)); O,a,b=O[o],a[o],b[o]; u=np.r_[True,a[1:]!=a[:-1]]; O,a,b=O[u],a[u],b[u]; nw=O[:,3]-O[:,4]; k=(nw>=1)&(f[b]<.5); a,b,nw=a[k],b[k],nw[k]; print("next-step pairs %d, products %d, new failures %d"%(len(a),len(np.unique(p[a])),nw.sum()))
NAME=["neighbours 3x3","neighbours 5x5","blur 1","blur 2","blur 4","line of 7","product's usual","lot mates","radius","die neighbours","wafer fail share"]; X=[];Y=[];W=[];G=[]; wid=0; S={}
for g in np.unique(p[a]):
    i=np.flatnonzero(p[a]==g)
    if len(i)<60: continue
    i=np.sort(rng.choice(i,min(250,len(i)),replace=False)); h,w,n=up[g]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); g2=lambda r:V[np.asarray(P[r])].reshape(-1,96,96)[:,ri][:,:,ci]
    r=np.flatnonzero((p==g)&(f>0)&(f<.6)); r=r if len(r)<=12000 else np.sort(np.r_[rng.choice(r,12000,replace=False)]); L,l=np.unique(lot[r],return_inverse=True); SM=np.zeros((len(L),h*w),np.float32); m=np.bincount(l).astype(np.float32); mask=np.zeros(h*w,bool)
    for q in range(0,len(r),2000): z=g2(r[q:q+2000]).reshape(-1,h*w); mask|=(z>0).any(0); np.add.at(SM,l[q:q+2000],(z==2).astype(np.float32))
    D=mask.reshape(h,w).astype(np.float32); T=SM.sum(0); yy,xx=np.mgrid[:h,:w]; rad=np.hypot((yy+.5)/h-.5,(xx+.5)/w-.5)*2; nbd=nd.uniform_filter(D,3,mode="constant")*9-1; fl=[lambda x:nd.uniform_filter(x,3,mode="constant")*9-x,lambda x:nd.uniform_filter(x,5,mode="constant")*25-x]+[(lambda x,q=q:nd.gaussian_filter(x,q,mode="constant")) for q in (1,2,4)]; dn=[np.maximum(z(D),1e-3) for z in fl]; E=np.eye(7,dtype=np.float32); KS=[np.ones((1,7),np.float32),np.ones((7,1),np.float32),E,E[::-1]]; kd=[np.maximum(nd.convolve(D,q,mode="constant")-D,1) for q in KS]
    for c in range(0,len(i),50):
        A,B=g2(a[i[c:c+50]]),g2(b[i[c:c+50]])
        for j,(x,y) in enumerate(zip(A,B)):
            q=a[i[c+j]]; F=(x==2).astype(np.float32); al=(x==1); new=(y==2)&al
            if not new.any(): continue
            near=(L>=lot[q]-5)&(L<=lot[q]+5); mu=(T-SM[near].sum(0)+.5)/(m.sum()-m[near].sum()+1); own=np.flatnonzero(lot[max(0,q-30):q+30]==lot[q])+max(0,q-30); own=own[(own!=q)&(p[own]==g)]; sb=(g2(own)==2).mean(0) if len(own) else mu.reshape(h,w)
            ft=[z(F)/d for z,d in zip(fl,dn)]+[np.max([(nd.convolve(F,z,mode="constant")-F)/d for z,d in zip(KS,kd)],0),mu.reshape(h,w),sb,rad,nbd,np.full((h,w),F.sum()/D.sum())]; Z=np.stack([z[al] for z in ft],1).astype(np.float32); t=new[al]
            if len(t)>900: z=np.r_[np.flatnonzero(t),rng.choice(np.flatnonzero(~t),900-min(t.sum(),450),replace=False)] if t.sum()<450 else np.arange(len(t)); Z,t=Z[z],t[z]
            X.append(Z); Y.append(t); W.append(np.full(len(t),wid)); G.append(g); wid+=1
ln=np.array([len(z) for z in Y]); X=np.concatenate(X); Y=np.concatenate(Y); W=np.concatenate(W); G=np.array(G); st=np.r_[0,np.cumsum(ln)]; print("wafers %d, products %d, rows %d, %.0fs, peak RAM %.2f GB"%(wid,len(np.unique(G)),len(Y),time.time()-t0,peak()[0]),flush=True)
def wauc(z):
    out=np.zeros(wid)
    for i in range(wid): q,t=z[st[i]:st[i+1]],Y[st[i]:st[i+1]]; n1=t.sum(); n0=len(t)-n1; out[i]=(rankdata(q)[t].sum()-n1*(n1+1)/2)/(n1*n0) if n0 else np.nan
    return out
ug=np.unique(G); pm=lambda v,k=None:np.mean([np.nanmean(v[G==g]) for g in (ug if k is None else k)]); R={n:wauc(X[:,j]*(-1 if n=="die neighbours" else 1)) for j,n in enumerate(NAME[:-1])}; [print("  %-18s AUC %.3f"%(n,pm(v))) for n,v in R.items()]
from sklearn.ensemble import HistGradientBoostingClassifier as H
fold=rng.permutation(len(ug))%3; z=np.zeros(len(Y),np.float32); pos=np.flatnonzero(Y); FG=fold[np.searchsorted(ug,G)][W]
for q in range(3):
    tr=FG!=q; neg=np.flatnonzero(tr&~Y); ps=np.flatnonzero(tr&Y); k=np.r_[ps,rng.choice(neg,min(len(neg),8*len(ps)),replace=False)]; sw=1/np.bincount(G[W[k]])[G[W[k]]]; md=H(max_iter=200,learning_rate=.06,max_leaf_nodes=31,min_samples_leaf=200,random_state=0).fit(X[k],Y[k],sample_weight=sw/sw.mean()); z[~tr]=md.predict_proba(X[~tr])[:,1]
M=wauc(z); best=max(R,key=lambda n:pm(R[n])); d=[pm(M,ug[fold==q])-pm(R[best],ug[fold==q]) for q in range(3)]; Y0=Y.copy()
for i in range(wid): Y[st[i]:st[i+1]]=rng.permutation(Y[st[i]:st[i+1]])
ct=pm(wauc(z)); print("best simple: %s %.3f; tree on unseen products %.3f; gain by fold %s, mean %+.3f; shuffled control %.3f"%(best,pm(R[best]),pm(M),np.round(d,3),np.mean(d),ct)); print("GATE 1",("PASS" if pm(R[best])>=.6 and np.mean(d)>=.03 and min(d)>0 and .49<=ct<=.51 else "FAIL"),"| %.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0])); [print("    product %s: %d wafers, best simple %.3f, tree %.3f"%(up[g].tolist(),(G==g).sum(),np.nanmean(R[best][G==g]),np.nanmean(M[G==g]))) for g in ug]
