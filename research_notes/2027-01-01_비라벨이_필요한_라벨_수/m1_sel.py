"""hidden train wafers (all defects + 12k none) and next-step pairs that involve a hidden labelled wafer. Val/Test never touched."""
import numpy as np, glob
L=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); z=np.load("pool_cover.npz")
import sys; sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.data import WM811K
d=WM811K.__new__(WM811K); d.labels=L; d.train,d.val,d.test=d._split(0); used=np.concatenate([d.labeled_subset(.05,s) for s in range(3)]); hid=np.setdiff1d(d.train,used); bad=np.concatenate([d.val,d.test])
P=np.concatenate([np.load(f) for f in glob.glob("s10_[0-9]*.npy")]); a,b=P[:,0].astype(int),P[:,1].astype(int); sw=lot[a]>lot[b]; a2=np.where(sw,b,a); b2=np.where(sw,a,b); m1=np.where(sw,P[:,3],P[:,2]); m2=np.where(sw,P[:,2],P[:,3]); k=(P[:,4]>=.98*m1)&(m2>m1)&~np.isin(a2,bad)&~np.isin(b2,bad); pr=np.c_[a2,b2,m1,m2][k].astype(int); print("growing pairs (no val/test)",len(pr))
ha,hb=np.isin(pr[:,0],hid),np.isin(pr[:,1],hid); print("first labelled&hidden",ha.sum(),"second",hb.sum(),"both",(ha&hb).sum(),"| first unlabelled, second in any train label",((L[pr[:,0]]<0)&(L[pr[:,1]]>=0)).sum(),"first labelled second unlabelled",((L[pr[:,0]]>=0)&(L[pr[:,1]]<0)).sum())
g=pr[:,3]/pr[:,2]; print("growth quantiles",np.quantile(g,[.1,.5,.9,.99]).round(2),"pairs growing >=1.5x",(g>=1.5).sum(),">=2x",(g>=2).sum())
both=ha&hb; la,lb=L[pr[both,0]],L[pr[both,1]]; print("both labelled: same name %.3f"%(la==lb).mean(), "growth>=1.3 same %.3f n=%d"%((la==lb)[g[both]>=1.3].mean(),(g[both]>=1.3).sum()))
pr=pr[ha|hb]; rng=np.random.default_rng(0); no=hid[L[hid]==8]; s=np.concatenate([hid[L[hid]!=8],rng.choice(no,12000,replace=False)]); u=np.unique(np.concatenate([s,pr[:,0],pr[:,1]])); np.savez("m1_sel.npz",u=u,s=s,pr=pr); print("to infer",len(u),"strata sample",len(s),"pairs",len(pr), np.bincount(L[s]))
