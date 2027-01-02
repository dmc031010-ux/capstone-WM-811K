"""Pools of 100k unlabelled wafers for the pool test (no maps needed).
H: training wafers whose label is hidden.  M: truly unlabelled wafers, filled cell by cell (product x failing-share quarter of the 5% labelled) until 100k.
R: random truly unlabelled.  Wafers that are re-measured twins of a Val/Test wafer are left out everywhere."""
import sys
import numpy as np
from peakmem import cap, peak
cap(0.9); C="F:/umm_export/umm_models/wafer_cache/"; N=100000
y=np.load(C+"wm811k_labels.npy"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); up,p=np.unique(s,axis=0,return_inverse=True); p=p.reshape(-1); K=len(up)
rng=np.random.default_rng(0); tr,ev=[],[]
for c in range(9):
    i=rng.permutation(np.nonzero(y==c)[0]); a=int(round(.8*len(i))); tr.append(i[:a]); ev.append(i[a:])
tr,ev=np.concatenate(tr),np.concatenate(ev); va=ev  # Val+Test together: only used to remove twins and to report the mix
tw=np.load("C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/r2_claude_lot/pairs.npy"); isev=np.zeros(len(y),bool); isev[ev]=True; bad=np.zeros(len(y),bool); bad[tw[isev[tw[:,0]],1]]=True; bad[tw[isev[tw[:,1]],0]]=True; print("twins of Val/Test: %d wafers, of which unlabelled %d, training %d"%(bad.sum(),(bad&(y<0)).sum(),bad[tr].sum()))
U=np.flatnonzero((y<0)&~bad); mix=lambda i:np.bincount(p[i],minlength=K)/len(i); vm=mix(va); ks=lambda a,b:np.abs(np.searchsorted(np.sort(a),g:=np.unique(np.r_[a,b]),side="right")/len(a)-np.searchsorted(np.sort(b),g,side="right")/len(b)).max(); out={}
def show(n,i): m=mix(i); print("  %-3s %6d wafers, %4d products, product mix same as Val/Test %.3f, KS die count %.3f, KS failing share %.3f, none of the product for %.1f%% of Val/Test"%(n,len(i),(m>0).sum(),np.minimum(m,vm).sum(),ks(s[i,2],s[va,2]),ks(f[i],f[va]),100*(m[p[va]]==0).mean()))
for seed in (0,1,2):
    r=np.random.default_rng(seed); lab=[]
    for c in range(9): i=r.permutation(tr[y[tr]==c]); lab.append(i[:max(1,int(round(.05*len(i))))])
    lab=np.concatenate(lab); hid=np.setdiff1d(tr,lab); hid=hid[~bad[hid]]; g=np.random.default_rng(1000+seed); H=np.sort(g.choice(hid,N,replace=False)); R=np.sort(g.choice(U,N,replace=False))
    q=np.quantile(f[lab],[.25,.5,.75]); lo=f[lab].min(); cell=lambda i:p[i]*4+np.searchsorted(q,f[i]); ok=U[f[U]>=lo]; want=np.bincount(cell(lab),minlength=4*K)/len(lab); cu=cell(ok); have=np.bincount(cu,minlength=4*K); a,b=0.,1e9
    for _ in range(80): t=(a+b)/2; a,b=(t,b) if np.minimum(have,t*want).sum()<N else (a,t)
    take=np.minimum(have,np.floor(b*want).astype(int)); o=g.permutation(len(ok)); so=o[np.argsort(cu[o],kind="stable")]; cs=cu[so]; rank=np.arange(len(cs))-np.searchsorted(cs,cs); M=np.sort(ok[so[rank<take[cs]]]); print("seed %d: labelled %d, hidden %d, cells wanted %d, share of the labelled mix whose cell runs out %.2f (level %.0f)"%(seed,len(lab),len(hid),(want>0).sum(),want[(have<b*want)&(want>0)].sum(),b))
    for n,i in (("H",H),("M",M),("R",R),("F",np.flatnonzero(y<0)[:N])): show(n,i); assert len(np.unique(i))==len(i) and not isev[i].any() and not np.isin(i,lab).any(); out[f"{n}{seed}"]=i
np.savez("pools.npz",**out); print("peak",peak())
