"""K7d (looking only). Product 52x59: single wafers with the longest runs of failures at step (2,-2), compared with the mirrored step (2,+2)."""
import sys, time
import numpy as np
sys.argv=["x","0","1"]; src=open("k7a.py",encoding="utf8").read().split("def auto(")[0]; exec(src); H,W,D=52,59,2393; y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
def runs(F,sg):
    """longest run of failed dies at step (2,2*sg) ending at each die, per wafer"""
    L=F.astype(np.uint8).copy()
    for i in range(2,H):
        if sg<0: L[:,i,:-2]=np.where(F[:,i,:-2],L[:,i-2,2:]+1,0)
        else: L[:,i,2:]=np.where(F[:,i,2:],L[:,i-2,:-2]+1,0)
    return L
r=np.flatnonzero((s==[H,W,D]).all(1)); M=load(r,H,W); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; n=F.sum((1,2)); A,B=runs(F,-1),runs(F,1); a,b=A.max((1,2)),B.max((1,2)); ok=n<=.15*D; print("wafers",len(r),"failing share <=15%:",ok.sum())
print("longest run      "+" ".join("%5d"%k for k in range(2,15))); print("step (2,-2)      "+" ".join("%5d"%((a==k)&ok).sum() for k in range(2,15))); print("mirror (2,+2)    "+" ".join("%5d"%((b==k)&ok).sum() for k in range(2,15)))
z=ok&(a>=6); print("wafers with a run of 6+:",z.sum(),"in lots",len(np.unique(lot[r[z]])),"| labels",np.unique(y[r[z]],return_counts=True)); nl,cl=np.unique(lot[r[z]],return_counts=True); o=np.argsort(-cl)[:25]; print("lots with most:",list(zip(nl[o].tolist(),cl[o].tolist())))
num=np.load("wm811k_waferno.npy"); show=[]
for L in nl[o][[0,3,8]]: q=np.flatnonzero((lot[r]==L)&ok); show.append(q[np.argmax(a[q])])
for q in show:
    print("\nlot",lot[r[q]],"wafer",num[r[q]],"label",y[r[q]],"failing",n[q],"longest run",a[q])
    for i in range(H): print("".join(" " if not die[i,j] else "#" if F[q,i,j] else "." for j in range(W)))
np.savez("k7d.npz",r=r,a=a,b=b,n=n); print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
