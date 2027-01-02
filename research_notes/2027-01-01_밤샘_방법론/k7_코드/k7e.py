"""K7e (looking only). Product 52x59: where do the full groups of 8 start, how many per wafer, in which wafers of the lot, and how are they labelled?"""
import sys, time
import numpy as np
src=open("k7d.py",encoding="utf8").read().split("r=np.flatnonzero")[0]; exec(src); num=np.load("wm811k_waferno.npy")
r=np.flatnonzero((s==[H,W,D]).all(1)); M=load(r,H,W); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; n=F.sum((1,2)); A=runs(F,-1); e=np.argwhere(A==8); ext=np.zeros(len(e),bool)
for t,(q,i,j) in enumerate(e): ext[t]=i+2<H and j-2>=0 and F[q,i+2,j-2]
e=e[~ext]; st=np.c_[e[:,0],e[:,1]-14,e[:,2]+14]; print("groups of exactly 8:",len(st),"in",len(np.unique(st[:,0])),"wafers; per wafer",np.bincount(np.bincount(st[:,0]))[:8])
C=np.zeros((H,W),int); np.add.at(C,(st[:,1],st[:,2]),1); print("start positions used",(C>0).sum(),"| top",[(int(i//W),int(i%W),int(C.reshape(-1)[i])) for i in np.argsort(-C.reshape(-1))[:20]]); print("map of the starts (log2 of the count)")
for i in range(0,H-13): print("%2d "%i+"".join(" " if not die[i,j] else "." if C[i,j]==0 else "%x"%int(np.log2(C[i,j])) for j in range(W)))
has=np.zeros(len(r),bool); has[st[:,0]]=True; lab=y[r]; N=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
print("share of wafers with a group of 8, by label:"); [print("   %-10s %5d wafers, %.1f%%"%(N[c] if c>=0 else "unlabelled",(lab==c).sum(),100*has[lab==c].mean())) for c in range(-1,9) if (lab==c).any()]
w=num[r]; print("share by wafer number in the lot:"," ".join("%d:%.0f%%"%(k,100*has[w==k].mean()) for k in range(1,26))); L=lot[r]; ul,li=np.unique(L,return_inverse=True); sh=np.bincount(li,has)/np.bincount(li); cn=np.bincount(li); big=cn>=10; print("lots with 10+ wafers",big.sum(),"share of wafers with a group: quantiles",np.round(np.quantile(sh[big],[0,.1,.25,.5,.75,.9,1]),2))
T=np.quantile(ul,np.linspace(0,1,11)); print("share over time (lot number tenths):"," ".join("%.0f%%"%(100*has[(L>=T[k])&(L<=T[k+1])].mean()) for k in range(10)))
np.savez("k7e.npz",st=st,r=r,has=has); print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
