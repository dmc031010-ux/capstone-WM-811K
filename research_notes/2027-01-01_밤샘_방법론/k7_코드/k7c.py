"""K7c (looking only). Product 52x59: which dies share a touchdown? Correlation of each die with the die at (+2,-2), drawn as a map."""
import sys, time
import numpy as np
sys.argv=["x","0","1"]; src=open("k7a.py",encoding="utf8").read().split("def auto(")[0]; exec(src); H,W,D=52,59,2393
r=np.flatnonzero((s==[H,W,D]).all(1)); r=np.sort(rng.choice(r,8000,replace=False)); M=load(r,H,W); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; n=F.sum((1,2)); q=(n>=3)&(n<=.3*D); F=F[q]; r=r[q]; l=lot[r]; print("wafers",len(F),"lots",len(np.unique(l)),"lot range",l.min(),l.max()); R,ok=resid(F,die)
K=np.full((H,W),np.nan)
for i in range(H-2):
    for j in range(2,W):
        if ok[i,j] and ok[i+2,j-2]: K[i,j]=(R[:,i,j]*R[:,i+2,j-2]).mean()
v=K[~np.isnan(K)]; print("pairs",len(v),"quantiles",np.round(np.quantile(v,[.01,.1,.25,.5,.75,.9,.99]),3)); hi=K>.06
for i in range(H): print("%2d "%i+"".join(" " if not die[i,j] else "." if np.isnan(K[i,j]) or not hi[i,j] else "#" for j in range(W)))
np.savez("k7c.npz",K=K,die=die,r=r); print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
