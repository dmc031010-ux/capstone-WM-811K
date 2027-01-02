"""Which orders of the 25 wafers leave a mark on the maps? The same exact shuffle test for several patterns of wafer numbers, on whole maps and on the failing share alone."""
import numpy as np, time
from peakmem import cap, peak
cap(1.2); t0=time.time()
z=np.load("gram48.npz"); C,f=z["C"],z["f"]; ok=np.isfinite(C[:,0,0]); C,f=C[ok],f[ok]; N=len(C); f=f-f.mean(1,keepdims=True); s=np.arange(25); R=200; rng=np.random.default_rng(0)
def shuffles(strata):
    out=[s]; 
    for _ in range(R): p=s.copy(); [p.__setitem__(np.flatnonzero(strata==g),rng.permutation(np.flatnonzero(strata==g))) for g in np.unique(strata)]; out.append(p)
    return np.array(out)
def test(H,strata):
    """H: 25 x g contrast matrix (statistic = sum over columns of |H' y|^2). p-values on maps and on the failing share."""
    A=H[shuffles(strata)]; K=np.einsum("rig,rjg->rij",A,A).astype(np.float32).reshape(R+1,625); pm=np.empty(N); py=np.empty(N)
    for a in range(0,N,2000): t=C[a:a+2000].reshape(-1,625)@K.T; u=np.einsum("ni,nj->nij",f[a:a+2000],f[a:a+2000]).reshape(-1,625)@K.T; pm[a:a+2000]=(1+(t[:,1:]>=t[:,:1]-1e-6).sum(1))/(R+1); py[a:a+2000]=(1+(u[:,1:]>=u[:,:1]*(1-1e-6)).sum(1))/(R+1)
    return pm,py
def groups(g): u=np.unique(g); H=np.stack([(g==k)/np.sqrt((g==k).sum()) for k in u],1); return H
none=np.zeros(25,int); par=s%2; tests={"odd / even":(groups(s%2),none),"every third":(groups(s%3),none),"every fourth, inside odd and even":(groups(s%4),par),"every fifth":(groups(s%5),none),"every sixth, inside odd and even":(groups(s%6),par),"first 12 / last 13":(groups((s>=12).astype(int)),none),"steady drift":(((s-12)/np.sqrt(((s-12)**2).sum()))[:,None],none),"blocks of 5 in a row":(groups(s//5),none),"drift, inside odd and even":(((s-12)/np.sqrt(((s-12)**2).sum()))[:,None],par)}
res={}
print("%d lots with all 25 wafers; share of lots with p <= 0.01 (chance 1%%)\n%-36s %8s %14s"%(N,"pattern of wafer numbers","maps","failing share"))
for k,(H,st) in tests.items(): pm,py=test(H,st); res[k]=pm; print("%-36s %7.1f%% %13.1f%%"%(k,100*(pm<=.01).mean(),100*(py<=.01).mean()),flush=True)
a=res["odd / even"]<=.01; b=res["steady drift"]<=.01; print("odd/even only %.1f%%, drift only %.1f%%, both %.1f%% (if unrelated %.1f%%)"%(100*(a&~b).mean(),100*(b&~a).mean(),100*(a&b).mean(),100*a.mean()*b.mean())); anyp=np.min([res[k] for k in res],0); print("any of the %d patterns at p <= 0.01/%d: %.1f%%"%(len(res),len(res),100*(anyp<=.01/len(res)+1e-9).mean()), "(smallest possible p is %.4f)"%(1/(R+1)))
near=np.array([[C[:,i,j].mean() for j in range(25)] for i in range(25)]); d=np.abs(s[:,None]-s[None]); print("mean likeness by distance in wafer number:",{k:round(float(near[d==k].mean()),4) for k in range(1,13)}); e=np.array([near[i,i+1] for i in range(24)]); print("neighbours (1,2),(3,4).. %.4f  against (2,3),(4,5).. %.4f"%(e[0::2].mean(),e[1::2].mean())); print("likeness of each wafer to the rest of its lot:",np.round((near.sum(1)-1)/24,4).tolist())
np.savez("atlas.npz",**{k.replace(" ","_").replace("/","-").replace(",",""):v for k,v in res.items()}); print("peak RAM %.2f GB, %.0fs"%(peak()[0],time.time()-t0))
