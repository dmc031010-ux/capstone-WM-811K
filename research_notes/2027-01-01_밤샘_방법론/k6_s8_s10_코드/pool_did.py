"""Natural experiment: is the gain from unlabelled data larger on Val wafers whose product was in the pool? soft_kd's pool (first 100k) has no wafer of the product for half of Val; R1 (other pool) is the placebo."""
import numpy as np
from peakmem import peak
z=np.load("pool_cover.npz"); va,cov=z["va"],z["cov"]; y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")[va]; s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[va]; _,p=np.unique(s,axis=0,return_inverse=True); p=p.reshape(-1); A={(n,k):np.load(f"val_{n}_s{k}.npy").argmax(1) for n in ("kd","b0","r1","no") for k in (0,1,2)}
def f1(y,q,w=None):
    w=np.ones(len(y)) if w is None else w; t=np.bincount(y,w,9); g=np.bincount(q,w,9); h=np.bincount(y[y==q],w[y==q],9); ok=t>0; return (2*h/np.maximum(t+g,1e-9))[ok].mean()
IN=cov[:,1]>0; print("Val %d wafers: product present in soft_kd's pool %d, absent %d; defects %d / %d"%(len(y),IN.sum(),(~IN).sum(),(y[IN]<8).sum(),(y[~IN]<8).sum())); print("classes present:",np.bincount(y[IN],minlength=9),"absent:",np.bincount(y[~IN],minlength=9))
def did(w,a,b,k):
    g=[f1(y[m],A[a,k][m],w[m])-f1(y[m],A[b,k][m],w[m]) for m in (IN,~IN)]; return g[0],g[1],g[0]-g[1]
one=np.ones(len(y)); T={}
for a,b,n in (("kd","b0","soft_kd - teacher"),("r1","no","R1 - from scratch (placebo)")):
    r=np.array([did(one,a,b,k) for k in (0,1,2)])*100; T[a]=r; print("%-28s present %s mean %+.2f | absent %s mean %+.2f | difference %s mean %+.2f"%(n,np.round(r[:,0],2),r[:,0].mean(),np.round(r[:,1],2),r[:,1].mean(),np.round(r[:,2],2),r[:,2].mean()))
d=T["kd"][:,2]-T["r1"][:,2]; print("difference of differences (soft_kd minus placebo): %s mean %+.2f"%(np.round(d,2),d.mean()))
rng=np.random.default_rng(0); B=[]
for _ in range(400):
    c=np.bincount(rng.integers(0,p.max()+1,p.max()+1),minlength=p.max()+1)[p].astype(float); B.append([np.mean([did(c,"kd","b0",k)[2] for k in (0,1,2)]),np.mean([did(c,"r1","no",k)[2] for k in (0,1,2)])])
B=100*np.array(B); print("products redrawn, 95%% range: soft_kd difference %s, placebo %s, soft_kd minus placebo %s"%tuple(np.round(np.quantile(v,[.025,.975]),2) for v in (B[:,0],B[:,1],B[:,0]-B[:,1])))
q=np.argsort(np.argsort(cov[:,0]))*3//len(y)
for g in range(3): m=q==g; print("R1's own pool, same-product wafers %5d-%5d: R1 - from scratch %s"%(cov[m,0].min(),cov[m,0].max(),np.round([100*(f1(y[m],A["r1",k][m])-f1(y[m],A["no",k][m])) for k in (0,1,2)],2)))
ok=d.mean(); r=T["kd"][:,2]; print("VERDICT","as predicted" if r.mean()>=.5 and (r>0).all() and ok>0 else "not as predicted","| peak",peak())
