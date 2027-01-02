"""Chance twins: same wafer, same number of dead dies, places redrawn. uni = anywhere, rad = by the usual radius profile. Writes x1_maps.npz (packed cells)."""
import os,time; os.environ["OMP_NUM_THREADS"]="2"
import numpy as np, torch, sys
sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.data import unpack2bit
from peakmem import cap,peak
cap(3.0); t0=time.time(); C="F:/umm_export/umm_models/wafer_cache/"; iu=np.load("v1_r1_s0.npz")["Ui"]; assert all((np.load(f"v1_r1_s{s}.npz")["Ui"]==iu).all() for s in(1,2))
P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r")[iu]; HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")[iu]; p=np.arange(96)*2+1; g=np.random.default_rng(0)
def cells(k):
    h,w=int(HW[k,0]),int(HW[k,1]); H,W=min(h,96),min(w,96); m=unpack2bit(torch.from_numpy(P[k:k+1].copy()))[0,0].numpy().astype("u1")
    ci=((2*np.arange(H)+1)*96)//(2*H); cj=((2*np.arange(W)+1)*96)//(2*W); return m,m[np.ix_(ci,cj)],(p*H)//192,(p*W)//192
def radius(c): H,W=c.shape; y=(np.arange(H)+.5)/H*2-1; x=(np.arange(W)+.5)/W*2-1; return np.minimum((np.hypot(y[:,None],x[None])*10).astype(int),10)
prof=[]; bad=0
for k in range(3000):
    m,c,a,b=cells(k); bad+=(c[np.ix_(a,b)]!=m).mean()>.001; r=radius(c); ok=c>0; f=c==2
    q=f.sum()/ok.sum()
    if 0<q<.3: prof.append((np.bincount(r[f],minlength=11)/np.maximum(np.bincount(r[ok],minlength=11),1))/q)
prof=np.array(prof); lw=np.log(np.sort(prof,0)[len(prof)//4:3*len(prof)//4].mean(0)+.05); print("redraw mismatch wafers",bad,"/3000 | radius profile",np.exp(lw).round(2),flush=True)
O={"uni":np.zeros_like(P),"rad":np.zeros_like(P)}; sh=np.array([0,2,4,6],"u1")
for k in range(len(P)):
    m,c,a,b=cells(k); ok=np.flatnonzero(c.ravel()>0); n=int((c==2).sum()); r=radius(c).ravel()[ok]
    for nm in O:
        z=np.ones(c.size,"u1")*0; z[ok]=1
        if n: z[ok[np.argpartition(-((lw[r] if nm=="rad" else 0)+g.gumbel(size=len(ok))),n-1)[:n]]]=2
        assert (z==2).sum()==n; q=z.reshape(c.shape)[np.ix_(a,b)].reshape(96,24,4); O[nm][k]=(q<<sh).sum(-1).astype("u1")
np.savez("x1_maps.npz",**O); print("%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
