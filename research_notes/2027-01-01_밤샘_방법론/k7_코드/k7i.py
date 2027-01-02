"""K7 gate C, second half: in products without a test layout, wafers labelled Scratch. Dies next to a straight run of 5+ failures against the same places in lot mates."""
import sys, time
import numpy as np
sys.argv=["x","0","1"]; src=open("k7g.py",encoding="utf8").read().split("for h,w,d,n0,k in big[part::parts]:")[0].replace("p[3]>=300","p[3]>=30"); exec(src); y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); R=[x for i in range(3) for x in np.load(f"k7g_{i}.npy",allow_pickle=True)]; bad={x[0]*10**8+x[1]*10**5+x[2] for x in R if x[5] is not None and x[5][9]}; L=np.asarray(lot); S=np.flatnonzero((y==6)&~np.isin(key,list(bad))); order=np.argsort(L,kind="stable"); Ls=L[order]; rows=[]
ok={p[4] for p in big}
for l in np.unique(L[S]):
    r=order[np.searchsorted(Ls,l):np.searchsorted(Ls,l,side="right")]; k=key[S[L[S]==l][0]]; r=r[key[r]==k]
    if k not in ok or len(r)<6: continue
    h,w=int(k//10**8),int(k//10**5%1000); M=load(r,h,w); die=(M>0).mean(0)>.5; F=(M==2)&die; e=np.flatnonzero(y[r]==6); mem=np.zeros_like(F)
    for a,b in ((1,0),(0,1),(1,1),(1,-1)):
        E=ends(F,a,b); E[y[r]!=6]=0
        for q,i,j in np.argwhere(E>=5):
            for t in range(E[q,i,j]): mem[q,i-a*t,j-b*t]=True
    has=mem.any((1,2)); c=np.flatnonzero((y[r]!=6))
    if not has.any() or len(c)<3: continue
    nb=np.zeros_like(F)
    for da in (-1,0,1):
        for db in (-1,0,1):
            if da or db: nb[:,max(0,da):h+min(0,da),max(0,db):w+min(0,db)]|=mem[:,max(0,-da):h+min(0,-da),max(0,-db):w+min(0,-db)]
    nb&=die[None]&~mem; base=F[c].mean(0); N=nb[has]; rows.append((l,has.sum(),(F[has]&N).sum(),(N*base[None]).sum(),N.sum()))
rows=np.array(rows,float); rg=np.random.default_rng(0); f=lambda x:x[:,2].sum()/x[:,3].sum(); b=[f(rows[rg.integers(0,len(rows),len(rows))]) for _ in range(3000)]; print("Scratch-labelled wafers with a run of 5+ in products without a layout: %d wafers, %d lots; dies next to the run failing %d, expected %.0f, ratio %.2f (%.2f to %.2f)"%(rows[:,1].sum(),len(rows),rows[:,2].sum(),rows[:,3].sum(),f(rows),*np.quantile(b,[.025,.975]))); print("GATE C comparison","holds (2 or more)" if f(rows)>=2 else "does not hold"); print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
