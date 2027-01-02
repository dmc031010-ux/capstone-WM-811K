"""K4 search and check. Search uses slots 0-11 only (half A); every check uses slots 12-24 (half B), which the search never saw. (CPU, memory capped)

Search: inside one product, among lots whose half A looks split (shuffle p <= 0.05), grow groups of lots whose odd-minus-even maps agree up to sign.
        A lot belongs when |its map . signed mean of the other members| > tau. tau is set per product so that the same search on 20 randomly turned copies (here 100, none may give a group)
        (every map turned by its own random angle, so shared positions are destroyed) finds a group in at most 1 of them.
Check 1: replication. Fingerprint v = signed mean of the OTHER lots (half A). In half B of the lot: does the odd-minus-even difference along v have the sign found in half A? Guessing = 50 %.
Check 2: dates. Lot dates are not used by the search; a machine state that begins and ends gives members that sit close together in time.
"""
import os, sys, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="4"
from peakmem import cap, peak
cap(1.4)
import numpy as np
Q=os.path.dirname(os.path.abspath(__file__))+"/"; D=2304; MIN=5
m=np.load(Q+"s1_meta.npz"); T,rows,lotnum=(m[k] for k in ("T","rows","lotnum")); n=np.bincount(T); st=np.r_[0,np.cumsum(n)[:-1]]; nl=len(n); shape=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); up,prod=np.unique(shape[rows[st]],axis=0,return_inverse=True); prod=prod.reshape(-1); O=np.load(Q+"f1.npz")["O"]; F=np.load(Q+"s1b.npz")["F"][O]; prod,lotnum,n,st=prod[O],lotnum[O],n[O],st[O]
fh=open(Q+"s1_x24.f16","rb"); yy,xx=np.mgrid[0:48,0:48]-23.5; name=lambda p: tuple(int(v) for v in up[p])
def wafers24(i): fh.seek(int(st[i])*1152); x=np.fromfile(fh,np.float16,int(n[i])*576).reshape(-1,576).astype(np.float32); x-=x.mean(1,keepdims=True); return x/np.sqrt((x*x).sum(1)+1e-12)[:,None]
def turned(g,rng):
    out=np.empty_like(g)
    for i in range(len(g)):
        a=rng.uniform(0,2*np.pi); f=rng.integers(2)*2-1; r=np.clip(np.rint(np.cos(a)*yy-np.sin(a)*xx*f+23.5),0,47).astype(int); c=np.clip(np.rint(np.sin(a)*yy+np.cos(a)*xx*f+23.5),0,47).astype(int); out[i]=g[i].reshape(48,48)[r,c].reshape(-1)
    return out/np.sqrt((out*out).sum(1)+1e-12)[:,None]
def grow(C,s,tau,free):
    """Members (signs) of the group that contains lot s; C = inner products of unit maps with a zero diagonal."""
    sg=np.zeros(len(C)); sg[s]=1; j=(np.abs(C[s])>tau)&free; sg[j]=np.sign(C[s,j])
    for _ in range(20):
        h=C@sg; L=np.sqrt(np.maximum((sg*h).sum()+np.abs(sg).sum(),1e-9)); L1=np.sqrt(np.maximum(L*L-2*sg*h-np.abs(sg),1e-9)); q=h/np.where(sg!=0,L1,L); new=np.where((np.abs(q)>tau)&free,np.sign(q),0)
        if (new==sg).all(): break
        sg=new
    return sg
def search(C,tau,first=False):
    free=np.ones(len(C),bool); found=[]
    while free.sum()>=MIN:
        A=(np.abs(C)>tau)*free*free[:,None]; best=None
        for s in np.argsort(-(A*np.abs(C)).sum(1))[:12]:
            if A[s].sum()<2: continue
            sg=grow(C,s,tau,free)
            if best is None or (sg!=0).sum()>(best!=0).sum(): best=sg
        if best is None or (best!=0).sum()<MIN: break
        found.append(best); free&=best==0
        if first: break
    return found
def near(i,pool,rng):
    r=np.argsort(np.argsort(lotnum[pool])); d=lambda k: np.abs(k-np.median(k)).mean(); a=d(r[np.isin(pool,i)]); b=np.array([d(rng.choice(r,len(i),replace=False)) for _ in range(2000)]); return (1+(b<=a).sum())/2001
def main(folds,tag):
    t0=time.time(); A=np.memmap(Q+"k4_dA.f16",np.float16,"r",shape=(nl,D)); B=np.memmap(Q+"k4_dB.f16",np.float16,"r",shape=(nl,D)); pA=np.load(Q+"k4_half.npz")["pA"]; rng=np.random.default_rng(0); out=[]; used=0; falses=0; tried=0
    for p in np.unique(prod[np.isin(F,folds)]):
        i=np.flatnonzero((prod==p)&(pA<=.05)); i=i[np.argsort(lotnum[i],kind="stable")]
        if len(i)<MIN: continue
        g=np.array(A[i],np.float32); C=g@g.T; keep=np.ones(len(i),bool)
        for u in range(len(i)):                                                                     # the same wafers measured again under another lot number: keep the first lot
            if keep[u]:
                js=np.flatnonzero((np.abs(C[u])>.3)&keep&(np.arange(len(i))>u))
                if len(js): Y=wafers24(i[u]); keep[[j for j in js if (Y@wafers24(i[j]).T).max()>.8]]=False
        i=i[keep]
        if len(i)<MIN: continue
        used+=len(i); g=g[keep]; C=C[np.ix_(keep,keep)]; np.fill_diagonal(C,0); H=[]
        for _ in range(100): h=turned(g,rng); h=h@h.T; np.fill_diagonal(h,0); H.append(h)
        tau=next((t for t in np.arange(.10,.80,.02) if sum(bool(search(h,t,True)) for h in H)==0),None)
        if tau is None: continue
        h=turned(g,rng); h=h@h.T; np.fill_diagonal(h,0); tried+=1; falses+=len(search(h,tau)); b=np.array(B[i],np.float32)
        for sg in search(C,tau):
            k=np.flatnonzero(sg); s=sg[k]; V=(s@g[k])[None]-s[:,None]*g[k]; V/=np.sqrt((V*V).sum(1))[:,None]; e=(b[k]*V).sum(1)*s; ok=(b[k]!=0).any(1); out.append(dict(p=p,lot=i[k],s=s,tau=tau,hit=(e[ok]>0).mean(),n=int(ok.sum()),e=e,time=near(i[k],i,rng)))
    size=np.array([len(r["lot"]) for r in out]); hit=np.array([r["hit"] for r in out]); w=np.array([r["n"] for r in out]); tp=np.array([r["time"] for r in out])
    print("folds %s: %d products with 5+ different split lots, %d such lots | fingerprints %d, lots in them %d (%.0f%%) | fresh turned copy: %d fingerprints"%(folds,tried,used,len(out),size.sum(),100*size.sum()/used,falses)); print("check 1, half B has the sign of half A: %.1f%% of %d lots (guessing 50%%); per fingerprint: median %.0f%%, at least 80%% in %d of %d"%(100*(hit*w).sum()/w.sum(),w.sum(),100*np.median(hit),(hit>=.8).sum(),len(hit))); print("check 2, lots close together in time (p <= 0.01): %d of %d fingerprints"%((tp<=.01).sum(),len(tp)))
    for r in sorted(out,key=lambda r:-len(r["lot"]))[:40]: print("  product %-20s %3d lots, number %5d-%5d, odd side in %3d, tau %.2f, sign repeats in half B %3.0f%%, time p %.4f"%(name(r["p"]),len(r["lot"]),lotnum[r["lot"]].min(),lotnum[r["lot"]].max(),(r["s"]>0).sum(),r["tau"],100*r["hit"],r["time"]))
    np.savez(Q+"k4_%s.npz"%tag,prod=[r["p"] for r in out],lot=np.concatenate([r["lot"] for r in out]),sign=np.concatenate([r["s"] for r in out]),size=size,hit=hit,time=tp); print("peak RAM %.2f GB, %.0fs"%(peak()[0],time.time()-t0))
if __name__=="__main__": main([int(c) for c in sys.argv[1]],sys.argv[2])
