"""K4b data and check 3. Lots never used before: difference maps from wafers 1-12 (A), 13-25 (B) and all; then the old fingerprints ("library") tried on them. (CPU, memory capped)
Library test per lot: largest |odd-minus-even difference along a library fingerprint of the product|, against 400 shuffles of the wafer numbers. Control: the same with every fingerprint turned by a random angle."""
import os, time
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="5"
from peakmem import cap, peak
cap(1.5)
import numpy as np
Q=os.path.dirname(os.path.abspath(__file__))+"/"; t0=time.time(); D=2304; CACHE="F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy"; say=lambda *a: print(*a," %.0fs"%(time.time()-t0),flush=True)
shape=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); up,prod=np.unique(shape,axis=0,return_inverse=True); prod=prod.reshape(-1); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); no=np.load(Q+"wm811k_waferno.npy"); L=np.load(Q+"fresh_lots.npy"); order=np.lexsort((no,lot)); a,b=np.searchsorted(lot[order],L),np.searchsorted(lot[order],L,side="right"); keep=[]
for q,x,y in zip(L,a,b):                                                                            # wafers of the main product of the lot only
    r=order[x:y]; p=np.bincount(prod[r]).argmax(); r=r[prod[r]==p]; w=no[r]; o=w%2==1; A=w<=12
    if len(r)>=16 and min((A&o).sum(),(A&~o).sum(),(~A&o).sum(),(~A&~o).sum())>=3: keep.append((p,q,r))
keep.sort(key=lambda k:(k[0],k[1])); P=np.array([k[0] for k in keep]); L=np.array([k[1] for k in keep]); R=[k[2] for k in keep]; n=np.array([len(r) for r in R]); st=np.r_[0,np.cumsum(n)]; rows=np.concatenate(R); nl=len(L); say("fresh lots kept: %d with %d wafers"%(nl,len(rows)))
pool=lambda x: x.reshape(-1,48,2,48,2).sum((2,4)).reshape(len(x),-1); S=np.zeros((nl,D),np.uint16); V=np.zeros((nl,D),np.uint8); fx=open(Q+"k4b_x.u8","wb")
for i in range(0,nl,64):
    j=min(i+64,nl); r=rows[st[i]:st[j]]; M=np.load(CACHE,mmap_mode="r"); u,back=np.unique(r,return_inverse=True); p=np.array(M[u])[back]; del M; c=np.stack([(p>>s)&3 for s in (0,2,4,6)],-1).reshape(len(p),9216); x=pool((c==2).astype(np.uint8)).astype(np.uint8); f=st[i:j]-st[i]; S[i:j]=np.add.reduceat(x.astype(np.uint16),f,axis=0); V[i:j]=pool((c[f]>0).astype(np.uint8)); fx.write(x.tobytes())
fx.close(); say("counts cached, RAM %.2f"%peak()[0])
m=np.load(Q+"s1_meta.npz"); To=m["T"]; no_=np.bincount(To); so=np.r_[0,np.cumsum(no_)[:-1]]; O=np.load(Q+"f1.npz")["O"]; po=prod[m["rows"][so]][O]; So=np.load(Q+"f3_sums.npz")["S"]; tot=np.zeros((len(up),D),np.float32); cnt=np.zeros(len(up)); np.add.at(tot,po,So.astype(np.float32)); np.add.at(cnt,po,no_[O]); np.add.at(tot,P,S.astype(np.float32)); np.add.at(cnt,P,n)
z=np.load(Q+"k4_strict_old.npz"); G=np.memmap(Q+"f1_d48.f16",np.float16,"r",shape=(len(O),D)); lib={}; e=np.cumsum(z["size"]); 
for k,(x,y) in enumerate(zip(e-z["size"],e)): v=(z["sign"][x:y,None]*np.array(G[z["lot"][x:y]],np.float32)).sum(0); lib.setdefault(po[z["lot"][x]],[]).append(v/np.sqrt((v*v).sum()))
lib={k:np.array(v) for k,v in lib.items()}; say("library: %d fingerprints of %d products; fresh lots of those products: %d"%(len(e),len(lib),np.isin(P,list(lib)).sum()))
yy,xx=np.mgrid[0:48,0:48]-23.5
def turned(g,rng):
    out=np.empty_like(g)
    for i in range(len(g)):
        a=rng.uniform(0,2*np.pi); f=rng.integers(2)*2-1; r=np.clip(np.rint(np.cos(a)*yy-np.sin(a)*xx*f+23.5),0,47).astype(int); c=np.clip(np.rint(np.sin(a)*yy+np.cos(a)*xx*f+23.5),0,47).astype(int); out[i]=g[i].reshape(48,48)[r,c].reshape(-1)
    return out/np.sqrt((out*out).sum(1)+1e-12)[:,None]
def signs(o,r,k): z=np.where(o,1/o.sum(),-1/(~o).sum()).astype(np.float32); return np.stack([z]+[r.permutation(z) for _ in range(k)])
pv=lambda t: (1+(t[1:]>=t[0]*(1-1e-6)).sum())/len(t)
X=np.memmap(Q+"k4b_x.u8",np.uint8,"r",shape=(len(rows),D)); fa,fb,ff=(open(Q+"k4b_d%s.f16"%c,"wb") for c in "ABF"); pA=np.ones(nl); pF=np.ones(nl); pL=np.full(nl,np.nan); pC=np.full(nl,np.nan)
for i in range(nl):
    v=np.maximum(V[i],1).astype(np.float32); w=(V[i]>1).astype(np.float32); base=(tot[P[i]]-S[i])/v/max(cnt[P[i]]-n[i],1)*(cnt[P[i]]>n[i]); y=(np.array(X[st[i]:st[i+1]],np.float32)/v-base)*w; y-=(y.sum(1)/w.sum())[:,None]*w; y/=np.sqrt((y*y).sum(1)+1e-12)[:,None]; q=no[R[i]]; o=q%2==1; A=q<=12; r=np.random.default_rng(i); C=y@y.T
    for f,h in ((fa,A),(fb,~A),(ff,np.ones(len(q),bool))): d=y[h&o].mean(0)-y[h&~o].mean(0); f.write((d/np.sqrt((d*d).sum()+1e-12)).astype(np.float16).tobytes())
    ZA=signs(o[A],r,400); Z=signs(o,r,400); pA[i]=pv(((ZA@C[np.ix_(A,A)])*ZA).sum(1)); pF[i]=pv(((Z@C)*Z).sum(1))
    if P[i] in lib: g=lib[P[i]]; pL[i]=pv(np.abs(Z@(y@g.T)).max(1)); pC[i]=pv(np.abs(Z@(y@turned(g,r).T)).max(1))
    if i%2000==0: say("  lot %d"%i)
[f.close() for f in (fa,fb,ff)]; k=np.isfinite(pL); np.savez(Q+"k4b.npz",lot=L,prod=P,n=n,pA=pA,pF=pF,pL=pL,pC=pC,rows=rows,st=st)
say("own-lot test on fresh lots, p <= 0.01: %.1f%%; half A p <= 0.05: %.1f%%"%(100*(pF<=.01).mean(),100*(pA<=.05).mean())); print("check 3, fresh lots of library products (%d): library finds %.1f%%, turned library %.1f%%, own-lot test %.1f%% (p <= 0.01) | rule: at least 20%% and at least twice the turned library: %s"%(k.sum(),100*(pL[k]<=.01).mean(),100*(pC[k]<=.01).mean(),100*(pF[k]<=.01).mean(),"pass" if (pL[k]<=.01).mean()>=.2 and (pL[k]<=.01).mean()>=2*(pC[k]<=.01).mean() else "fail")); print("peak RAM %.2f GB (commit %.2f), %.0fs"%(*peak(),time.time()-t0))
