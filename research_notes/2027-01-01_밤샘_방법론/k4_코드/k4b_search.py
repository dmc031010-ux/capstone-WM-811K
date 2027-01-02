"""K4b: the same search and checks as k4_strict.py, on the lots never used before (k4b_*.f16). 10 fresh turned copies are averaged for the false rate."""
import numpy as np, time, k4_strict as K
from peakmem import peak
Q=K.Q; D=K.D; t0=time.time(); z=np.load(Q+"k4b.npz"); P,L,pA,rows,st=z["prod"],z["lot"],z["pA"],z["rows"],z["st"]; nl=len(L); K.lotnum=L; A,B=(np.memmap(Q+"k4b_d%s.f16"%c,np.float16,"r",shape=(nl,D)) for c in "AB"); X=np.memmap(Q+"k4b_x.u8",np.uint8,"r",shape=(len(rows),D)); up=np.unique(np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"),axis=0)
def wafers(i): x=np.array(X[st[i]:st[i+1]],np.float32); x-=x.mean(1,keepdims=True); return x/np.sqrt((x*x).sum(1)+1e-12)[:,None]
rng=np.random.default_rng(1); out=[]; used=tried=0; falses=np.zeros(10)
for p in np.unique(P):
    i=np.flatnonzero((P==p)&(pA<=.05)); i=i[np.argsort(L[i],kind="stable")]
    if len(i)<K.MIN: continue
    g=np.array(A[i],np.float32); C=g@g.T; keep=np.ones(len(i),bool)
    for u in range(len(i)):
        if keep[u]:
            js=np.flatnonzero((np.abs(C[u])>.3)&keep&(np.arange(len(i))>u))
            if len(js): Y=wafers(i[u]); keep[[j for j in js if (Y@wafers(i[j]).T).max()>.8]]=False
    i=i[keep]
    if len(i)<K.MIN: continue
    used+=len(i); g=g[keep]; C=C[np.ix_(keep,keep)]; np.fill_diagonal(C,0); H=[]
    for _ in range(110): h=K.turned(g,rng); h=h@h.T; np.fill_diagonal(h,0); H.append(h)
    tau=next((t for t in np.arange(.10,.80,.02) if not any(K.search(h,t,True) for h in H[:100])),None)
    if tau is None: continue
    tried+=1; falses+=[len(K.search(h,tau)) for h in H[100:]]; b=np.array(B[i],np.float32)
    for sg in K.search(C,tau):
        k=np.flatnonzero(sg); s=sg[k]; W=(s@g[k])[None]-s[:,None]*g[k]; W/=np.sqrt((W*W).sum(1))[:,None]; e=(b[k]*W).sum(1)*s; ok=(b[k]!=0).any(1); out.append(dict(p=p,lot=i[k],s=s,tau=tau,hit=(e[ok]>0).mean(),n=int(ok.sum()),time=K.near(i[k],i,rng)))
size=np.array([len(r["lot"]) for r in out]); hit=np.array([r["hit"] for r in out]); w=np.array([r["n"] for r in out]); tp=np.array([r["time"] for r in out]); agree=(hit*w).sum()/w.sum(); ok1=len(out)>=25 and falses.mean()<=.1*len(out); ok2=agree>=.85 and (hit>=.8).mean()>=.7
print("fresh lots: %d products with 5+ different split lots, %d such lots | fingerprints %d, lots in them %d | 10 turned copies: %.1f fingerprints on average (%s)"%(tried,used,len(out),size.sum(),falses.mean(),falses.astype(int).tolist())); print("check 1 (25+ fingerprints, turned copies <= 10%%): %s"%("pass" if ok1 else "fail")); print("check 2: half B has the sign of half A in %.1f%% of %d lots; at least 80%% in %d of %d fingerprints: %s"%(100*agree,w.sum(),(hit>=.8).sum(),len(hit),"pass" if ok2 else "fail")); print("lots close together in time (p <= 0.01): %d of %d"%((tp<=.01).sum(),len(tp)))
for r in sorted(out,key=lambda r:-len(r["lot"]))[:30]: print("  product %-20s %3d lots, number %5d-%5d, odd side in %3d, tau %.2f, sign repeats %3.0f%%, time p %.4f"%(tuple(int(v) for v in up[r["p"]]),len(r["lot"]),L[r["lot"]].min(),L[r["lot"]].max(),(r["s"]>0).sum(),r["tau"],100*r["hit"],r["time"]))
np.savez(Q+"k4b_found.npz",prod=[r["p"] for r in out],lot=np.concatenate([r["lot"] for r in out]),sign=np.concatenate([r["s"] for r in out]),size=size,hit=hit,time=tp); print("peak RAM %.2f GB, %.0fs"%(peak()[0],time.time()-t0))
