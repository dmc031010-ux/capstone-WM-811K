"""K6b. Do dies that newly fail in the next test step follow the odd/even signature of the first step? Signature from one half of the wafers, scored on the other half."""
import sys, time
import numpy as np
src=open("k6.py",encoding="utf8").read().split("R=[]; use=")[0]; exec(src)
R=np.load("k6.npy"); hit=R[R[:,10]<=.01]; print("lots split in the first step: %d of %d"%(len(hit),len(R))); W={(a,b):k for k,(a,b) in enumerate(zip(lot[tw[st,0]],lot[tw[st,1]]))}; NP=999
def diff(X,z): return X.T@np.where(z>0,1/max((z>0).sum(),1),-1/max((z<0).sum(),1)).astype(np.float32)
obs=[]; null=np.zeros((0,2,NP)); prod=[]
for h in hit:
    k=W[h[0],h[1]]; r=tw[st[k]:st[k]+ct[k]]; _,u=np.unique(num[r[:,0]],return_index=True); r=r[u]; z=np.where(num[r[:,0]]%2==1,1,-1); A,B=grid(r[:,0]),grid(r[:,1]); new=(B&~A).astype(np.float32); thin=np.zeros_like(new)
    for i in range(len(r)): d=np.flatnonzero(A[i]); thin[i,rng.choice(d,min(len(d),int(new[i].sum())),replace=False)]=1
    if new.sum()<20: continue
    A=A.astype(np.float32); o=np.zeros(2); N=np.zeros((2,NP)); m=0
    for _ in range(20):
        half=np.zeros(len(r),bool)
        for v in (1,-1): q=rng.permutation(np.flatnonzero(z==v)); half[q[:len(q)//2]]=True
        d1=diff(A[half],z[half]); d1-=d1.mean(); d1/=np.linalg.norm(d1); t=z[~half]; Zp=np.stack([t]+[rng.permutation(t) for _ in range(NP)]); w=np.where(Zp>0,1/(t>0).sum(),-1/(t<0).sum()).astype(np.float32)
        for c,X in enumerate((new[~half],thin[~half])): D=w@X; D-=D.mean(1,keepdims=True); v=(D@d1)/(np.linalg.norm(D,axis=1)+1e-9); o[c]+=v[0]; N[c]+=v[1:]
        m+=1
    obs.append(o/m); null=np.concatenate([null,(N/m)[None]]); prod.append(tuple(s[r[0,0]]))
obs=np.array(obs); mn=null.mean(0); p=[(1+(mn[c]>=obs[:,c].mean()).sum())/(NP+1) for c in (0,1)]; r=obs[:,0].mean()/obs[:,1].mean(); g=np.unique(np.array(prod),axis=0,return_inverse=True)[1].reshape(-1); bs=[]
for _ in range(2000): q=rng.integers(0,len(obs),len(obs)); bs.append(obs[q,0].mean()/obs[q,1].mean())
print("lots used %d, products %d"%(len(obs),g.max()+1)); print("(i)  newly failed dies vs first-step signature: mean correlation %+.4f, p %.3f, positive in %.0f%% of lots"%(obs[:,0].mean(),p[0],100*(obs[:,0]>0).mean())); print("(ii) first-step fails thinned to the same count: mean correlation %+.4f, p %.3f, positive in %.0f%% of lots"%(obs[:,1].mean(),p[1],100*(obs[:,1]>0).mean())); print("ratio r = %.2f (95%% over lots %.2f to %.2f)"%(r,*np.quantile(bs,[.025,.975])))
for q in range(g.max()+1): print("   product %s: %d lots, (i) %+.4f (ii) %+.4f"%(tuple(int(v) for v in np.unique(np.array(prod),axis=0)[q]),(g==q).sum(),obs[g==q,0].mean(),obs[g==q,1].mean()))
print("VERDICT","process" if p[0]<=.001 and r>=.5 else "first tester" if r<=.2 and p[1]<=.001 else "mixed","| %.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0])); np.savez("k6b.npz",obs=obs,prod=np.array(prod))
