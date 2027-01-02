"""K6f step 1. Lots with a next test step that were never used for K6: odd/even test on the first step, then counts for the survivor ratio. usage: k6f.py <part> <parts>"""
import sys, time
import numpy as np
src=open("k6.py",encoding="utf8").read(); pre=src.split("R=[]; use=")[0]; head,tail=pre.split("print(\"lot pairs %d"); part,parts=int(sys.argv[1]),int(sys.argv[2])
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(pre)
O=np.concatenate([np.load(f"s10_{i}.npy") for i in range(12)]); a,b=O[:,0].astype(int),O[:,1].astype(int); gap=lot[b]-lot[a]; k=(O[:,4]/O[:,2]>=.98)&(gap>0)&(gap<=5); a,b,gap=a[k],b[k],gap[k]; old=np.load("k6.npy")[:,:2].astype(int).reshape(-1); used=set(old.tolist()); key=lot[a].astype(np.int64)*100000+lot[b]; o=np.argsort(key,kind="stable"); a,b,key=a[o],b[o],key[o]; K,st,ct=np.unique(key,return_index=True,return_counts=True); la,lb=K//100000,K%100000; best={}
for i in np.argsort(-ct,kind="stable"):
    if la[i] not in best: best[la[i]]=i
use=sorted(i for i in best.values() if ct[i]>=12); fresh=[i for i in use if la[i] not in used and lb[i] not in used]; R=[]; Q=[]
for i in fresh[part::parts]:
    r=np.c_[a,b][st[i]:st[i]+ct[i]]; _,u=np.unique(num[r[:,0]],return_index=True); r=r[u]; odd=num[r[:,0]]%2==1
    if len(r)<12 or min(odd.sum(),(~odd).sum())<5: continue
    A,B=grid(r[:,0]),grid(r[:,1]); pv=test(A,odd,rng.random((999,len(r)))) if "test" in globals() else None
    R.append((la[i],lb[i],len(r),pv,(B&~A).sum()))
    if not (pv<=.01) or (B&~A).sum()<20: continue
    hh,ww,_=s[r[0,0]]; ri=((np.arange(hh)+.5)*96/hh).astype(int); ci=((np.arange(ww)+.5)*96/ww).astype(int); die=(V[np.asarray(P[r[0,0]])].reshape(96,96)[ri][:,ci]>0).reshape(-1); z=np.where(odd,1,-1); new=(B&~A).astype(np.float32)[:,die]; A=A.astype(np.float32)[:,die]; al=1-A; c=np.zeros(16)
    for _ in range(20):
        half=np.zeros(len(r),bool)
        for v in (1,-1): q=rng.permutation(np.flatnonzero(z==v)); half[q[:len(q)//2]]=True
        mo,me=A[half&(z>0)].mean(0),A[half&(z<0)].mean(0); d=mo-me+rng.random(len(mo))*1e-6; n=max(10,len(d)//10); top=np.argsort(-np.abs(d))[:n]; sg=np.sign(d[top]); wk=np.argsort(-((mo+me)/2+rng.random(len(mo))*1e-6)); w1,w0=wk[:n],wk[n:]; t=~half; bad=(z[t][:,None]==sg[None]).astype(np.float32); g=A[t]; x=new[t]; l=al[t]
        c+=[(g[:,top]*bad).sum(),bad.sum(),(g[:,top]*(1-bad)).sum(),(1-bad).sum(),(x[:,top]*bad).sum(),(l[:,top]*bad).sum(),(x[:,top]*(1-bad)).sum(),(l[:,top]*(1-bad)).sum(),g[:,w1].sum(),g[:,w1].size,g[:,w0].sum(),g[:,w0].size,x[:,w1].sum(),l[:,w1].sum(),x[:,w0].sum(),l[:,w0].sum()]
    Q.append(np.r_[la[i],s[r[0,0]],c/20])
np.savez(f"k6f_{part}.npz",R=np.array(R,float),Q=np.array(Q,float)); print("part %d: fresh lot pairs %d of %d, tested %d, split %d, scored %d, %.0fs, peak RAM %.2f GB"%(part,len(fresh),len(use),len(R),sum(x[3]<=.01 for x in R),len(Q),time.time()-t0,peak()[0]))
