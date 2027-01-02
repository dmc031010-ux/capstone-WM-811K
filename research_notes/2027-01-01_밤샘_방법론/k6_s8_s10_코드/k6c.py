"""K6c. Rate of new failures among dies still alive, at the odd/even signature dies, on wafers not used to find the signature. usage: k6c.py [split|other]"""
import sys, time
import numpy as np
exec(open("k6.py",encoding="utf8").read().split("R=[]; use=")[0]); which=sys.argv[1] if len(sys.argv)>1 else "split"
R=np.load("k6.npy"); hit=R[R[:,10]<=.01] if which=="split" else R[R[:,10]>.2]; W={(a,b):k for k,(a,b) in enumerate(zip(lot[tw[st,0]],lot[tw[st,1]]))}; Q=[]
for h in hit:
    k=W[h[0],h[1]]; r=tw[st[k]:st[k]+ct[k]]; _,u=np.unique(num[r[:,0]],return_index=True); r=r[u]; z=np.where(num[r[:,0]]%2==1,1,-1); A,B=grid(r[:,0]),grid(r[:,1]); live=(V[np.asarray(P[r[:1,0]])]>0).any(); new=(B&~A).astype(np.float32); A=A.astype(np.float32); al=1-A
    if new.sum()<20: continue
    hh,ww,_=s[r[0,0]]; ri=((np.arange(hh)+.5)*96/hh).astype(int); ci=((np.arange(ww)+.5)*96/ww).astype(int); die=(V[np.asarray(P[r[0,0]])].reshape(96,96)[ri][:,ci]>0).reshape(-1); A,new,al=A[:,die],new[:,die],al[:,die]; c=np.zeros(16)
    for _ in range(20):
        half=np.zeros(len(r),bool)
        for v in (1,-1): q=rng.permutation(np.flatnonzero(z==v)); half[q[:len(q)//2]]=True
        o,e=half&(z>0),half&(z<0); mo,me=A[o].mean(0),A[e].mean(0); d=mo-me+rng.random(len(mo))*1e-6; n=max(10,len(d)//10); top=np.argsort(-np.abs(d))[:n]; sg=np.sign(d[top]); m=(mo+me)/2+rng.random(len(mo))*1e-6; wk=np.argsort(-m); w1,w0=wk[:n],wk[n:]; t=~half; zt=z[t]
        bad=(zt[:,None]==sg[None]).astype(np.float32); a=A[t]; x=new[t]; l=al[t]
        c+=[(a[:,top]*bad).sum(),bad.sum(),(a[:,top]*(1-bad)).sum(),(1-bad).sum(),(x[:,top]*bad).sum(),(l[:,top]*bad).sum(),(x[:,top]*(1-bad)).sum(),(l[:,top]*(1-bad)).sum(), a[:,w1].sum(),a[:,w1].size,a[:,w0].sum(),a[:,w0].size,x[:,w1].sum(),l[:,w1].sum(),x[:,w0].sum(),l[:,w0].sum()]
    Q.append(c/20)
Q=np.array(Q)
def est(Q): c=Q.sum(0); L=[np.log((c[i]/c[i+1])/(c[i+2]/c[i+3])) for i in (0,4,8,12)]; f=L[3]/L[2]; return *np.exp(L),f,L[1]/(f*L[0])
e=est(Q); bs=np.array([est(Q[rng.integers(0,len(Q),len(Q))]) for _ in range(2000)]); ci=np.quantile(bs,[.025,.975],0); c=Q.sum(0); print("%s lots: %d; new failures scored at signature dies %.0f (bad side %.0f, good side %.0f)"%(which,len(Q),c[4]+c[6],c[4],c[6]))
for i,n in enumerate(("R1 first-step failing rate, bad side / good side","R2 new failures among living dies, bad / good side","C1 first step, always-weak dies / the rest","C2 new failures among living dies, weak / the rest","f  how strongly new failures follow weak dies","q  observed / expected if the signature is in the wafer")): print("   %-58s %.3f   (95%% %.3f to %.3f)"%(n,e[i],*ci[:,i]))
if which=="split": print("VERDICT","unknown (f)" if ci[0,4]<=0 else "process" if ci[0,5]>0 and e[5]>=.5 else "first tester" if ci[1,5]<.5 else "unknown","| %.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
