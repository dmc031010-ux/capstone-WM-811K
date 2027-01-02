"""K6d. Does the survivor test see patterns that are surely in the wafer? Labelled defect wafers with a second test step; pattern found on half of the dies, scored on the other half, relative to 'none' wafers of the same lot. usage: k6d.py [defect|none]"""
import sys, time
import numpy as np
exec(open("k6.py",encoding="utf8").read().split("R=[]; use=")[0]); mode=sys.argv[1] if len(sys.argv)>1 else "defect"; y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); N=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
lab=np.where(y[tw[:,0]]>=0,y[tw[:,0]],y[tw[:,1]]); print("wafers with a second step, by label:",{(N[c] if c>=0 else "unlabelled"):int((lab==c).sum()) for c in range(-1,9)})
def smooth(x,h,w,sd=1.5):
    k=np.exp(-.5*(np.arange(-4,5)/sd)**2); k/=k.sum(); z=x.reshape(-1,h,w); z=np.apply_along_axis(lambda v:np.convolve(v,k,"same"),1,z); return np.apply_along_axis(lambda v:np.convolve(v,k,"same"),2,z).reshape(len(x),-1)
Q=[]; C=[]; F=.885
for k in range(len(K)):
    r=tw[st[k]:st[k]+ct[k]]; l=lab[st[k]:st[k]+ct[k]]; sib=np.flatnonzero(l==-1); d=np.flatnonzero((l>=0)&(l<7)) if mode=="defect" else sib[::6]
    if len(d)==0 or len(sib)<4: continue
    h,w,_=s[r[0,0]]; A,B=grid(r[:,0]),grid(r[:,1]); ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); die=(V[np.asarray(P[r[0,0]])].reshape(96,96)[ri][:,ci]>0).reshape(-1); new=(B&~A).astype(np.float32); A=A.astype(np.float32); al=1-A; bl=(np.arange(h)[:,None]//2*1000+np.arange(w)[None]//2).reshape(-1)
    for i in d:
        sb=sib[sib!=i]; c=np.zeros(16)
        for _ in range(10):
            u=np.unique(bl); pick=np.isin(bl,u[rng.random(len(u))<.5]); e=pick&die; q=~pick&die; den=smooth(np.stack([A[i]*e,e.astype(np.float32)]),h,w); m=np.where(q,den[0]/np.maximum(den[1],1e-3),-1)+rng.random(h*w)*1e-6; o=np.argsort(-m)[:q.sum()]; n=max(6,len(o)//10); t,z=o[:n],o[n:]
            c+=[A[i,t].sum(),n,A[i,z].sum(),len(z),A[sb][:,t].sum(),n*len(sb),A[sb][:,z].sum(),len(z)*len(sb), new[i,t].sum(),al[i,t].sum(),new[i,z].sum(),al[i,z].sum(),new[sb][:,t].sum(),al[sb][:,t].sum(),new[sb][:,z].sum(),al[sb][:,z].sum()]
        Q.append(c/10); C.append((l[i],k))
Q=np.array(Q); C=np.array(C)
def est(Q):
    c=Q.sum(0)+1e-9; g=lambda i:np.log((c[i]/c[i+1])/(c[i+2]/c[i+3]))-np.log((c[i+4]/c[i+5])/(c[i+6]/c[i+7])); a,b=g(0),g(8); return np.exp(a),np.exp(b),b/(F*a)
def line(n,k):
    if k.sum()<5: return
    q,l=Q[k],C[k,1]; u=np.unique(l); by=[np.flatnonzero(l==v) for v in u]; e=est(q); b=np.array([est(q[np.concatenate([by[j] for j in rng.integers(0,len(u),len(u))])]) for _ in range(1000)]); lo,hi=np.nanquantile(b,[.025,.975],0); print("  %-26s %4d wafers, %3d lots, new fails in the pattern %5.0f: R1 %.2f  R2 %.2f (%.2f to %.2f)  q %.2f (%.2f to %.2f)"%(n,k.sum(),len(u),q[:,8].sum(),e[0],e[1],lo[1],hi[1],e[2],lo[2],hi[2])); return lo[2],hi[2]
if mode=="defect":
    ci=line("ALL DEFECTS",np.ones(len(C),bool)); [line(N[c],C[:,0]==c) for c in range(7)]; print("VERDICT","the test sees process defects" if ci[0]>.25 else "WITHDRAW K6c" if ci[0]<=0<=ci[1] else "sees them weakly")
else: line("none as if defect",np.ones(len(C),bool))
print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
