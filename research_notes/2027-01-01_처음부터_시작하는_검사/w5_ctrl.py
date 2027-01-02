"""Same number of names, different ways to spend them. Two final readers for every arm. usage: w5_ctrl.py <seed>"""
import os,sys,time,warnings,pickle
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
cap(1.0); s=int(sys.argv[1]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
d=np.load(f"v1_r1_s{s}.npz"); U,E=d["U"],d["E"]; u,e=Y[d["Ui"]],Y[d["Ei"]]; mu,sd=U.mean(0),U.std(0)+1e-6; U=((U-mu)/sd).astype("f4"); E=((E-mu)/sd).astype("f4"); N=len(U)
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def f1(q):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def near(A,i,n=1):
    D=(A**2).sum(1)[:,None]+(A[i]**2).sum(1)[None]-2*A@A[i].T; return D.argmin(1)
def lin(t): return LogisticRegression(C=1.,max_iter=100).fit(U,t)
ev,V=np.linalg.eigh(np.cov(U.T)+1e-3*np.eye(36)); H=V@np.diag(ev**-.5)@V.T; Z=U@H
def metric(t):                       # directions that separate the current names over the whole pool
    B=np.zeros((36,36)); 
    for c in np.unique(t): z=Z[t==c].mean(0); B+=(t==c).mean()*np.outer(z,z)
    r,Q=np.linalg.eigh(B); r=np.clip(r,0,.99); W=Q@np.diag(np.sqrt(r/(1-r)+.05)); A=(Z@W).astype("f4"); return A/np.sqrt((A**2).sum(1).mean())*6
def names(i):                        # own-metric reader: spread, learn the metric, spread again
    t=u[i][near(U,i)]
    for _ in range(3): t=u[i][near(metric(t),i)]
    return t
def centres(A,k,seed): km=KMeans(k,n_init=1,random_state=seed,max_iter=25).fit(A); return km,km.transform(A).argmin(0)
def metric_from(Zs,ys,wt):           # same formula, statistics taken only from the given wafers
    mu=np.average(Zs,0,wt); X=Zs-mu; T=(X*wt[:,None]).T@X/wt.sum(); T=.9*T+.1*np.trace(T)/36*np.eye(36); ev,V=np.linalg.eigh(T); h=V@np.diag(ev**-.5)@V.T; X=X@h; B=np.zeros((36,36))
    for c in np.unique(ys): k=ys==c; z=np.average(X[k],0,wt[k]); B+=wt[k].sum()/wt.sum()*np.outer(z,z)
    r,Q=np.linalg.eigh(B); r=np.clip(r,0,.99); A=((Z-mu)@h@Q@np.diag(np.sqrt(r/(1-r)+.05))).astype("f4"); return A/np.sqrt((A**2).sum(1).mean())*6
out=[]
for K in(30,100,300):
    for r in range(4):
        i=np.unique(centres(U,K,100*s+r)[1]); a=near(U,i); n=np.bincount(a,minlength=len(i)).astype(float); y=u[i]
        R={"plain, no metric":y[a],"metric: named wafers only":y[near(metric_from(Z[i],y,np.ones(len(i))),i)],"metric: whole pool":names(i),"metric: whole pool, 1 pass":y[near(metric(y[a]),i)]}
        g=np.random.default_rng(r); j=np.unique(np.r_[i,g.choice(N,1000,replace=False)]); t=y[a]
        for _ in range(3): t=y[near(metric_from(Z[j],t[j],np.ones(len(j))),i)]
        R["metric: 1,000 of pool"]=t
        R["whole pool, names shuffled"]=y[near(metric(y[np.random.default_rng(r).permutation(len(i))][a]),i)]
        for k,t in R.items(): out.append((K,k,*f1(lin(t).predict(E)),100*(t==u).mean()))
pickle.dump(out,open(f"w5_s{s}.pkl","wb")); print(s,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]),flush=True)
