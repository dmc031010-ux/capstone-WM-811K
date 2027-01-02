"""Same number of names, different ways to spend them. Two final readers for every arm. usage: w4_round.py <seed> <K>"""
import os,sys,time,warnings,pickle
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
cap(1.0); s,K=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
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
out=[]
for r in range(3):
    g=np.random.default_rng(1000*s+r); k0=K*2//5; step=K//5
    sets={"one shot":np.unique(centres(U,K,100*s+r)[1])}; first=np.unique(centres(U,k0,100*s+r)[1])
    for arm in("margin","balanced","recluster"):
        i=first.copy()
        while len(i)<K:
            n=min(step,K-len(i)); t=u[i][near(U,i)]; M=lin(t) if arm!="recluster" else None; free=np.ones(N,bool); free[i]=False
            if arm=="margin":
                p=np.sort(M.predict_proba(U),1); c=np.flatnonzero(free); c=c[np.argsort((p[:,-1]-p[:,-2])[c])[:10*n]]; j=c[np.unique(centres(U[c],n,r)[1])]
            elif arm=="balanced":
                p=M.predict_proba(U); q=(p/p.sum(0)).mean(1)*free; j=g.choice(N,n,replace=False,p=q/q.sum())
            else:
                A=metric(names(i)); km,m=centres(A,len(i)+n,100*s+r); has=np.zeros(len(i)+n,bool); has[km.labels_[i]]=True; z=np.bincount(km.labels_,minlength=len(has)); o=np.argsort(-np.where(has,-1,z)); j=np.setdiff1d(m[o[:n]],i)
            i=np.unique(np.r_[i,j])
        sets[arm]=i
    for a,i in sets.items():
        out.append((a,"plain reader",*f1(lin(u[i][near(U,i)]).predict(E)),len(np.unique(u[i])),len(i))); out.append((a,"learned metric",*f1(lin(names(i)).predict(E)),len(np.unique(u[i])),len(i)))
pickle.dump(out,open(f"w4_s{s}_{K}.pkl","wb")); print(s,K,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]),flush=True)
