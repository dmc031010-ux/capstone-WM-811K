"""Cold start: pool U (24k hidden wafers, no names). Buy K names, classify E. Class shares are NOT given. usage: w1_cold.py <seed>"""
import os,sys,time,warnings
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="3"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
cap(1.5); s=int(sys.argv[1]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
out=[]
for enc in("z","r1"):
    d=np.load(f"v1_{enc}_s{s}.npz"); U,E=d["U"],d["E"]; u,e=Y[d["Ui"]],Y[d["Ei"]]
    mu,sd=U.mean(0),U.std(0)+1e-6; U=((U-mu)/sd).astype("f4"); E=((E-mu)/sd).astype("f4")
    w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
    def f1(q):
        c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
    def lin(X,y,sw=None):
        if len(np.unique(y))==1: return np.full(len(E),y[0])
        return LogisticRegression(C=1.,max_iter=200).fit(X,y,sample_weight=sw).predict(E)
    out.append((enc,0,0,"ceiling: all 24k named",*f1(lin(U,u)),9))
    for K in(30,100,300):
        for r in range(3):
            g=np.random.default_rng(100*s+r); i=g.choice(len(U),K,replace=False); out.append((enc,K,r,"random",*f1(lin(U[i],u[i])),len(np.unique(u[i]))))
            km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=50).fit(U); D=km.transform(U); a=km.labels_; m=D.argmin(0); n=np.bincount(a,minlength=K)
            nc=len(np.unique(u[m])); out.append((enc,K,r,"cluster centre, linear",*f1(lin(U[m],u[m],n/n.mean())),nc))
            ae=km.predict(E); out.append((enc,K,r,"cluster centre, name whole cluster",*f1(u[m][ae]),nc))
            out.append((enc,K,r,"cluster centre, spread then linear",*f1(lin(U,u[m][a])),nc))
            C=np.zeros((K,9)); np.add.at(C,(a,u),1); maj=C.argmax(1); out.append((enc,K,r,"ORACLE majority, name whole cluster",*f1(maj[ae]),len(np.unique(maj))))
            out.append((enc,K,r,"ORACLE majority, spread then linear",*f1(lin(U,maj[a])),len(np.unique(maj))))
            # balanced known-class draw, for reference
import pickle; pickle.dump(out,open(f"w1_s{s}.pkl","wb")); print(s,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
