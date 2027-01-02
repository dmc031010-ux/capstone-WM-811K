"""Pseudo-names corrected by lot-mates. Arms differ only in who the mates are. Mates never used when scoring E. usage: w3_peer.py <seed>"""
import os,sys,time,warnings,pickle
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="3"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
cap(1.5); s=int(sys.argv[1]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy",allow_pickle=True); S=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
d=np.load(f"v1_r1_s{s}.npz"); iu=d["Ui"]; U,E=d["U"],d["E"]; u,e=Y[iu],Y[d["Ei"]]
mu,sd=U.mean(0),U.std(0)+1e-6; U=((U-mu)/sd).astype("f4"); E=((E-mu)/sd).astype("f4"); N=len(U)
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def f1(q,t=e,w=w):
    c=np.zeros((9,9)); np.add.at(c,(t,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def full(m,X):
    P=np.full((len(X),9),1e-4); P[:,m.classes_]=m.predict_proba(X); return P/P.sum(1,keepdims=True)
g=np.random.default_rng(s); l=np.unique(lot[iu],return_inverse=True)[1].ravel(); pr=np.unique(S[iu],axis=0,return_inverse=True)[1].ravel()
o=np.lexsort((g.random(N),pr)); o2=np.lexsort((np.arange(N),pr)); fk=np.empty(N,int); fk[o]=l[o2]   # lot ids shuffled inside each product
def pairs(l):
    A=[];B=[]; o=np.argsort(l,kind="stable"); L=l[o]
    for k in range(1,25):
        h=L[k:]==L[:-k]
        if not h.any(): break
        A.append(o[:-k][h]); B.append(o[k:][h])
    a,b=np.concatenate(A),np.concatenate(B); return np.r_[a,b],np.r_[b,a]
PAIR={"self":None,"lot-mates":pairs(l),"fake mates":pairs(fk)}; out=[]
for K in(30,100,300):
    for r in range(3):
        km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(U); m=km.transform(U).argmin(0); y0=u[m][km.labels_]; M0=LogisticRegression(C=1.,max_iter=120).fit(U,y0); out.append(("start",K,*f1(full(M0,E).argmax(1)),*f1(y0,u,np.ones(N)))); P0=full(M0,U)
        for n,pp in PAIR.items():
            P=P0.copy(); Q=P
            for it in range(3):
                P[m]=np.eye(9)[u[m]]*.999+1e-4; Q=P.copy()
                if pp is not None:
                    a,b=pp; J=P[a].T@P[b]/len(a)+1e-5; J=(J+J.T)/2; pi=J.sum(1); R=J/np.outer(pi,pi)      # learned without names
                    msg=np.log(P[b]@R.T+1e-9); c=np.bincount(a,minlength=N)
                    Q=np.log(P+1e-9)+np.stack([np.bincount(a,msg[:,k],N) for k in range(9)],1)/np.sqrt(np.maximum(c,1))[:,None]; Q=np.exp(Q-Q.max(1,keepdims=True)); Q/=Q.sum(1,keepdims=True)
                t=Q.argmax(1); t[m]=u[m]; M=LogisticRegression(C=1.,max_iter=120).fit(U,t); P=full(M,U)
            out.append((n,K,*f1(full(M,E).argmax(1)),*f1(t,u,np.ones(N))))
pickle.dump(out,open(f"w3_s{s}.pkl","wb")); print(s,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]),"pairs",{k:len(v[0]) for k,v in PAIR.items() if v},flush=True)
