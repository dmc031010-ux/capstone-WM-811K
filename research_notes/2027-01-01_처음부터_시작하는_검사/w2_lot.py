"""Does a metric learned from lot-mates (no names) make clusters match names better? usage: w2_lot.py <seed>"""
import os,sys,time,warnings,pickle
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="3"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
cap(1.5); s=int(sys.argv[1]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy",allow_pickle=True); S=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
d=np.load(f"v1_r1_s{s}.npz"); iu=d["Ui"]; U,E=d["U"],d["E"]; u,e=Y[iu],Y[d["Ei"]]
mu,sd=U.mean(0),U.std(0)+1e-6; U=(U-mu)/sd; E=(E-mu)/sd
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def f1(q):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def lin(X,y,V): return LogisticRegression(C=1.,max_iter=200).fit(X,y).predict(V)
g=np.random.default_rng(s); pr=np.unique(S[iu],axis=0,return_inverse=True)[1].ravel(); l=np.unique(lot[iu],return_inverse=True)[1].ravel()
def mates(grp):            # one random chain of partners inside every group
    o=np.lexsort((g.random(len(grp)),grp)); k=grp[o[1:]]==grp[o[:-1]]; return o[:-1][k],o[1:][k]
pa=mates(l); pb=mates(pr)
if s==0:
    for n,(a,b) in(("lot-mates",pa),("same product",pb)):
        m=(u[a]!=8)&(u[b]!=8); print(n,len(a),"both defective",m.sum(),"same name %.3f"%(u[a]==u[b])[m].mean(),"| per name",[round(float((u[b]==c)[m&(u[a]==c)].mean()),2) for c in range(8)])
Xp=U.copy(); cnt=np.bincount(pr)
for j in range(U.shape[1]): Xp[:,j]-=(np.bincount(pr,U[:,j])/cnt)[pr]
def metric(a,b,X):         # eigen-directions shared by partners, scaled by how much is shared
    T=np.cov(X.T)+1e-3*np.eye(X.shape[1]); ev,V=np.linalg.eigh(T); H=V@np.diag(ev**-.5)@V.T; Z=X@H
    C=(Z[a].T@Z[b])/len(a); C=(C+C.T)/2; r,Q=np.linalg.eigh(C); r=np.clip(r,0,.99); return H@Q@np.diag(np.sqrt(r/(1-r))),r[::-1]
M={"plain":np.eye(36)}; M["lot"],r1=metric(*pa,Xp); M["product (fake)"],r2=metric(*pb,Xp-Xp.mean(0))
M["white"]=metric(np.arange(len(U)),np.arange(len(U)),Xp)[0]
ca=mates(u); M["ORACLE names"],_=metric(*ca,U)
if s==0: print("shared by lot-mates",r1[:8].round(2),"fake",r2[:8].round(2))
out=[]
for n,W in M.items():
    A,B=U@W,E@W; k=np.sqrt((A**2).sum(1).mean()); A,B=(A/k*6).astype("f4"),(B/k*6).astype("f4")
    for K in(30,100,300):
        for r in range(3):
            km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(A); m=km.transform(A).argmin(0)
            out.append((n,K,*f1(lin(U,u[m][km.labels_],E)),len(np.unique(u[m]))))
pickle.dump(out,open(f"w2_s{s}.pkl","wb")); print(s,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
