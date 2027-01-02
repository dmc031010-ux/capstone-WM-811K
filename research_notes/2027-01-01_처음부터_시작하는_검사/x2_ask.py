"""Very few questions. Arms differ in which wafers are asked and how names spread; final reader is the same linear model on plain features. usage: x2_ask.py <seed>"""
import os,sys,time,warnings,pickle
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="3"
import numpy as np; warnings.filterwarnings("ignore")
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
cap(1.5); s=int(sys.argv[1]); t0=time.time(); Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
d=np.load(f"v1_r1_s{s}.npz"); x=np.load(f"x1_f{s}.npz"); u,e=Y[d["Ui"]],Y[d["Ei"]]; mu,sd=d["U"].mean(0),d["U"].std(0)+1e-6; z=lambda a:((a-mu)/sd).astype("f4"); U,E=z(d["U"]),z(d["E"]); N=len(U)
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.); out=[]
def f1(q):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def lin(t): return np.full(len(E),t[0]) if len(np.unique(t))==1 else LogisticRegression(C=1.,max_iter=100).fit(U,t).predict(E)
def km(A,k,r): q=KMeans(k,n_init=1,random_state=100*s+r,max_iter=40).fit(A); return q.labels_,q.transform(A).argmin(0)
def gate(S):                                       # real or chance? no names used. cut = 99% of chance twins lie below
    half=np.random.default_rng(0).permutation(N)%2; a=np.empty(N); b=np.empty(N)
    for h in(0,1):
        k=half!=h; c=HistGradientBoostingClassifier(max_iter=80,random_state=0).fit(np.r_[U[k],S[k]],np.r_[np.ones(k.sum()),np.zeros(k.sum())]); a[~k]=c.decision_function(U[~k]); b[~k]=c.decision_function(S[~k])
    return a>np.quantile(b,.99)
G={}
for n in("uni","rad"):
    S=z(x[n]); G[n]=gate(S)
    print(s,n,"kept %.3f"%G[n].mean(),"kept per name",[round(float(G[n][u==c].mean()),2) for c in range(9)],flush=True)
orc=u!=8
for K in(10,20,30):
    for r in range(4):
        def add(n,t,i): out.append((n,K,*f1(lin(t)),len(np.unique(u[i])),(u[i]==8).sum(),len(np.unique(i))))
        a,m=km(U,K,r); add("plain clusters",u[m][a],m)
        for n in G:
            D=np.c_[U,U-z(x[n])]; a,m=km(D,K,r); add(f"{n}: clusters + gap to twin",u[m][a],m)
        for n,g in list(G.items())+[("ORACLE none known",~~orc)]:
            i=np.flatnonzero(g); t=np.full(N,8); a,m=km(U[i],K,r); t[i]=u[i[m]][a]; add(f"{n}: rest = none for free",t,i[m])
            j=np.flatnonzero(~g); a,m=km(U[i],K-2,r); b,q=km(U[j],2,r); t=np.empty(N,int); t[i]=u[i[m]][a]; t[j]=u[j[q]][b]; add(f"{n}: 2 questions for rest",t,np.r_[i[m],j[q]])
pickle.dump(out,open(f"x2_s{s}.pkl","wb")); print(s,"%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
