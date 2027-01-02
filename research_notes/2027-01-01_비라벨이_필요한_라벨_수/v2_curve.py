"""How much do unlabelled wafers add as labels shrink? Frozen features, Macro F1 on hidden wafers (natural weights). usage: v2_curve.py <seed>
z-lin: 0 unlabelled at all | r1-lin: unlabelled only in pretraining | *-em: also 24k unlabelled wafers at classifier time (soft self-training)."""
import os, sys, time, warnings
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from peakmem import cap
cap(1.5); s=int(sys.argv[1]); t0=time.time(); L=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); D={n:np.load(f"v1_{n}_s{s}.npz") for n in("r1","z")}; y=L[D["r1"]["Li"]]; e=L[D["r1"]["Ei"]]; assert (D["r1"]["Ei"]==D["z"]["Ei"]).all() and (D["r1"]["Li"]==D["z"]["Li"]).all()
import sys as _s; _s.path.insert(0,"F:/umm_export/capstone-WM-811K")
U=L[D["r1"]["Ui"]]; w=np.where(e==8,(U==8).sum()/(U!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def f1(q):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); return 100*(2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9)).mean()
def fit(X,t,sw=None): return LogisticRegression(C=1.,max_iter=200).fit(X,t,sample_weight=sw)
rng=np.random.default_rng(s); pri=np.bincount(y,minlength=9)/len(y)   # class shares assumed known, same for every arm
def pred(m,X): return np.log(m.predict_proba(X)+1e-12)+np.log(pri)
out=[]
for k in(1,3,10,30,0):
    for r in range(1 if k==0 else 6):
        ix=np.arange(len(y)) if k==0 else np.concatenate([rng.permutation(np.flatnonzero(y==c))[:k] for c in range(9)]); R=[]
        for n in("z","r1"):
            d=D[n]; mu,sd=d["L"].mean(0),d["L"].std(0)+1e-6; X,V,E=((d[a]-mu)/sd for a in("L","U","E")); n_c=np.bincount(y[ix],minlength=9); m=fit(X[ix],y[ix],1/n_c[y[ix]]*n_c.mean()); R.append(f1(pred(m,E).argmax(1)))
            for _ in range(3):
                q=pred(m,V); q=np.exp(q-q.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); h=q.argmax(1); cf=q.max(1); ps=[]
                for c in range(9):
                    j=np.flatnonzero(h==c); ps.append(j[np.argsort(-cf[j])][:max(1,min(len(j)//2,300))])
                j=np.concatenate(ps); tt=np.r_[y[ix],h[j]]; nc=np.bincount(tt,minlength=9); sw=np.r_[np.ones(len(ix))*max(1,len(j)/len(ix)),np.ones(len(j))]; tot=np.bincount(tt,sw,9); m=fit(np.r_[X[ix],V[j]],tt,sw/tot[tt]*tot.mean())
            R.append(f1(pred(m,E).argmax(1)))
        out.append([k]+R)
out=np.array(out); np.save(f"v2_s{s}.npy",out); print(s,"%.0fs"%(time.time()-t0))
