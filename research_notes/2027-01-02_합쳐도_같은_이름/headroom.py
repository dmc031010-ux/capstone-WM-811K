"""Where are points lost at 10-30 questions? Diagnosis only, uses names as oracle. usage: headroom.py <seed>"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="2"
import numpy as np,warnings; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from peakmem import cap,peak
cap(.85); t0=time.time(); s=int(sys.argv[1]); SC="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
z=np.load(SC+f"y5_s{s}.npz"); U,E=z["U"],z["E"]; u,e=Y[z["Ui"]],Y[z["Ei"]]; mu,sd=U.mean(0),U.std(0)+1e-6; U=((U-mu)/sd).astype("f4"); E=((E-mu)/sd).astype("f4"); b=np.load(SC+"y5_blob.npy"); N=len(b)
rb=(b+np.random.default_rng(0).random(N)*.5).argsort().argsort()/N; i=np.flatnonzero(rb>=.8); V,v=U[i],u[i]; w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
g=np.random.default_rng(s); sub=np.r_[i,g.choice(np.flatnonzero(rb<.8),5000,replace=False)]; sw=np.r_[np.ones(len(i)),np.full(5000,(N-len(i))/5000)]
def f1(t):
    T=np.r_[t,np.full(5000,8)]; q=LogisticRegression(C=1.,max_iter=150).fit(U[sub],T,sample_weight=sw).predict(E); c=np.zeros((9,9)); np.add.at(c,(e,q),w); return 100*(2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9)).mean()
d2=lambda A,B:((A[:,None]-B[None])**2).sum(-1)
def near(m): return v[m][d2(V,V[m]).argmin(1)]
R={}; add=lambda k,x:R.setdefault(k,[]).append(x)
add("all named",f1(v)); print("names in kept pool",np.bincount(v,minlength=9))
for K in(10,20,30):
    for r in range(3):
        km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(V); a=km.labels_; m=km.transform(V).argmin(0); ask=v[m]
        add(f"{K} A plain",f1(ask[a])); add(f"{K} A names found",len(np.unique(ask)))
        mj=np.array([np.bincount(v[a==c],minlength=9).argmax() for c in range(K)]); add(f"{K} B same groups, majority name",f1(mj[a]))
        t=ask[a].copy(); miss=~np.isin(v,ask); t[miss]=v[miss]; add(f"{K} C missing names given free",f1(t))
        t=ask[a].copy(); ok=~miss; t[ok]=v[ok]; add(f"{K} D found names spread perfectly",f1(t))
        # oracle choice: one real wafer per name (near the name's own centres), extra questions to the biggest names
        cnt=np.zeros(9,int); pr=[c for c in range(9) if (v==c).any()]
        for q in range(K): cnt[pr[q%len(pr)]]+=1
        m=[]
        for c in pr:
            if cnt[c]: j=np.flatnonzero(v==c); m+=list(j[KMeans(min(cnt[c],len(j)),n_init=1,random_state=r).fit(V[j]).transform(V[j]).argmin(0)])
        add(f"{K} E ideal wafers, nearest spread",f1(near(np.array(m))))
for k,x in R.items(): print(f"s{s} {k:40s} {np.mean(x):.1f}")
print("%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
