"""Does the union of two wafers tell whether they share a name, beyond their distance? CPU, no training."""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="4"
import numpy as np, torch
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from peakmem import cap,peak
torch.set_num_threads(4); cap(2.5); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
NP=int(os.environ.get("NP","6000")); t0=time.time(); C="F:/umm_export/umm_models/wafer_cache/"; SC="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
Y=np.load(C+"wm811k_labels.npy"); P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); b=np.load(SC+"y5_blob.npy")
N=len(b); rb=(b+np.random.default_rng(0).random(N)*.5).argsort().argsort()/N; top=np.flatnonzero(rb>=.8); sh=np.array([0,2,4,6]); p=np.arange(96)*2+1
def full(i): return ((P[i][:,:,None]>>sh)&3).reshape(96,96).astype("u1")
def union(i,j,g=None):
    H,W=min(HW[i,0],96),min(HW[i,1],96); ix=np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W)); a=full(i)[ix]; c=full(j)[ix]; ok=a>0; f=(c==2)&ok
    if g is not None: q=np.flatnonzero(ok); n=f.sum(); f=np.zeros_like(f); f.ravel()[g.choice(q,n,replace=False)]=True
    a=a.copy(); a[f]=2; return a[np.ix_((p*H)//192,(p*W)//192)]
for s in range(3):
    z=np.load(SC+f"y5_s{s}.npz"); U=z["U"]; iu=z["Ui"][top]; y=Y[iu]; mu,sd=U.mean(0),U.std(0)+1e-6; F=((U-mu)/sd).astype("f4")[top]; g=np.random.default_rng(s)
    nn=NearestNeighbors(n_neighbors=11).fit(F); d,k=nn.kneighbors(F); den=d[:,1:].mean(1)
    A=np.repeat(np.arange(len(F)),10); B=k[:,1:].ravel(); q=g.choice(len(A),min(NP,len(A)),replace=False); A,B=A[q],B[q]; same=(y[A]==y[B]).astype(int)
    m=build_model("wmr131k_rzp",9); m.fc=torch.nn.Identity(); r=m.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/diegrid_similar_die_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r.missing_keys; m.eval()
    def enc(X):
        with torch.inference_mode(): return (np.concatenate([m(to_input(torch.from_numpy(X[a:a+256])[:,None])).numpy() for a in range(0,len(X),256)])-mu)/sd
    chk=np.abs(enc(np.stack([full(i) for i in iu[:64]]))-F[:64]).max(); assert chk<.05,chk
    dd=lambda u,v:np.linalg.norm(u-v,axis=1)
    def sc(G):
        e,ki=nn.kneighbors(G.astype("f4"),n_neighbors=8); bad=(ki==A[:,None])|(ki==B[:,None]); e=np.where(bad,np.nan,e); return np.c_[dd(G,F[A])+dd(G,F[B]),dd(G,(F[A]+F[B])/2),np.nanmean(e,1)]
    T=sc(enc(np.stack([union(iu[a],iu[c]) for a,c in zip(A,B)]))); S=sc(enc(np.stack([union(iu[a],iu[c],g) for a,c in zip(A,B)])))
    base=np.c_[dd(F[A],F[B]),den[A],den[B]]; fold=g.integers(0,5,len(F))
    def auc(X,sel):
        X=np.log(X+1e-3); X=(X-X.mean(0))/X.std(0); o=np.full(len(A),np.nan)
        for h in range(5):
            tr=(fold[A]!=h)&(fold[B]!=h)&sel; te=(fold[A]==h)&sel; o[te]=LogisticRegression(max_iter=500).fit(X[tr],same[tr]).predict_proba(X[te])[:,1]
        return roc_auc_score(same[sel],o[sel])
    for nm,sel in(("all pairs",np.ones(len(A),bool)),("both defects",(y[A]!=8)&(y[B]!=8))):
        print(f"s{s} {nm:12s} n={sel.sum()} same={same[sel].mean():.3f} | base {auc(base,sel):.3f} union {auc(np.c_[base,T],sel):.3f} shuffled {auc(np.c_[base,S],sel):.3f} | alone: dist {roc_auc_score(same[sel],-base[sel,0]):.3f} union "+" ".join(f"{roc_auc_score(same[sel],-T[sel,c]):.3f}" for c in range(3)),flush=True)
    print("  %.0fs %.2fGB"%(time.time()-t0,peak()[0]),flush=True)
