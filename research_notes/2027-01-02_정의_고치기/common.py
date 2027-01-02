"""Shared: hidden pool, scoring, relearn step. Same pool and scoring as ../2027-01-02_합쳐도_같은_이름/fix.py"""
import os,sys; os.environ.setdefault("OMP_NUM_THREADS","4"); os.environ.setdefault("OPENBLAS_NUM_THREADS","4")
import numpy as np,torch,warnings,importlib.util; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from scipy.ndimage import label
ROOT="F:/umm_export/capstone-WM-811K"; sys.path[:0]=[ROOT]
from wafer.models import build_model,to_input
from wafer.data import unpack2bit
from wafer import augment as A, die_grid as G
C="F:/umm_export/umm_models/wafer_cache/"; SC="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; CODE=ROOT+"/research_notes/문장으로 결함 가르치기/code/"; FREE=ROOT+"/results/zero_label_code/sl_out/"; OUT=ROOT+"/results/rule_edit/"; os.makedirs(OUT,exist_ok=True)
Y=np.load(C+"wm811k_labels.npy"); PK=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); DEV=torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET=[8,6,4,2,0,1,3,5,7]; NAMES=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]; sh=np.array([0,2,4,6])
def packed(k): o=np.argsort(k); r=np.empty((len(k),)+PK.shape[1:],"u1"); r[o]=PK[np.asarray(k)[o]]; return torch.from_numpy(r)
def cells(k):
    M=((PK[k][:,:,None]>>sh)&3).reshape(96,96); H,W=min(HW[k,0],96),min(HW[k,1],96); return M[np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W))]
def blob(k):
    f=cells(k)==2
    if not f.any(): return 0
    L,_=label(f,np.ones((3,3))); return np.bincount(L.ravel())[1:].max()
class Pool:
    def __init__(z,s):
        d=np.load(SC+f"y5_s{s}.npz"); b=np.load(SC+"y5_blob.npy"); N=len(b); z.Ui,Ei=d["Ui"],d["Ei"]; u,e=Y[z.Ui],Y[Ei]; z.mu,z.sd=d["U"].mean(0),d["U"].std(0)+1e-6
        rb=(b+np.random.default_rng(0).random(N)*.5).argsort().argsort()/N; z.i=np.flatnonzero(rb>=.8); z.sub=np.r_[z.i,np.random.default_rng(s).choice(np.flatnonzero(rb<.8),5000,replace=False)]; z.sw=np.r_[np.ones(len(z.i)),np.full(5000,(N-len(z.i))/5000)]
        k=np.r_[np.flatnonzero(e!=8),np.random.default_rng(0).choice(np.flatnonzero(e==8),4000,replace=False)]; z.e,z.Ei,z.ek=e[k],Ei[k],k; z.w=np.where(z.e==8,(u==8).sum()/(u!=8).sum()*(z.e!=8).sum()/(z.e==8).sum(),1.)
        z.U,z.E=((d["U"]-z.mu)/z.sd).astype("f4"),((d["E"][k]-z.mu)/z.sd).astype("f4"); z.u=u; z.v=u[z.i]; z.kept=z.Ui[z.i]
        f=OUT+"eblob.npy"
        if not os.path.exists(f): np.save(f,[blob(q) for q in z.Ei])
        z.small=np.load(f)<14; assert len(z.small)==len(z.Ei)
    def score(z,q): c=np.zeros((9,9)); np.add.at(c,(z.e,q),z.w); f=200*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return f.mean(),f
    def relearn(z,t,U=None,E=None): U,E=(z.U,z.E) if U is None else (U,E); return LogisticRegression(C=1.,max_iter=300).fit(U[z.sub],np.r_[t,np.full(5000,8)],sample_weight=z.sw).predict(E)
@torch.inference_mode()
def prob(net,k,bs=512): X=packed(k); net.eval(); return np.concatenate([net(to_input(unpack2bit(X[a:a+bs].to(DEV)))).softmax(1).cpu().numpy() for a in range(0,len(X),bs)])
def load_free(path): m=build_model("wmr131k_rzp",9); m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)); return m.to(DEV).eval()
def choose(z,B,s,K=10): w=1-B.max(1); return KMeans(K,n_init=3,random_state=s).fit(z.U[z.i],sample_weight=w+1e-6).transform(z.U[z.i]).argmin(0)
