"""Start from the sentence model's belief, spend questions on its mistakes. usage: fix.py <seed>"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="3"
import numpy as np,torch,warnings,sklearn.linear_model; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from peakmem import cap
sys.path.insert(0,"F:/umm_export/capstone-WM-811K"); import wafer.models,wafer.data; s=0
exec(open("headroom.py",encoding="utf-8").read().split("def f1(t)")[0].replace("cap(.85)","cap(1.9)")); torch.set_num_threads(3); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
from wafer.data import unpack2bit
PK=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); net=build_model("wmr131k_rzp",9); print(net.load_state_dict(torch.load(f"../../results/zero_label_code/sl_out/free_s{s}.pt",map_location="cpu",weights_only=True))); net.eval()
def prob(k):
    with torch.inference_mode(): return np.concatenate([net(to_input(unpack2bit(torch.from_numpy(PK[np.sort(k[a:a+64])].copy())))).softmax(1).numpy()[np.argsort(np.argsort(k[a:a+64]))] for a in range(0,len(k),64)])
ek=np.r_[np.flatnonzero(e!=8),np.random.default_rng(0).choice(np.flatnonzero(e==8),4000,replace=False)]; E,ei,e=E[ek],z["Ei"][ek],e[ek]
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def mac(q): c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def f1(t): return mac(LogisticRegression(C=1.,max_iter=150).fit(U[sub],np.r_[t,np.full(5000,8)],sample_weight=sw).predict(E))

from scipy.ndimage import label
HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); sh=np.array([0,2,4,6])
def blob(k):
    M=((PK[k][:,:,None]>>sh)&3).reshape(96,96); H,W=min(HW[k,0],96),min(HW[k,1],96); f=M[np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W))]==2
    if not f.any(): return 0
    L,_=label(f,np.ones((3,3))); return np.bincount(L.ravel())[1:].max()
small=np.array([blob(k) for k in ei])<14; B=prob(z["Ui"][sub]); t=B.argmax(1); n=len(i); pe=prob(ei).argmax(1); pz=np.where(small,8,pe)
def lin(X,T,sw): return LogisticRegression(C=1.,max_iter=150).fit(X,T,sample_weight=sw).predict(E)
t4=np.r_[t[:n],np.full(5000,8)]; q3=lin(U[sub],t,sw); q4=lin(U[sub],t4,sw)
for k,q in (("1 sentence model",pe),("2 + rule at test",pz),("3 relearn on pool, no filter",q3),("4 Z0 filter + relearn",q4),("5 Z0 + rule at test",np.where(small,8,q4))):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=100*2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); print(f"s{s} {k:30s} {f.mean():.1f} | "+" ".join("%.0f"%x for x in f))
print("%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
