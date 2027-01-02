"""Start from the sentence model's belief, spend questions on its mistakes. usage: fix.py <seed>"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="4"
import numpy as np,torch,warnings,sklearn.linear_model; warnings.filterwarnings("ignore")
from sklearn.cluster import KMeans
from peakmem import cap
sys.path.insert(0,"F:/umm_export/capstone-WM-811K"); import wafer.models,wafer.data; s=0
exec(open("headroom.py",encoding="utf-8").read().split("def f1(t)")[0].replace("cap(.85)","cap(1.9)")); torch.set_num_threads(4); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
from wafer.data import unpack2bit
PK=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); net=build_model("wmr131k_rzp",9); print(net.load_state_dict(torch.load(f"../../results/zero_label_code/sl_out/free_s{s}.pt",map_location="cpu",weights_only=True))); net.eval()
def prob(k):
    with torch.inference_mode(): return np.concatenate([net(to_input(unpack2bit(torch.from_numpy(PK[np.sort(k[a:a+256])].copy())))).softmax(1).numpy()[np.argsort(np.argsort(k[a:a+256]))] for a in range(0,len(k),256)])
ek=np.r_[np.flatnonzero(e!=8),np.random.default_rng(0).choice(np.flatnonzero(e==8),4000,replace=False)]; E,ei,e=E[ek],z["Ei"][ek],e[ek]
w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def mac(q): c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
def f1(t): return mac(LogisticRegression(C=1.,max_iter=150).fit(U[sub],np.r_[t,np.full(5000,8)],sample_weight=sw).predict(E))
B=prob(z["Ui"][i]); R={}; add=lambda k,x:R.setdefault(k,[]).append(x)
add("0 sentence model itself",mac(prob(ei).argmax(1))); z0=B.argmax(1); add("0 Z0 sentence names, linear",f1(z0)); print("name right on kept pool %.3f"%(z0==v).mean(),"per name",[round(float((z0==v)[v==c].mean()),2) for c in range(9)])
V=V.astype("f4"); D=np.sqrt(np.maximum((V**2).sum(1)[:,None]+(V**2).sum(1)[None]-2*V@V.T,0)).astype("f4")
def run(prior,K):
    h=np.median(np.partition(D[::8],len(V)//K,1)[:,len(V)//K]); G=np.exp(-.5*(D/h*1.5)**2); p=prior.copy(); ask=[]
    for _ in range(K):
        q=p/p.sum(1,keepdims=True); sc=G@((1-q.max(1)).astype("f4")); sc[ask]=-1; j=int(sc.argmax()); ask.append(j); p[:,v[j]]+=5*G[j]
    return p.argmax(1),ask
for K in(10,20,30):
    t,a=run(B.copy(),K); add(f"{K} N fix the sentence",f1(t)); nN=len(np.unique(v[a])); t,a=run(np.full_like(B,1/9),K); add(f"{K} U same, no sentence",f1(t)); print(K,"names asked N",nN,"U",len(np.unique(v[a])))
    for r in range(3):
        km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(V); m=km.transform(V).argmin(0); add(f"{K} A clusters",f1(v[m][km.labels_]))
        c=km.labels_; d=D[m][c,np.arange(len(V))]; t=z0.copy(); nr=d<np.array([np.median(d[c==q]) for q in range(K)])[c]; t[nr]=v[m][c][nr]; add(f"{K} ZA sentence + cluster answers",f1(t))
for k,x in R.items(): print(f"s{s}|{k}|%.1f|Scratch %.1f"%tuple(np.mean(x,0)))
print("%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
