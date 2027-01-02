"""Y5와 같은 채점. usage: eval_half.py <seed> <이름=파일이름앞부분> ...   예: eval_half.py 0 R1=diegrid_similar_die H=half_H"""
import os,sys,time,warnings,json
os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="4"
import numpy as np,torch; warnings.filterwarnings("ignore")
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[os.path.dirname(os.path.dirname(HERE)),HERE]
from peakmem import cap,peak
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from wafer.models import build_model,to_input
from wafer.data import unpack2bit
torch.set_num_threads(4); cap(2.5); s=int(sys.argv[1]); C="F:/umm_export/umm_models/wafer_cache/"; SC="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"
Y=np.load(C+"wm811k_labels.npy"); z=np.load(SC+"y5_s0.npz"); iu,ie=z["Ui"],z["Ei"]; u,e=Y[iu],Y[ie]; b=np.load(SC+"y5_blob.npy"); N=len(u); P=np.load(C+"wm811k_96_packed.npy",mmap_mode="r")
i=np.flatnonzero((b+np.random.default_rng(0).random(N)*.5).argsort().argsort()/N>=.8); w=np.where(e==8,(u==8).sum()/(u!=8).sum()*(e!=8).sum()/(e==8).sum(),1.)
def feat(f):
    m=build_model("wmr131k_rzp",9); m.fc=torch.nn.Identity(); r=m.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/{f}_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r.missing_keys; m.eval()
    with torch.inference_mode(): return [np.concatenate([m(to_input(unpack2bit(torch.from_numpy(np.array(P[ix[a:a+256]]))))).numpy() for a in range(0,len(ix),256)]) for ix in(iu,ie)]
def f1(q):
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f.mean(),100*f[6]
R={}
for a in sys.argv[2:]:
    n,f=a.split("="); U,E=feat(f); mu,sd=U.mean(0),U.std(0)+1e-6; U,E=((U-mu)/sd).astype("f4"),((E-mu)/sd).astype("f4"); lin=lambda t:LogisticRegression(C=1.,max_iter=100).fit(U,t).predict(E); R[n]={"ceiling":f1(lin(u))}
    for K in(10,20,30):
        v=[]
        for r in range(6):
            k=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(U[i]); m=k.transform(U[i]).argmin(0); t=np.full(N,8); t[i]=u[i[m]][k.labels_]; v.append(f1(lin(t)))
        R[n][K]=np.mean(v,0).tolist()+[x[0] for x in v]
    print(s,n,"ceiling %.1f |"%R[n]["ceiling"][0]," ".join(f"{K}: F1 {R[n][K][0]:.1f} Scr {R[n][K][1]:.1f} |" for K in(10,20,30)),"%.2fGB"%peak()[0],flush=True)
o=os.path.join(HERE,f"eval_s{s}.json"); old=json.load(open(o)) if os.path.exists(o) else {}; old.update(R); json.dump(old,open(o,"w"),default=float)
