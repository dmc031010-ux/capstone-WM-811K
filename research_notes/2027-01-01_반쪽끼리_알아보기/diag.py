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
    c=np.zeros((9,9)); np.add.at(c,(e,q),w); f=2*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return 100*f
R={}
# 진단: 이름별 점수, 두 특징을 이으면 오르는가 (모델 둘이라 후보가 아님)
X={"R1":feat("diegrid_similar_die"),"H":feat("half_H")}; Zs={}
for n,(U,E) in X.items(): mu,sd=U.mean(0),U.std(0)+1e-6; Zs[n]=[((a-mu)/sd).astype("f4") for a in(U,E)]
Zs["R1+H"]=[np.c_[Zs["R1"][k],Zs["H"][k]] for k in(0,1)]; print("names: Center Donut Edge-Loc Edge-Ring Loc Random Scratch Near-full none",flush=True)
for n,(U,E) in Zs.items():
    lin=lambda t:LogisticRegression(C=1.,max_iter=150).fit(U,t).predict(E); f=f1(lin(u)); print(n,"all names known: %.1f"%f.mean(),f.round(0))
    for K in(10,20,30):
        v=[]
        for r in range(6): k=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(U[i]); m=k.transform(U[i]).argmin(0); t=np.full(N,8); t[i]=u[i[m]][k.labels_]; v.append(f1(lin(t)))
        v=np.array(v); print("  ",K,"%.1f"%v.mean(),"without Scratch %.1f"%np.delete(v,6,1).mean(),flush=True)
