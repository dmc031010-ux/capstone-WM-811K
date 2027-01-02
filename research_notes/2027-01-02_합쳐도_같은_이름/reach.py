"""Ask the K wafers whose name-preserving variants explain the unlabeled pool. usage: reach.py <seed>"""
import os,sys,time; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="3"
import numpy as np,torch,warnings; warnings.filterwarnings("ignore")
from scipy.ndimage import binary_dilation,label
from sklearn.cluster import KMeans,AgglomerativeClustering
from peakmem import cap
src=open("headroom.py").read().split("R={};")[0].replace("cap(.85)","cap(1.6)"); exec(src)
torch.set_num_threads(3); sys.path.insert(0,"F:/umm_export/capstone-WM-811K")
from wafer.models import build_model,to_input
C="F:/umm_export/umm_models/wafer_cache/"; PK=np.load(C+"wm811k_96_packed.npy",mmap_mode="r"); HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); iu=z["Ui"][i]; sh=np.array([0,2,4,6]); p=np.arange(96)*2+1
m0=build_model("wmr131k_rzp",9); m0.fc=torch.nn.Identity(); r0=m0.load_state_dict(torch.load(C+f"ver3/runs/wmr131k_rzp/p0.05/seed{s}/diegrid_similar_die_wmr131k_rzp_e50.pt",map_location="cpu",weights_only=True),strict=False); assert not r0.missing_keys; m0.eval()
def enc(X):
    with torch.inference_mode(): return ((np.concatenate([m0(to_input(torch.from_numpy(X[a:a+256])[:,None])).numpy() for a in range(0,len(X),256)])-mu)/sd).astype("f4")
full=lambda k:((PK[k][:,:,None]>>sh)&3).reshape(96,96).astype("u1")
def variants(k,n=24):
    M=full(k); H,W=min(HW[k,0],96),min(HW[k,1],96); cy=((2*np.arange(H)+1)*96)//(2*H); cx=((2*np.arange(W)+1)*96)//(2*W); ok=M[np.ix_(cy,cx)]>0; o=[M]
    yy,xx=(cy+.5-48)[:,None],(cx+.5-48)[None]
    for _ in range(n-1):
        t=g.uniform(0,2*np.pi); fl=g.choice([-1,1]); a=np.cos(t)*yy-np.sin(t)*xx*fl; b_=np.sin(t)*yy+np.cos(t)*xx*fl
        f=(M[np.clip((a+48).astype(int),0,95),np.clip((b_+48).astype(int),0,95)]==2)&ok
        if g.random()<.3:
            L,_=label(f,np.ones((3,3)))
            if L.max(): f|=binary_dilation(L==np.bincount(L.ravel())[1:].argmax()+1)&ok
        f&=g.random(f.shape)<g.uniform(.7,1); f|=(g.random(f.shape)<g.uniform(0,.03))&ok
        o.append((ok.astype("u1")+f)[np.ix_((p*H)//192,(p*W)//192)])
    return np.stack(o)
assert np.abs(enc(np.stack([full(k) for k in iu[:32]]))-V[:32]).max()<.05
cand=np.unique(KMeans(300,n_init=1,random_state=s,max_iter=20).fit(V).transform(V).argmin(0))
Q=np.concatenate([variants(iu[c]) for c in cand]); Z=enc(Q).reshape(len(cand),24,-1); del Q
V2=(V**2).sum(1)[None]; D1=np.empty((len(cand),len(V)),"f4"); D0=D1.copy()
for c in range(len(cand)):
    x=np.sqrt(np.maximum(V2+(Z[c]**2).sum(1)[:,None]-2*Z[c]@V.T,0)); D1[c]=x.min(0); D0[c]=x[0]
print("s%d variant spread %.2f | pool nearest %.2f | %.0fs"%(s,np.median(np.linalg.norm(Z[:,1:]-Z[:,:1],axis=2)),np.median(D0.min(0)),time.time()-t0))
def cover(D,K,q):
    def gre(rho):
        S=D<rho; un=np.ones(len(V),bool); pk=[]
        for _ in range(K): n=(S&un).sum(1); c=n.argmax(); pk.append(c); un&=~S[c]
        return pk,1-un.mean()
    lo,hi=0.,float(D.max())
    for _ in range(14):
        md=(lo+hi)/2; lo,hi=(lo,md) if gre(md)[1]>=q else (md,hi)
    return np.array(gre(hi)[0])
R={}
def add(k,t,ask): R.setdefault(k,[]).append((f1(t),len(np.unique(ask))))
for K in(10,20,30):
    a=AgglomerativeClustering(K).fit_predict(V); cs=np.array([V[a==c].mean(0) for c in range(K)]); md=np.array([np.where(a==c,d2(V,cs[c:c+1])[:,0],9e9).argmin() for c in range(K)]); add(f"{K} W ward",v[md][a],v[md])
    for r in range(3):
        km=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(V); m=km.transform(V).argmin(0); add(f"{K} A clusters",v[m][km.labels_],v[m])
        h=np.random.default_rng(r).permutation(len(cand))[:200]
        for nm,D in(("P plain reach",D0[h]),("N variant reach",D1[h])):
            for q in(.95,.99): k=cover(D,K,q); w_=v[cand[h][k]]; add(f"{K} {nm} {q}",w_[D[k].argmin(0)],w_)
        k=[int(np.random.default_rng(r).integers(len(V)))]; dm=d2(V,V[k])[:,0]
        while len(k)<K: k.append(int(dm.argmax())); dm=np.minimum(dm,d2(V,V[k[-1:]])[:,0])
        add(f"{K} F farthest",near(np.array(k)),v[k])
for k,x in R.items(): print(f"s{s}|{k}|%.1f|%.1f"%tuple(np.mean(x,0)))
print("%.0fs %.2fGB"%(time.time()-t0,peak()[0]))
