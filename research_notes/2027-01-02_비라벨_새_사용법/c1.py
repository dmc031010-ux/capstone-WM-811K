"""탐색: 모델이 비라벨에 붙이는 이름의 비율을 라벨 5%의 비율에 맞추면 숨긴 웨이퍼 점수가 오르는가. 절반 A에서 이름 없이 보정값을 구하고 절반 B에서 채점, 바꿔서 한 번 더. 학습 없음."""
import numpy as np; from sklearn.metrics import f1_score, confusion_matrix as CM
D="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"; O="../../results/unl_new/"; L=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
import glob,os; tr=np.setdiff1d(np.flatnonzero(L>=0),np.concatenate([np.load(D+"splits/random_va.npy"),np.load(D+"splits/random_te.npy")])); hid=np.setdiff1d(tr,np.concatenate([np.load(D+f"splits/random_lab_s{s}.npy") for s in range(3)])); y=L[hid]; out={}
def fit(z,q,soft):
    b=np.zeros(9)
    for _ in range(300):
        a=z+b; c=(np.exp(a-a.max(1,keepdims=True)) if soft else None); r=(c/c.sum(1,keepdims=True)).mean(0) if soft else np.bincount(a.argmax(1),minlength=9)/len(a)
        b+=.3*np.clip(np.log((q+1e-5)/(r+1e-5)),-1,1)
    return b-b[8]
for s in range(3):
    z=np.load(O+f"extrap_s{s}.npz")["full"].astype(np.float64); assert len(z)==len(y); ql=np.bincount(L[np.load(D+f"splits/random_lab_s{s}.npy")],minlength=9)/6919; qt=np.bincount(y,minlength=9)/len(y); h=np.random.default_rng(s).random(len(y))<.5
    w=ql**.5; lg=np.log(ql/(w/w.sum())); lg=lg-lg[8]
    def run(f):
        p=np.empty(len(y),int)
        for a in (h,~h): p[~a]=(z[~a]+f(z[a],y[a])).argmax(1)
        c=CM(y,p); print(s,"%-16s"%n,"%.4f"%f1_score(y,p,average="macro"),"S>n",c[6,8],"n>S",c[8,6]); return f1_score(y,p,average="macro")
    for n,f in {"그대로":lambda a,t:0*ql,"라벨 비율, 개수":lambda a,t:fit(a,ql,0),"라벨 비율, 확률":lambda a,t:fit(a,ql,1),"진짜 비율, 개수":lambda a,t:fit(a,qt,0),"0장 대조 t=.5":lambda a,t:.5*lg,"0장 대조 t=1":lambda a,t:lg,"0장 대조 t=1.5":lambda a,t:1.5*lg}.items(): out.setdefault(n,[]).append(run(f))
print({k:np.round(np.mean(v),4) for k,v in out.items()}); print({k:np.round((np.array(v)-out["그대로"])*100,2).tolist() for k,v in out.items()})
