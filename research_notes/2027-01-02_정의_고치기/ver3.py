"""ver3 (ResNet-18 SimCLR) on the same wafers: few names, and the real 5%-label model."""
from common import *
import json
sys.path.insert(0,ROOT+"/scripts"); from scripts.run_dp_kd_resnet18_ver3 import build_resnet18_1ch
def feat(m,k,bs=512):
    X=packed(k); o=[]
    with torch.inference_mode():
        for a in range(0,len(X),bs): o.append(m(to_input(unpack2bit(X[a:a+bs].to(DEV)))).float().cpu().numpy())
    return np.concatenate(o)
R=[]
for s in map(int,sys.argv[1:]):
    z=Pool(s); m=build_resnet18_1ch(); sd=torch.load(C+f"ver3/runs/resnet18/p0.05/seed{s if s<2 else 0}/simclr_random_cut_e50.pt",map_location="cpu",weights_only=True); r=m.load_state_dict({k:v for k,v in sd.items() if not k.startswith("fc.")},strict=False); print(s,r.missing_keys,len(r.unexpected_keys)); m.fc=torch.nn.Identity(); m.to(DEV).eval()
    U,E=feat(m,z.Ui),feat(m,z.Ei); mu,sd_=U.mean(0),U.std(0)+1e-6; U=((U-mu)/sd_).astype("f4"); E=((E-mu)/sd_).astype("f4")
    ft=build_resnet18_1ch(); ft.load_state_dict(torch.load(ROOT+f"/results/dp_kd_resnet18_ver3/p0.05/seed{s}/ver3_r18_simclr_best.pt",map_location="cpu",weights_only=True)); ft.to(DEV).eval(); q=feat(ft,z.Ei).argmax(1); R.append((s,6919,"ver3, 5% labels, fine-tuned",z.score(q)[0])); R.append((s,6919,"ver3, 5% labels + blob rule",z.score(np.where(z.small,8,q))[0]))
    for K in(10,30,300):
        for rep in range(1):
            for nm,idx in(("ver3 clusters",np.arange(len(U))),("ver3 filter + clusters",z.i)):
                V=U[idx]; km=KMeans(K,n_init=1,random_state=10*s+rep,max_iter=20).fit(V); d=km.transform(V).argmin(0); t=np.full(len(U),8); t[idx]=z.u[idx[d]][km.labels_]
                R.append((s,K,nm,z.score(LogisticRegression(C=1.,max_iter=100).fit(U[z.sub],t[z.sub],sample_weight=z.sw).predict(E))[0]))
    print(s,flush=True)
json.dump(R,open(OUT+f"ver3_{sys.argv[1]}.json","w"))
for key in sorted({(k,n) for _,k,n,_ in R}): x=[np.mean([v for s,k,n,v in R if (k,n)==key and s==q]) for q in map(int,sys.argv[1:])]; print(key,"%.1f"%np.mean(x),np.round(x,1))
