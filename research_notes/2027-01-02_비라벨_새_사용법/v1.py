"""비라벨만 보고 잰 값이 모델의 진짜 점수(숨긴 웨이퍼)를 맞히는가. CPU, 학습 없음."""
import sys, glob, json, os; R="F:/umm_export/capstone-WM-811K/"; sys.path[:0]=[R,R+"research_notes/문장으로 결함 가르치기/code"]
import numpy as np, torch, pick as P; from pick import wm, load_net; from scipy.stats import spearmanr
torch.set_num_threads(6); LB=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); fr=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
i=np.sort(np.random.default_rng(7).choice(np.flatnonzero((LB<0)&(fr>=.02)),3000,replace=False))
U=P.unpack2bit(torch.from_numpy(np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r")[i].reshape(-1,96,24)))
V=[U,torch.rot90(U,1,(-2,-1)),torch.flip(U,(-1,))]; rows=[]; names=["뒤집기 불일치","불확실도","여유 작음 비율","none 비율","Scratch 비율"]
for f in sorted(glob.glob(R+"results/unl_new/*_s*.json")):
    b=f[:-5]; s=int(b[-1]); r=json.load(open(f)); m=load_net(b+".pt","cpu"); m.eval()
    with torch.no_grad(): p=torch.stack([torch.cat([m(wm.to_input(x)).softmax(1) for x in v.split(500)]) for v in V])
    a=p.argmax(2); t=p[0].topk(2,1).values
    q=[((a[1:]!=a[0]).float().mean()).item(),-(p[0]*p[0].clamp(min=1e-9).log()).sum(1).mean().item(),((t[:,0]-t[:,1])<.5).float().mean().item(),(a[0]==8).float().mean().item(),(a[0]==6).float().mean().item()]
    rows.append((os.path.basename(b),s,r["hidden"]["all"]["macro_f1"],r["val"]["all"]["macro_f1"],*q)); print(rows[-1][0],np.round(rows[-1][2:],4).tolist(),flush=True)
Z=np.array([x[2:] for x in rows]); S=np.array([x[1] for x in rows]); N=np.array([x[0] for x in rows])
ok=(S==0)&~np.isin(N,["forget_s0","talk_s0","veto_s0"])
for n,q in (("시드 0 전부",S==0),("시드 0, 크게 진 셋 빼고",ok)):
    print(n,int(q.sum()),"Val과 %.2f"%spearmanr(Z[q,0],Z[q,1])[0],{k:round(float(spearmanr(Z[q,0],Z[q,2+j])[0]),2) for j,k in enumerate(names)})
