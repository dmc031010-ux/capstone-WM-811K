"""y19 CPU precheck: order / padding invariance, brute-force kNN, checkpoint on==off (loss, grads, BN stats)."""
import sys, os, copy, json, time
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE,"repo","scripts"))
from y19_ft import *
from y19_pointnet import EdgeConv, knn
torch.set_num_threads(4); t0=time.time(); d=torch.device("cpu"); R={}
P=Points(os.path.join(HERE,"runs","points_lab0_p0.05.npz"))
r0=np.random.default_rng(0); n=np.minimum(P.n_fail,512)
small=np.where(n[:P.n_lab]<17)[0][:4]; rows=np.concatenate([small,r0.choice(P.n_lab,18,replace=False),np.where(P.n_fail[:P.n_lab]>512)[0][:2]])
R["rows"]=len(rows); R["n_points"]=n[rows].tolist()
X,M,sc=P.batch(rows,d)
for k in (16,8):
    set_seed(0); m=PointNetY19(k=k); m.train(); m.head[2].p=0.
    for _ in range(2): m(X,M,sc)            # non-trivial BN stats
    m.eval()
    with torch.no_grad():
        a=m(X,M,sc)
        X2=X.clone()
        for b in range(len(rows)):
            c=int(M[b].sum()); X2[b,:c]=X[b,torch.randperm(c)]
        R[f"k{k}_order_maxdiff"]=float((m(X2,M,sc)-a).abs().max())
        pad=torch.full((len(rows),37,5),1e6); R[f"k{k}_pad_maxdiff"]=float((m(torch.cat([X,pad],1),torch.cat([M,torch.zeros(len(rows),37,dtype=torch.bool)],1),sc)-a).abs().max())
        R[f"k{k}_single_vs_batch"]=max(float((m(*P.batch(rows[b:b+1],d))-a[b]).abs().max()) for b in range(6))
    # checkpoint on/off
    out=[]
    for ck in (True,False):
        q=copy.deepcopy(m); q.train(); EdgeConv.ckpt=ck; y=torch.from_numpy(P.labels[rows]).long()
        l=F.cross_entropy(q(X,M,sc),y); l.backward()
        out.append((l.item(),{n_:p.grad.clone() for n_,p in q.named_parameters()},{n_:b.clone().float() for n_,b in q.named_buffers()}))
    EdgeConv.ckpt=True
    R[f"k{k}_ckpt_loss_diff"]=abs(out[0][0]-out[1][0])
    R[f"k{k}_ckpt_grad_maxdiff"]=max(float((out[0][1][z]-out[1][1][z]).abs().max()) for z in out[0][1])
    bd={z:float((out[0][2][z]-out[1][2][z]).abs().max()) for z in out[0][2]}
    R[f"k{k}_ckpt_bnstat_maxdiff"]=max(v for z,v in bd.items() if "num_batches" not in z)
    R[f"k{k}_ckpt_num_batches_diff"]=max(v for z,v in bd.items() if "num_batches" in z)
    # brute-force neighbour distances
    f=X[M][:,:2]; cnt=M.sum(1).tolist(); nb,ok=knn(f,cnt,k); s=0; bad=0
    for c in cnt:
        D=torch.cdist(f[s:s+c].double(),f[s:s+c].double()); D.fill_diagonal_(float("inf")); v=D.sort(1).values[:,:min(k,c-1)]
        g=(f[nb[s:s+c,:min(k,c-1)]]-f[s:s+c,None]).double().norm(dim=-1)
        bad+=int(((g-v).abs()>1e-5).sum()); bad+=int((ok[s:s+c].sum(1)!=min(k,c-1)).sum()); bad+=int(((nb[s:s+c]<s)|(nb[s:s+c]>=s+c))[ok[s:s+c]].sum()); s+=c
    R[f"k{k}_knn_bad"]=bad
R["params"]=sum(p.numel() for p in m.parameters())
# expected points in natural batches (memory driver)
smp=BalancedSampler(P.labels[:P.n_lab],0,power=0.); tot=[int(n[smp(256)].sum()) for _ in range(28*10)]
R["batch_points"]={"mean":float(np.mean(tot)),"max":max(tot)}; R["sec"]=round(time.time()-t0,1)
json.dump(R,open(os.path.join(HERE,"precheck_cpu.json"),"w"),indent=1); print(json.dumps(R,indent=1))
