import sys, os, json, time
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(H,"repo","scripts"))
from y19_ft import *
k=int(sys.argv[1]); out=sys.argv[2]; P=Points(os.path.join(H,"runs","points_lab0_p0.05.npz")); d=torch.device("cuda"); set_seed(0)
m=PointNetY19(k=k).to(d); o=torch.optim.AdamW(m.parameters(),lr=1e-3); sc=torch.amp.GradScaler(); s=BalancedSampler(P.labels[:P.n_lab],0,power=0.); r=np.random.default_rng(0); mp=0
for i in range(28):
    if i==4: torch.cuda.synchronize(); t=time.time()
    rr=s(256); X=P.batch(rr,d,r,True); mp=max(mp,int(X[1].sum())); o.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda",dtype=torch.float16): lg=m(*X)
    l=F.cross_entropy(lg.float(),torch.from_numpy(P.labels[rr]).to(d).long()); sc.scale(l).backward(); sc.step(o); sc.update()
torch.cuda.synchronize(); st=(time.time()-t)/24; t=time.time(); p=predict(m,P,P.val_rows[::6],d); ev=(time.time()-t)*6
R=dict(k=k,step_s=st,alloc_mb=torch.cuda.max_memory_allocated()/2**20,reserved_mb=torch.cuda.max_memory_reserved()/2**20,max_points=mp,epoch_s=28*st+ev,hours_per_seed=(28*st+ev)*90/3600,finite=bool(np.isfinite(p).all() and np.isfinite(l.item())))
json.dump(R,open(out,"w")); print(R)
