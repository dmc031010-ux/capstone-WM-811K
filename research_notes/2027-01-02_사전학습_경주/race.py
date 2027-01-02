"""One SSL run + few-label scoring. usage: race.py <method> <seed> ; env STEPS, ARCH, NPOOL, TAG"""
from common import *
import json,time,math,torch.nn as nn,torch.nn.functional as F
MN,s=sys.argv[1],int(sys.argv[2]); LAB,FEW=MN.endswith("lab"),MN.endswith("few"); PICK=MN[-3:] if MN[-3:] in("orc","clu","sur") else ""; M=MN[:-3] if LAB or FEW or PICK else MN; STEPS=int(os.environ.get("STEPS","4000")); ARCH=os.environ.get("ARCH","wmr131k_rzp"); NPOOL=int(os.environ.get("NPOOL","100000")); TAG=os.environ.get("TAG",""); BS=int(os.environ.get("BS","256")); K=4; t0=time.time()
def draw(u,seed,n,d): g=np.random.default_rng([seed,n,d]); return np.concatenate([g.permutation(np.flatnonzero(u==c))[:n] for c in range(9)])
def labeled():
    """zero-unlabeled control (method name + "lab"): that seed's labeled 5% wafers, same >=2% filter, repeated"""
    from wafer.data import WM811K
    d=object.__new__(WM811K); d.labels=Y; d.train,d.val,d.test=d._split(0); k=np.sort(d.labeled_subset(.05,s)); q=np.load(SC+f"y5_s{s}.npz"); assert len(k)==6919 and not np.isin(k,np.r_[q["Ui"],q["Ei"],d.val,d.test]).any()
    v=(PK[k][...,None]>>sh.astype("u1"))&3; fr=(v==2).sum((1,2,3))/np.maximum((v>0).sum((1,2,3)),1); k=k[fr>=.02]; print("zero-unlabeled pool",len(k),"defects",(Y[k]!=8).sum(),flush=True); return k
def flat(c,k):
    """resample len(k) wafers so that every group in c is seen equally often"""
    n=np.bincount(c); w=1./n[c]; g=np.sort(np.random.default_rng([s,77]).choice(len(k),NPOOL,p=w/w.sum())); print(MN,"groups",(n>0).sum(),"sizes",np.sort(n[n>0])[[0,-1]],"unique wafers",len(np.unique(g)),flush=True); return k[g]
@torch.no_grad()
def excess(k):
    """how far from chance: failing neighbour pairs on the die grid against 8 chance twins with the same count (z score)"""
    import ssl_dierg, common_novel as N; o=[]
    for a in range(0,len(k),512):
        hw=G.drawing_grid(torch.from_numpy(HW[k[a:a+512],:2].astype(np.int64)).to(DEV),"die").clamp(max=96); v=N.center_grid(unpack2bit(packed(k[a:a+512]).to(DEV)),hw); ok,f=v>.5,v>1.5; n=f.sum((1,2)); P=lambda q:sum((q[:,max(0,y):96+min(0,y),max(0,x):96+min(0,x)]&q[:,max(0,-y):96+min(0,-y),max(0,-x):96+min(0,-x)]).sum((1,2)) for y,x in((0,1),(1,0),(1,1),(1,-1))).float()
        T=torch.stack([P(N.rad_chance(n,ok,hw)) for _ in range(8)]); o.append(((P(f)-T.mean(0))/(T.std(0)+1)).cpu().numpy())
    return np.concatenate(o)
def choose_pool():
    if PICK=="orc": z=Pool(s); return flat(z.u,z.Ui)
    k=plain()
    if PICK=="clu":
        from sklearn.cluster import MiniBatchKMeans
        e,_=encoder(); e.load_state_dict(torch.load(OUT+f"{ARCH}_rgv1_s{s}_4000.pt",map_location="cpu",weights_only=True)["enc"]); e.to(DEV).eval()
        with torch.no_grad(): f=np.concatenate([e(to_input(unpack2bit(q.to(DEV)))).float().cpu().numpy() for q in packed(k).split(512)])
        f=(f-f.mean(0))/(f.std(0)+1e-6); return flat(MiniBatchKMeans(100,n_init=3,batch_size=4096,random_state=s).fit_predict(f),k)
    x=np.log1p(np.maximum(excess(k),0)); print("excess quantiles",np.quantile(x,[0,.25,.5,.75,.95,1]).round(2)); return flat(np.minimum((x/np.quantile(x,.999)*20).astype(int),19),k)
def pool():
    if PICK: return choose_pool()
    if LAB: return labeled()
    if FEW: z=Pool(s); k=np.sort(z.Ui[draw(z.u,s,33,0)]); print("pool = the 33 x 9 labeled wafers of draw 0:",len(k),"defects",(Y[k]!=8).sum(),flush=True); assert 250<len(k)<=297; return k
    return plain()
def plain():
    f=OUT+f"pool_s{s}_{NPOOL}.npy"
    if os.path.exists(f): return np.load(f)
    lut=np.array([[(b>>q)&3 for q in(0,2,4,6)] for b in range(256)]); nf,nd=(lut==2).sum(1).astype("u1"),(lut>0).sum(1).astype("u1"); un=np.flatnonzero(Y<0); un=un if NPOOL==100000 else un[:20000]; fr=np.empty(len(un))
    for a in range(0,len(un),20000): b=PK[un[a:a+20000]]; fr[a:a+20000]=nf[b].sum((1,2),dtype=float)/np.maximum(nd[b].sum((1,2),dtype=float),1)
    k=np.sort(np.random.default_rng(s).choice(un[fr>=.02],NPOOL,replace=False)); np.save(f,k); return k
def encoder():
    if ARCH=="resnet18":
        from scripts.run_dp_kd_resnet18_ver3 import build_resnet18_1ch; m=build_resnet18_1ch()
    else: m=build_model(ARCH,9)
    d=m.fc.in_features; m.fc=nn.Identity(); return m,d
light=lambda x:A.noise(A.hflip(A.rotate(x)),.01)
cut=lambda x:A.strong(A.rotate(x),None,0.0,keep=False,ops=A.STRONG_OPS)
def over(x,y): return torch.where((x>0)&(y==2),2.,x)
def multi(S,P): return -(torch.logsumexp(S.masked_fill(~P,-1e9),1)-torch.logsumexp(S,1)).mean()
class Pair(nn.Module):
    def __init__(z,d): super().__init__(); z.p=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,128)); z.t=nn.Parameter(torch.tensor(0.))
    def forward(z,enc,x):
        b=len(x)
        if M=="simclr": h=F.normalize(z.p(enc(to_input(torch.cat([cut(x),cut(x)])))).float(),dim=1); S=(h@h.T/.2).fill_diagonal_(-1e4); i=torch.arange(b,device=x.device); return F.cross_entropy(S,torch.cat([i+b,i]))
        q=torch.roll(torch.arange(b,device=x.device),1); a,u=light(x),over(light(x),light(x[q])); h=z.p(enc(to_input(torch.cat([a,u])))).float(); ha,hu=h[:b],h[b:]
        if M=="mixcos": S=F.normalize(ha,dim=1)@F.normalize(hu,dim=1).T*5*z.t.exp()
        else: ha,hu=F.softplus(ha),F.softplus(hu); S=-torch.stack([F.relu(ha[c:c+64,None]-hu[None]).pow(2).sum(-1) for c in range(0,b,64)]).flatten(0,1)*z.t.exp()
        P=torch.eye(b,dtype=torch.bool,device=x.device); P=P|P[q].T; return .5*(multi(S,P)+multi(S.T,P.T))
class Draw(nn.Module):
    def __init__(z,d):
        super().__init__(); z.n=nn.Linear(d,256); z.o=nn.Linear(256,K*7+1 if M=="stroke" else 2304); g=(torch.arange(48)+.5)/24-1; yy,xx=torch.meshgrid(g,g,indexing="ij"); z.register_buffer("g",torch.stack([xx,yy],-1).view(-1,2)); z.register_buffer("m",torch.linspace(-.5,.5,16))
        if M=="stroke": nn.init.normal_(z.o.bias,0,1.)
        an=torch.arange(24)*2*math.pi/24; R=[]
        for f in(1.,-1.):
            for a in an: R.append(torch.tensor([[math.cos(a)*f,-math.sin(a),0],[math.sin(a)*f,math.cos(a),0]]))
        z.register_buffer("R",torch.stack(R))
    def paint(z,h):
        o=z.o(F.gelu(z.n(h)))
        if M!="stroke": return torch.sigmoid(o-3).clamp(1e-4,1-1e-4),0.
        b=torch.sigmoid(o[:,-1:]-3); q=o[:,:-1].view(len(h),K,7); c=torch.tanh(q[...,:2]); th=q[...,2]*math.pi; L=2*math.pi*torch.sigmoid(q[...,3]-1.5); k=3*torch.tanh(q[...,4]); w=.03+.5*torch.sigmoid(q[...,5]-1.5); a=torch.sigmoid(q[...,6])
        t=z.m*L[...,None]; kk=torch.where(k.abs()<1e-2,torch.full_like(k,1e-2),k)[...,None]; px=torch.sin(kk*t)/kk; py=(1-torch.cos(kk*t))/kk; C,S=th.cos()[...,None],th.sin()[...,None]; X=c[...,0,None]+C*px-S*py; Yy=c[...,1,None]+S*px+C*py
        d=(X[...,None]-z.g[:,0])**2+(Yy[...,None]-z.g[:,1])**2; d=-torch.logsumexp(-d/w[...,None,None]**2*.5*8,2)/8; I=a[...,None]*torch.exp(-d.clamp(min=0)); p=1-(1-b)*(1-I).prod(1); return p.clamp(1e-4,1-1e-4),a.sum(1).mean()
    def forward(z,enc,x):
        b=len(x); x=A.hflip(A.rotate(x)); h=enc(to_input(x)).float(); p,use=z.paint(h)
        with torch.no_grad():
            f=F.avg_pool2d((x==2).float(),2); v=F.avg_pool2d((x>0).float(),2); fv=torch.cat([f,v],1); r=z.R.repeat(b,1,1); g=F.affine_grid(r,(b*48,2,48,48),align_corners=False); T=F.grid_sample(fv.repeat_interleave(48,0),g,mode="bilinear",padding_mode="zeros",align_corners=False).view(b,48,2,-1)
        ll=torch.einsum("bro,bo->br",T[:,:,0],p.log()-(1-p).log())+torch.einsum("bro,bo->br",T[:,:,1],(1-p).log()); n=v.sum((1,2,3)); return -(ll.max(1).values/n).mean()+.002*use
VT=("rgv","rgv1","tv0","patch")
def patches(f,ok):
    """known style: 16x16 px tiles of the failure map in random order"""
    b=len(f); q=f.view(b,6,16,6,16).permute(0,1,3,2,4).reshape(b,36,16,16); o=torch.rand(b,36,device=f.device).argsort(1); q=q[torch.arange(b,device=f.device)[:,None],o]; return q.view(b,6,6,16,16).permute(0,1,3,2,4).reshape(b,96,96)&ok
class RG(nn.Module):
    """same wafer on two die grids (arm rg*), or twice on its own grid (arm *1)"""
    def __init__(z,d):
        super().__init__(); sys.path.insert(0,ROOT+"/research_notes/2027-01-01_신규_비라벨_3종"); import ssl_dierg as R, common_novel as N; z.R,z.N=[R],[N]; z.one=M.endswith("1") or not M.startswith("rg"); z.v=M in VT
        z.p=nn.Sequential(nn.Linear(d,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Linear(256,128)) if z.v else nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,128))
    def forward(z,enc,x,hw):
        with torch.no_grad():
            R,N=z.R[0],z.N[0]; hw=G.drawing_grid(hw,"die").clamp(max=96); v=N.center_grid(x,hw); ok,f=v>.5,v>1.5; st,bg=N.separate_struct(f); b=len(x); s=1.3+torch.rand(b,device=x.device)*.9; hc=torch.maximum(torch.full_like(hw,16),(hw.float()/s[:,None]).floor().long()); hc=torch.where((hw.min(1).values<24)[:,None],hw,hc)
            if z.one: hc=hw
            a=st|N.rad_chance(bg.sum((1,2)),ok&~st,hw); c,_,okc,_=R.coarsen_maps(st,bg,ok,hw,hc); aug=lambda q:A.hflip(A.rotate(q)); pa,pc=aug(N.render_from_cells(a,ok,hw)),aug(N.render_from_cells(c,okc,hc)); w=torch.rand(b,1,1,1,device=x.device)<.5
            if z.v:
                na,nc=aug(N.render_from_cells(N.rad_chance(a.sum((1,2)),ok,hw),ok,hw)),aug(N.render_from_cells(N.rad_chance(c.sum((1,2)),okc,hc),okc,hc))
                if M=='patch': t_=lambda q:aug(torch.where(patches(q[:,0]>1.5,q[:,0]>.5)[:,None],2.,(q>.5).float())); na,nc=t_(pa),t_(pc)
                valid=(st.sum((1,2))>=6)&(f.sum((1,2))/ok.sum((1,2)).clamp(min=1)<.4); V=to_input(torch.cat([torch.where(w,nc,na),torch.where(w,pc,pa),torch.where(w,na,nc),torch.where(w,pa,pc)]))
            else: V=to_input(torch.cat([torch.where(w,pc,pa),torch.where(w,pa,pc)]))
        if M=='tv0': valid=valid&False
        if z.v: return N.compute_vicreg_twin_loss(enc,z.p,V,valid,b)[0]
        h=F.normalize(z.p(enc(V)).float(),dim=1); S=(h@h.T/.2).fill_diagonal_(-1e4); i=torch.arange(b,device=x.device); return F.cross_entropy(S,torch.cat([i+b,i]))
def score(enc,z,seed):
    enc.eval()
    f=torch.inference_mode()(lambda k:np.concatenate([enc(to_input(unpack2bit(q.to(DEV)))).float().cpu().numpy() for q in packed(k).split(512)]))
    U,E=f(z.Ui),f(z.Ei); mu,sd=U.mean(0),U.std(0)+1e-6; U,E=(U-mu)/sd,(E-mu)/sd; r={}
    for n in(1,3,11,33):
        x=[]
        for d in range(10):
            i=draw(z.u,seed,n,d); x.append(z.score(LogisticRegression(C=1.,max_iter=500).fit(U[i],z.u[i]).predict(E)))
        r[n]=(float(np.mean([a for a,_ in x])),np.mean([b for _,b in x],0).round(1).tolist())
    a,b=z.score(LogisticRegression(C=1.,max_iter=150).fit(U[z.sub],z.u[z.sub],sample_weight=z.sw).predict(E)); r["all"]=(float(a),b.round(1).tolist()); r["mean4"]=float(np.mean([r[n][0] for n in(1,3,11,33)])); return r
if __name__=="__main__":
    torch.manual_seed(s); enc,d=encoder(); enc.to(DEV); hist=[]
    if M!="none":
        head=(RG(d) if M.startswith("rg") or M in VT else Draw(d) if M in("stroke","free") else Pair(d)).to(DEV); k=pool(); X=packed(k).to(DEV); XH=torch.from_numpy(HW[k,:2].astype(np.int64)).to(DEV); ps=list(enc.parameters())+list(head.parameters()); o=torch.optim.AdamW(ps,1e-3,weight_decay=1e-4); sch=torch.optim.lr_scheduler.LambdaLR(o,lambda i:min(1,(i+1)/200)*.5*(1+math.cos(math.pi*i/STEPS))); enc.train(); g=torch.Generator(device=DEV).manual_seed(s)
        for i in range(STEPS):
            j=torch.randint(len(X),(BS//2 if M in VT else BS,),device=DEV,generator=g); l=head(enc,unpack2bit(X[j]),XH[j]) if M.startswith('rg') or M in VT else head(enc,unpack2bit(X[j])); o.zero_grad(set_to_none=True); l.backward(); gn=nn.utils.clip_grad_norm_(ps,5.); o.step(); sch.step()
            if i%max(1,STEPS//20)==0 or i==STEPS-1: hist.append(round(l.item(),4)); assert np.isfinite(hist[-1]) and gn>0,(i,hist[-1],gn); print(i,hist[-1],"%.0fs"%(time.time()-t0),flush=True)
        torch.save(dict(enc=enc.state_dict(),head=head.state_dict()),OUT+f"{TAG}{ARCH}_{MN}_s{s}_{STEPS}.pt"); del X
    if TAG=="smoke_": print("smoke ok",M,hist); sys.exit()
    r=score(enc,Pool(s),s); r["hist"]=hist; r["sec"]=time.time()-t0; json.dump(r,open(OUT+f"{TAG}{ARCH}_{MN}_s{s}_{STEPS}.json","w"))
    print(f"RESULT {MN} s{s} {STEPS}: "+" ".join(f"{n}:{r[n][0]:.1f}" for n in(1,3,11,33,"all"))+f" mean4 {r['mean4']:.1f} | n=11 pc {r[11][1]} | all pc {r['all'][1]} | {r['sec']:.0f}s",flush=True)
