import sys; sys.argv=["race.py","none","0"]; from race import *
z=Pool(0); enc_,_=encoder(); enc_.load_state_dict(torch.load(OUT+"wmr131k_rzp_simclr_s0_4000.pt",map_location="cpu",weights_only=True)["enc"]); enc_.to(DEV).eval(); torch.manual_seed(0)
q=np.r_[np.flatnonzero(z.u!=8),np.random.default_rng(0).choice(np.flatnonzero(z.u==8),4000,replace=False)]; u=z.u[q]; wt=np.where(u==8,(z.u==8).sum()/4000,1.); X=packed(z.Ui[q])
@torch.inference_mode()
def go(fn): return np.concatenate([np.stack([enc_(to_input(v)).float().cpu().numpy() for v in fn(unpack2bit(b.to(DEV)))],1) for b in X.split(512)])
# die-level split: the same die covers several pixels, so draw on the die grid through the index maps
HWq=torch.from_numpy(HW[z.Ui[q],:2].clip(max=96).astype(int)); pos=[0]
def halves(x):
    b=len(x); hw=HWq[pos[0]:pos[0]+b].to(x.device); pos[0]+=b; o=[]
    for _ in range(2): c=G.to_pixels(torch.rand(b,96,96,device=x.device)<.5,hw)[:,None]; f=x==2; o+=[torch.where(f&c,1.,x),torch.where(f&~c,1.,x)]
    return o
F1=go(lambda x:[x]); H=go(halves); V=go(lambda x:[A.hflip(A.rotate(x)) for _ in range(4)]); f=F1[:,0]; mu,sd=f.mean(0),f.std(0)+1e-6; n_=lambda a:(a-mu)/sd; R={}
for d in range(10):
    g=np.random.default_rng([0,11,d]); i=np.concatenate([g.permutation(np.flatnonzero(u==c))[:11] for c in range(9)]); rest=np.setdiff1d(np.arange(len(u)),i); P=lambda m,a:m.predict_proba(n_(a.reshape(-1,a.shape[-1]))).reshape(*a.shape[:-1],-1)
    m=LogisticRegression(C=1.,max_iter=500).fit(n_(f[i]),u[i]); hx=np.r_[f[i],H[i].reshape(-1,H.shape[-1])]; mh=LogisticRegression(C=1.,max_iter=500).fit(n_(hx),np.r_[u[i],np.repeat(u[i],4)])
    p=P(m,f); c=p.argmax(1); ar=np.arange(len(c)); ph=np.log(P(mh,H)+1e-9).mean(1)[ar,c]; pv=np.log(P(m,V)+1e-9).mean(1)[ar,c]; s0=np.log(p[ar,c]+1e-9)
    for nm,s in (("confidence",s0),("2 rotations",s0+pv),("halves only",ph),("confidence+halves",s0+ph)):
        pr=[]
        for k in range(9):
            j=rest[c[rest]==k]; o=j[np.argsort(-s[j])]; cw=wt[o].cumsum(); o=o[cw<=.3*wt[j].sum()]; pr.append((wt[o]*(u[o]==k)).sum()/max(wt[o].sum(),1e-9))
        R.setdefault(nm,[]).append(pr)
for k,x in R.items(): print(f"{k:18s} {100*np.mean(x):.1f} | "+" ".join("%.0f"%(100*a) for a in np.mean(x,0)),"| wins over confidence",sum(np.mean(a)>np.mean(b) for a,b in zip(x,R["confidence"])))
