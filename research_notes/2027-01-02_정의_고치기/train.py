"""Train on the drawings of one code file, then name the unlabeled pool and relearn. usage: train.py <seed> <arm...>; STEPS, BG env for smoke. Training loop copied from gate2.py (free)."""
from common import *
import json,time,torch.nn.functional as F
s,arms=int(sys.argv[1]),sys.argv[2:]; STEPS=int(os.environ.get("STEPS","1000")); NB=int(os.environ.get("BG","3000")); TAG=os.environ.get("TAG",""); V=2
def draws(path,hw):
    sp=importlib.util.spec_from_file_location("g",path); g=importlib.util.module_from_spec(sp); sp.loader.exec_module(g); rng=np.random.default_rng(1000+s); o=np.zeros((len(hw),8,V,96,96),"u1")
    for n,(R_,C_) in enumerate(hw):
        for k in range(8):
            for v in range(V): o[n,k,v,:R_,:C_]=np.round(g.draw(k+1,int(R_),int(C_),rng).clip(0,1)*255)
    return torch.from_numpy(o)
def train(Xb,hb,fl,ask=None,bs=256):
    torch.manual_seed(s); m=build_model("wmr131k_rzp",9).to(DEV); tgt=torch.tensor(TARGET,device=DEV); o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-2); sch=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,STEPS)
    for _ in range(STEPS):
        with torch.no_grad():
            i=torch.randint(len(Xb),(bs,),device=DEV); x,hw=unpack2bit(Xb[i]),hb[i]; k,v=torch.randint(8,(bs,),device=DEV),torch.randint(V,(bs,),device=DEV); q=fl[i.cpu(),k.cpu(),v.cpu()].to(DEV).float()/255
            kind=torch.where(torch.rand(bs,device=DEV)<.25,0,k+1); c=G.to_pixels(torch.rand_like(q)<q,hw)&(x[:,0]==1)&(kind>0)[:,None,None]; kind=torch.where(c.sum((1,2))>0,kind,0); x=torch.where(c[:,None],2.,x); y=tgt[kind]
            if ask is not None: n=round(bs*.1); j=torch.randint(len(ask[0]),(n,),device=DEV); x[:n]=unpack2bit(ask[0][j]); y[:n]=ask[1][j]
            x=A.hflip(A.rotate(x))
        loss=F.cross_entropy(m(to_input(x)),y); o.zero_grad(); loss.backward(); o.step(); sch.step()
    assert np.isfinite(loss.item()); return m.eval(),loss.item()
z=Pool(s); a=json.load(open(OUT+"asked.json"))[str(s)]; j=np.array(a["j"]); rng=np.random.default_rng(70+s); un=np.sort(rng.choice(np.flatnonzero(Y<0),NB,replace=False)); Xb=packed(un).to(DEV); hw=HW[un,:2].clip(max=96).astype(int); hb=torch.from_numpy(hw).to(DEV); R={}
for arm in arms:
    t0=time.time(); path=CODE+f"gen8_{s}.py" if arm in("O","C") else f"gen_{arm}_{s}.py"; fl=draws(path,hw); td=time.time()-t0
    m,l=train(Xb,hb,fl,(packed(np.array(a["wafer"])).to(DEV),torch.tensor(a["truth"],device=DEV)) if arm=="C" else None); torch.save(m.state_dict(),OUT+f"{TAG}{arm}_s{s}.pt"); del fl
    B=prob(m,z.kept); pe=prob(m,z.Ei).argmax(1); t=B.argmax(1); t[j]=z.v[j]; r={}
    for nm,q in (("itself",pe),("rule",np.where(z.small,8,pe)),("relearn",z.relearn(t))): f,pc=z.score(q); r[nm]=f; r[nm+"_pc"]=pc.round(1).tolist()
    r["pool_name_right"]=[round(float((t==z.v)[z.v==c].mean()),2) for c in range(9)]; R[arm]=r; json.dump(r,open(OUT+f"{TAG}res_{arm}_s{s}.json","w"))
    print(f"s{s} {arm:3s} loss {l:.3f} itself {r['itself']:.1f} rule {r['rule']:.1f} RELEARN {r['relearn']:.1f} | "+" ".join("%.0f"%x for x in r["relearn_pc"])+f" | draw {td:.0f}s total {time.time()-t0:.0f}s",flush=True)
