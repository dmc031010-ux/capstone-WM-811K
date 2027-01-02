"""P8: drawings as mixture components; unlabeled wafers set the weights by EM. usage: dream.py seeds... ; env ND (drawings per name), NU (unlabeled used, 0=all), NE"""
import sys,os,json,time; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","2027-01-02_사전학습_경주")); from common import *
import torch.nn.functional as F
ND,NU,NE=(int(os.environ.get(k,d)) for k,d in(("ND","1500"),("NU","0"),("NE","0"))); S=48; BG=(.01,.025,.05,.1,.2); ORI=4; TOP=256; AL=(.05,.1,.2,.4,.7,1.)
RES=ROOT+"/results/drawing_dictionary/"; os.makedirs(RES,exist_ok=True); dt=torch.float16 if DEV.type=="cuda" else torch.float32
def gen(s): sp=importlib.util.spec_from_file_location("g",CODE+f"gen8_{s}.py"); g=importlib.util.module_from_spec(sp); sp.loader.exec_module(g); return g
def drawings(g,rng,n,hw):
    """n drawings of each of 8 kinds on die grids of random unlabeled wafers, as SxS probability maps"""
    o=np.zeros((8,n,S,S),"f4")
    for k in range(8):
        for i in range(n): H,W=hw[rng.integers(len(hw))]; q=g.draw(k+1,int(H),int(W),rng).clip(0,1); o[k,i]=q[np.ix_(((2*np.arange(S)+1)*H)//(2*S),((2*np.arange(S)+1)*W)//(2*S))]
    return torch.from_numpy(o.reshape(-1,S,S))
def counts(x,hw):
    """96x96 maps in {0,1,2} -> failing and passing dies per cell (in units of dies)"""
    a=(hw[:,0]*hw[:,1]).float()[:,None]/S**2; f=F.avg_pool2d((x==2).float(),2).flatten(1)*a; v=F.avg_pool2d((x>0).float(),2).flatten(1)*a; return f,v-f
def load(k): hw=torch.from_numpy(HW[k,:2].clip(max=96).astype(np.int64)).to(DEV); return torch.cat([torch.cat(counts(unpack2bit(packed(k[a:a+1024]).to(DEV)),hw[a:a+1024]),1).to(dt).cpu() for a in range(0,len(k),1024)])
def templates(q):
    """orientations x backgrounds x drawings -> log p and log 1-p; plus drawing-free (none) components with flat and edge-heavy profiles"""
    q=torch.cat([q.rot90(r,(1,2)) if r<2 else q.rot90(r-2,(1,2)).flip(2) for r in range(ORI)]).flatten(1); kind=torch.arange(8).repeat_interleave(ND).repeat(ORI)+1
    gr=(torch.arange(S)+.5)*2/S-1; rad=(gr[:,None]**2+gr[None]**2).sqrt().flatten(); P,Kd=[],[]
    for b in(.005,.01,.02,.03,.05,.08,.12,.2,.35):
        for e in(0.,1.,3.): P.append((b*(1+e*((rad-.8)/.2).clamp(0,1)))[None]); Kd.append(torch.zeros(1,dtype=torch.long))
    n=len(q); T=torch.empty(27+len(BG)*n,2*S*S,dtype=dt,device=DEV)
    def put(a,p): p=p.to(DEV).clamp(1e-3,1-1e-2); T[a:a+len(p)]=torch.cat([p.log(),(1-p).log()],1).to(dt)
    put(0,torch.cat(P))
    for j,b in enumerate(BG):
        Kd.append(kind)
        for a in range(0,n,8000): put(27+j*n+a,b+(1-b)*q[a:a+8000])
    return T,torch.cat(Kd)
@torch.no_grad()
def loglik(X,T,keep=TOP):
    """per wafer: the best `keep` components and their log-likelihoods; drawing-free components (first 27) always kept"""
    V,I=[],[]
    for a in range(0,len(X),512): x=X[a:a+512].to(DEV).float(); l=torch.cat([x@T[c:c+16000].float().T for c in range(0,len(T),16000)],1); v,i=l[:,27:].topk(keep,1); V.append(torch.cat([l[:,:27],v],1).cpu()); I.append(torch.cat([torch.arange(27,device=DEV).expand(len(l),27),i+27],1).cpu())
    return torch.cat(V),torch.cat(I)
def post(V,I,lw,kind,al):
    """class posterior"""
    r=(al*V+lw[I]).softmax(1); return torch.zeros(len(V),9).scatter_add_(1,kind[I],r),r
def start(kind): n=torch.bincount(kind,minlength=9).float(); return -(n[kind].log())
def em(V,I,kind,al,sw,it=60):
    lw=start(kind); sw=sw/sw.sum(); h=[]
    for _ in range(it):
        z_=al*V+lw[I]; h.append(float((sw*z_.logsumexp(1)).sum())); w=torch.zeros(len(kind)).index_add_(0,I.flatten(),(z_.softmax(1)*sw[:,None]).flatten()); lw=(w+1e-9/len(kind)).log()
    return lw,h
def fake(g,rng,s,n):
    """label-free exam: fresh drawings painted on other unlabeled wafers; 1/9 stay untouched (called none)"""
    un=np.sort(np.random.default_rng(900+s).choice(np.flatnonzero(Y<0),9*n,replace=False)); x=unpack2bit(packed(un).to(DEV)); k=np.random.default_rng(901+s).permutation(np.repeat(np.arange(9),n)); q=torch.zeros(len(un),96,96)
    hw=HW[un,:2].clip(max=96).astype(int)
    for j,(c,(H,W)) in enumerate(zip(k,hw)):
        if c: q[j,:H,:W]=torch.from_numpy(g.draw(int(c),int(H),int(W),rng).clip(0,1).astype("f4"))
    torch.manual_seed(s); h=torch.from_numpy(hw).to(DEV); m=G.to_pixels(torch.rand(q.shape,device=DEV)<q.to(DEV),h)&(x[:,0]==1); x=torch.where(m[:,None],2.,x); return torch.cat(counts(x,h),1).to(dt).cpu(),k
if __name__=="__main__":
    for s in map(int,sys.argv[1:]):
        t0=time.time(); z=Pool(s); g=gen(s); rng=np.random.default_rng(5000+s); un=np.random.default_rng(s).choice(np.flatnonzero(Y<0),3000,replace=False); q=drawings(g,rng,ND,HW[un,:2].clip(max=96)); T,kind=templates(q); print(f"s{s} components {len(T)} {time.time()-t0:.0f}s",flush=True); tgt=np.array(TARGET)
        xf,kf=fake(g,rng,s,150 if not NU else 10); Vf,If=loglik(xf,T); acc=[]
        for al in AL: p=post(Vf,If,start(kind),kind,al)[0].argmax(1).numpy(); acc.append(float(np.mean([(p[kf==c]==c).mean() for c in range(9)])))
        al=AL[int(np.argmax(acc))]; print("fake exam",[round(a,3) for a in acc],"alpha",al,flush=True)
        sub=z.sub if not NU else np.random.default_rng(0).choice(z.sub,NU,replace=False); sw=torch.from_numpy(z.sw).float() if not NU else torch.ones(NU); ei=np.arange(len(z.Ei)) if not NE else np.random.default_rng(0).choice(len(z.Ei),NE,replace=False)
        V,I=loglik(load(z.Ui[sub]),T); Ve,Ie=loglik(load(z.Ei),T) if not NE else loglik(load(z.Ei[ei]),T); lw,h=em(V,I,kind,al,sw); assert all(b>=a-1e-3 for a,b in zip(h,h[1:])),h
        r=dict(alpha=al,fake=acc,ll=[h[0],h[-1]])
        if NE: print("smoke ok",h[0],h[-1],"%.0fs"%(time.time()-t0)); continue
        net=load_free(FREE+f"free_s{s}.pt"); base=prob(net,z.kept).argmax(1); r["net_relearn"],pc=z.score(z.relearn(base)); r["net_relearn_pc"]=pc.tolist(); ni=len(z.i)
        for nm,w in(("U",start(kind)),("EM",lw)):
            pe=tgt[post(Ve,Ie,w,kind,al)[0].argmax(1).numpy()]; pu=tgt[post(V[:ni],I[:ni],w,kind,al)[0].argmax(1).numpy()]
            for a,b in((nm,pe),(nm+"_rule",np.where(z.small,8,pe)),(nm+"_relearn",z.relearn(pu))): f,pc=z.score(b); r[a],r[a+"_pc"]=float(f),pc.round(1).tolist()
            r[nm+"_names"]=np.bincount(pu,minlength=9).tolist()
        json.dump(r,open(RES+f"s{s}.json","w")); print(f"RESULT s{s} net_relearn {r['net_relearn']:.1f} | "+" | ".join(f"{a} {r[a]:.1f} rule {r[a+'_rule']:.1f} relearn {r[a+'_relearn']:.1f}" for a in("U","EM"))+f" | EM pc {r['EM_pc']} | EM relearn pc {r['EM_relearn_pc']} | names {r['EM_names']} | {time.time()-t0:.0f}s | GPU GB {torch.cuda.max_memory_allocated()/1e9:.1f}",flush=True); del T,V,I,Ve,Ie
