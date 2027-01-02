"""반쪽끼리 알아보기 사전학습. 손실과 학습 루프는 R1(run_diegrid_ssl)과 같고 배치만 바꾼다.
usage: ssl_half.py <H|HA|H0> <seed> [--smoke out.pt]"""
import argparse, os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(os.path.dirname(HERE)); sys.path[:0]=[ROOT,HERE]
import numpy as np, torch, torch.nn.functional as F
from peakmem import peak
from scripts import run_diegrid_ssl as D
from wafer import augment as A, die_grid as G
from wafer.models import to_input
from wafer.selfsup import V3
CACHE=r"F:\umm_export\umm_models\wafer_cache"; DIES=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"; MIN_BLOB=14
PROFILE=(1.75,.89,.73,.72,.68,.69,.71,.75,.90,2.10,.83)   # 반지름 10칸별 평소 불량률 (이름 없이 x1_shuf.py 로 잼)

def center(x,hw):
    """칸 가운데 픽셀의 값 (B,96,96). 격자 밖은 0."""
    i=torch.arange(G.S,device=hw.device)*2+1; r,c=(i*G.S)//(2*hw[:,:1]),(i*G.S)//(2*hw[:,1:]); ok=(r<G.S)[:,:,None]&(c<G.S)[:,None,:]
    return x[torch.arange(len(x),device=hw.device)[:,None,None],0,r.clamp(max=G.S-1)[:,:,None],c.clamp(max=G.S-1)[:,None,:]]*ok

def halves(x,hw):
    hw=G.drawing_grid(hw,"die"); v=center(x,hw); ok,f=v>0,v==2; b=len(x); dev=x.device
    first=torch.rand(b,G.S,G.S,device=dev)<G._u(b,.3,.7,dev); h1,h2=f&first,f&~first
    yy,xx=G._coords(hw); lw=torch.tensor(PROFILE,device=dev).log()[((yy**2+xx**2).sqrt()*10).long().clamp(max=10)]
    def chance(h):           # 같은 수를 평소 반지름별 불량률대로 다시 뽑는다
        g=-torch.log(-torch.log(torch.rand(b,G.S,G.S,device=dev).clamp(1e-7,1-1e-7))); s=torch.where(ok,lw+g,torch.full_like(g,-1e9)).flatten(1); rank=s.argsort(1,descending=True).argsort(1); return (rank<h.sum((1,2))[:,None]).view_as(h)
    good=x[:,0]>0; paint=lambda c:torch.where(good,1.+G.to_pixels(c,hw).float(),0.)[:,None]
    valid=torch.minimum(h1.sum((1,2)),h2.sum((1,2)))>=4
    return (paint(chance(h1)),paint(h1),paint(chance(h2)),paint(h2)),valid,(h1,h2,f)

@torch.no_grad()
def batch(x,hw):
    (c1,p1,c2,p2),valid,_=halves(x,hw); a=A.hflip(A.rotate(torch.cat([c1,p1],1))); n,p=a.split(1,1); v=A.hflip(A.rotate(torch.cat([c2,p2])))
    return to_input(torch.cat([n,p,v])),valid.long(),(F.max_pool2d((p!=n).float(),8)>.5).float()[:,0],valid

def main():
    q=argparse.ArgumentParser(); q.add_argument("arm",choices=["H","HA","H0"]); q.add_argument("seed",type=int); q.add_argument("--smoke"); a=q.parse_args()
    tag=f"half_{a.arm}"; out=a.smoke or os.path.join(CACHE,"ver3","runs","wmr131k_rzp","p0.05",f"seed{a.seed}",f"{tag}_wmr131k_rzp_e50.pt")
    if os.path.exists(out): sys.exit(print(f"이미 있음: {out}"))
    dev=torch.device("cpu" if a.smoke else "cuda"); torch.manual_seed(a.seed); ds=D.SizedWM811K(CACHE,DIES); ds.packed=np.load(os.path.join(CACHE,"wm811k_96_packed.npy"),mmap_mode="r"); blob=np.load(os.path.join(CACHE,"ver3","largest_blob.npy")); rng=np.random.default_rng(a.seed)
    if a.arm=="H": sub=np.sort(rng.choice(np.flatnonzero((ds.labels<0)&(blob>=MIN_BLOB)),V3["n_sub"],replace=False))
    elif a.arm=="HA": sub=D.ssl_subset(ds,CACHE,a.seed)
    else: l=ds.labeled_subset(.05,a.seed); sub=np.resize(l[blob[l]>=MIN_BLOB],V3["n_sub"])
    assert not np.isin(sub,np.concatenate([ds.val,ds.test])).any(); print(f"[{tag}] {len(np.unique(sub))}장",flush=True)
    D.H.make_hybrid_batch=lambda x,coords,**kw:batch(x,ds.last_hw)
    args=argparse.Namespace(mode=tag,seed=a.seed,ssl_epochs=1 if a.smoke else 50,no_resume=False,batch_size=128,ssl_lr=1e-3,ssl_wd=1e-4,temp=.2,bg_noise_max=.04,hn_prob=.8,grad_clip=1.,lam_vicreg=1.,lam_twin=1.,no_grain=False,no_cmv=True,two_view_cd=False,hn_mode=tag,nested_hn=True,count_match_hn=False,cross_twin=False)
    if a.smoke:
        x=ds.fetch(sub[:256],dev); m,v,(h1,h2,f)=halves(x,ds.last_hw); assert not (h1&h2).any() and ((h1|h2)==f).all(); un=G.to_pixels(f,G.drawing_grid(ds.last_hw,"die")); print("다시 그린 것과 원본이 다른 픽셀 비율 %.5f, valid %.2f"%(((un&(x[:,0]>0))!=(x[:,0]==2)).float().mean(),v.float().mean())); d=[(k==2).sum((1,2,3)).float().mean().item() for k in m]; print("불량 픽셀 수 섞음1/반쪽1/섞음2/반쪽2",[round(t) for t in d]); np.savez_compressed(a.smoke+".npz",**{n:k[:12,0].byte().numpy() for n,k in zip(("c1","p1","c2","p2"),m)},x=x[:12,0].byte().numpy()); sub=sub[:512]
    else: torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=True
    D.H.pretrain_hybrid("wmr131k_rzp",None,ds,sub,args,0.,0.,True,tag,dev,out); print("peak RAM/commit GB %.2f %.2f"%peak(),flush=True)
if __name__=="__main__": main()
