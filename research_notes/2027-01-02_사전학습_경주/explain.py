"""How much of wafer i's failures does wafer j explain, best rotation/flip, chance removed. Pure torch, no learning."""
import torch,math,torch.nn.functional as F
NR,NA=12,48
def polar(x):
    """x (B,1,96,96) in {0,1,2} -> fails, valid on (NR,NA), area weighted"""
    d=x.device; r=((torch.arange(NR*4,device=d)+.5)/(NR*4)); a=(torch.arange(NA*3,device=d)+.5)*2*math.pi/(NA*3); R,T=torch.meshgrid(r,a,indexing="ij"); g=torch.stack([R*T.cos(),R*T.sin()],-1)[None].expand(len(x),-1,-1,-1); q=F.grid_sample(x,g,mode="nearest",padding_mode="zeros",align_corners=False); w=R[None,None]
    c=lambda z:F.avg_pool2d(z*w,(4,3))[:,0]*12
    return c((q==2).float()),c((q>0).float())
def profile(f,v,bw=1.0,a0=.5):
    """relative fail rate, smoothed, shrunk to 1"""
    k=torch.exp(-.5*(torch.arange(-3,4,device=f.device)/bw)**2); k=k/k.sum(); K=(k[:,None]*k[None])[None,None]
    s=lambda z:F.conv2d(F.pad(F.pad(z[:,None],(3,3,0,0),mode="circular"),(0,0,3,3)),K)[:,0]
    m=f.sum((1,2),keepdim=True)/v.sum((1,2),keepdim=True).clamp(min=1e-6); sv=s(v); rho=(s(f)+a0*m)/(m*(sv+a0)).clamp(min=1e-8); return rho/((rho*v).sum((1,2),keepdim=True)/v.sum((1,2),keepdim=True)).clamp(min=1e-6)
def explain(fi,vi,rho):
    """(I,J): best-aligned Poisson log-likelihood ratio of i's failures under j's shape, in nats"""
    m=fi.sum((1,2),keepdim=True)/vi.sum((1,2),keepdim=True).clamp(min=1e-6); Fi,Vi=torch.fft.rfft(fi).conj(),torch.fft.rfft(vi*m).conj(); o=None
    for q in(rho,rho.flip(-1)):
        L,D=torch.fft.rfft(q.clamp(min=1e-3).log()),torch.fft.rfft(q-1); z=torch.einsum("irk,jrk->ijk",Fi,L)-torch.einsum("irk,jrk->ijk",Vi,D); z=torch.fft.irfft(z,n=NA).amax(-1); o=z if o is None else torch.maximum(o,z)
    return o
def fraction(fi,vi,rho_i,rho_j):
    own=torch.stack([explain(fi[a:a+1],vi[a:a+1],rho_i[a:a+1])[0,0] for a in range(len(fi))]) if len(fi)<2 else torch.cat([explain(fi[a:a+64],vi[a:a+64],rho_i[a:a+64]).diagonal() for a in range(0,len(fi),64)])
    return explain(fi,vi,rho_j)/own.clamp(min=2.)[:,None]
