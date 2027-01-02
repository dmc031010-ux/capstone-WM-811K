# same failure pattern placed on a low-defect-prior and a high-defect-prior product grid of matched size (paired, inference only)
import sys,os,numpy as np,torch
R=r'F:\umm_export\capstone-WM-811K'; sys.path.insert(0,R); os.chdir(R)
from wafer import models as wm
from wafer.data import _resize_nearest,unpack2bit
SC=sys.argv[1]; D=np.load(SC+'/anatomy.npz',allow_pickle=True); P=np.load(r'F:\umm_export\umm_models\wafer_cache\wm811k_96_packed.npy',mmap_mode='r')
lab,tr,va,h,w,d=[D[k] for k in 'lab tr va h w dies'.split()]
U,pid=np.unique(np.stack([h,w,d],1),axis=0,return_inverse=True); pid=pid.ravel(); n=len(U)
c=np.bincount(pid[tr],minlength=n); r=np.bincount(pid[tr],lab[tr]!=8,minlength=n)/np.maximum(c,1)
def native(i):
    m=unpack2bit(torch.from_numpy(P[i][None].copy())).numpy()[0,0].astype(np.uint8)
    ri=((np.arange(96)+.5)*h[i]/96).astype(int); ci=((np.arange(96)+.5)*w[i]/96).astype(int)
    return m[np.searchsorted(ri,np.arange(h[i]))][:,np.searchsorted(ci,np.arange(w[i]))]
ok=(c>=60)&(U[:,:2].max(1)<=96); lo=np.flatnonzero(ok&(r<.05)); hi=np.flatnonzero(ok&(r>=.3))
pairs=[]
for b in hi:
    q=np.abs(np.log(U[lo]/U[b])).max(1); 
    if q.min()<.12: pairs.append((lo[q.argmin()],b,q.min()))
print('high products',len(hi),'pairs',len(pairs)); [print('low',U[a],round(r[a],3),c[a],'| high',U[b],round(r[b],3),c[b],round(q,3)) for a,b,q in pairs]
def put(m,t):  # sample source state at target die centres (nearest); keep target die mask
    H,W=t.shape; hh,ww=m.shape; s=m[((np.arange(H)+.5)*hh/H).astype(int)][:,((np.arange(W)+.5)*ww/W).astype(int)]
    return np.where(t>0,np.where(s==2,2,1),0).astype(np.uint8)
rng=np.random.default_rng(0); X=[[],[]]; meta=[]
for k,(a,b,_) in enumerate(pairs):
    T=[native(np.flatnonzero(pid==p)[0]) for p in (a,b)]
    # sources: Val wafers of similar size from NEITHER product
    dist=np.abs(np.log(np.stack([h,w,d],1)[va]/U[b])).max(1); C=va[(dist<.35)&(pid[va]!=a)&(pid[va]!=b)&(np.maximum(h,w)[va]<=96)]
    for g,m in ((0,lab[C]==8),(1,(lab[C]!=8))):
        s=C[m]; s=rng.permutation(s)[:300]
        for i in s:
            z=native(i)
            for j in (0,1): X[j].append(_resize_nearest(put(z,T[j])[None],96)[0])
            meta.append((k,g,lab[i],i))
X=[np.stack(x) for x in X]; meta=np.array(meta); print('paired inputs',len(meta),'fail rate low/high grid',[(x==2).sum()/(x>0).sum() for x in X])
np.savez(SC+'/transplant_meta.npz',meta=meta,pairs=np.array(pairs))
@torch.no_grad()
def run(m,x): return np.concatenate([m(wm.to_input(torch.from_numpy(x[s:s+1024]).cuda().float()[:,None])).float().softmax(1).cpu().numpy() for s in range(0,len(x),1024)])
T='results/tourney_ft_wmr131k_rzp'
for nm,ar,f in (('R1','wmr131k_rzp',T+'_diegrid/seed{}/wmr131k_rzp_diegrid_best.pt'),('R0','wmr131k_rzp',T+'/seed{}/wmr131k_rzp_nossl_best.pt'),('RN','resnet18',r'F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18\p0.05\seed{}\resnet18_nossl_best.pt')):
  for s in range(3):
    m=wm.build_model(ar,9).cuda(); m.load_state_dict(torch.load(f.format(s),map_location='cpu',weights_only=True)); m.eval(); q=[run(m,x) for x in X]
    o=[f'{nm} s{s}']
    for g,t in ((0,'none src'),(1,'defect src')):
        z=meta[:,1]==g; v=[(p[z].argmax(1)!=8) for p in q]; L=[np.log(p[z][:,8]+1e-9) for p in q]; k=meta[z,0]
        pp=np.array([100*(v[1][k==u].mean()-v[0][k==u].mean()) for u in np.unique(k)]); o.append(f'{t}: %defect low {100*v[0].mean():.1f} high {100*v[1].mean():.1f} | per-pair diff mean {pp.mean():+.1f} pos {(pp>0).sum()}/neg {(pp<0).sum()} of {len(pp)}')
    print(' || '.join(o),flush=True)
