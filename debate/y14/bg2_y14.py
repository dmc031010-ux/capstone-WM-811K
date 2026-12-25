# debate/y14: %TEMP%/err_an/bg2.py 복사본. 바꾼 곳은 비교 모델 목록 한 줄뿐 (K4 FT s0 vs y14 FT s0). 진단용 (5% 밖 train 라벨 사용, 학습·선택에 안 씀).
import sys,time,numpy as np,torch
torch.set_num_threads(3); sys.path.insert(0,'C:/Users/annan/umm_m6')
from scipy.ndimage import label as cc
from wafer.data import WM811K,CLASSES
from wafer import models as wm
from scripts.eval_ver3_ft import _build_resnet18_encoder
import torch.nn as nn
t=time.time(); C='C:/Users/annan/wafer_cache'; R='C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/'
ds=WM811K(C,size=96,split_seed=0); sh=np.load(C+'/wm811k_shapes_dies.npy')[:,:2].astype(int); y=ds.labels; rng=np.random.default_rng(0)
lab=np.zeros(len(y),bool); lab[ds.labeled_subset(.05,0)]=1; tr=ds.train[~lab[ds.train]]; tr=tr[sh[tr].max(1)<=96]
def grid(i):
  h,w=sh[i]; x=ds.fetch([i],'cpu').numpy()[0,0].astype(np.uint8); return x[np.ix_(((np.arange(h)+.5)*96/h).astype(int),((np.arange(w)+.5)*96/w).astype(int))]
def up(m): h,w=m.shape; return m[np.ix_(((np.arange(96)+.5)*h/96).astype(int),((np.arange(96)+.5)*w/96).astype(int))]
key=lambda a: sh[a][:,0]*1000+sh[a][:,1]
no=tr[y[tr]==8]; kn=key(no); X=[];meta=[]; did=0
for c in (6,2,4):
  p=rng.permutation(tr[y[tr]==c]); n=0
  for i in p:
    b=no[kn==sh[i][0]*1000+sh[i][1]]
    if len(b)<40: continue
    m=grid(i); L,k=cc(m>1,np.ones((3,3))); 
    if k==0: continue
    s=np.bincount(L.ravel())[1:]; big=1+s.argmax()
    if s.max()<8: continue
    M=L==big; b=rng.choice(b,40,replace=False); g=[grid(j) for j in b]; fr=np.array([(q>1).sum()/(q>0).sum() for q in g]); o=np.argsort(fr)
    X.append(up(m)); meta.append((did,c,-1,i,fr[0]))
    for r in (1,2,20,21,38,39):
      q=g[o[r]].copy(); q[M&(q==1)]=2; X.append(up(q)); meta.append((did,c,r,b[o[r]],fr[o[r]]))
      X.append(up(g[o[r]])); meta.append((did,8,r,b[o[r]],fr[o[r]]))
    did+=1; n+=1
    if n==70: break
X=torch.from_numpy(np.stack(X)).float()[:,None]; A=np.array(meta,float); print('imgs',len(X),'sec',time.time()-t,flush=True)
def build(p):
  m=_build_resnet18_encoder(num_classes=9); s=torch.load(p,map_location='cpu',weights_only=True); s=s.get('model',s) if 'model' in s else s
  r=m.load_state_dict(s,strict=False); assert len(r.unexpected_keys)==0,r; return m.eval()
@torch.no_grad()
def run(m):
  hd=m.fc; m.fc=nn.Identity(); f=torch.cat([m(wm.to_input(X[i:i+256])).float() for i in range(0,len(X),256)]); m.fc=hd; return f.numpy(),hd(f).softmax(1).numpy()
E='C:/Users/annan/wafer_cache/ver3/runs/resnet18/p0.05/seed0/'
Y14='C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/'
for name,p,ft in(('K4 FT s0',R+'ver3ft_resnet18_K4_e_lab0_s0_best.pt',1),('y14 FT s0',Y14+'ver3ft_resnet18_y14_e_lab0_s0_best.pt',1)):
  f,pr=run(build(p)); h=pr.argmax(1)
  if ft:
    for c in(6,2,4):
      z=[ (h[(A[:,1]==c)&np.isin(A[:,2],r)]==c).mean() for r in((-1,),(1,2),(20,21),(38,39))]; nn_=[(h[(A[:,1]==c)&np.isin(A[:,2],r)]==8).mean() for r in((1,2),(38,39))]
      fl=[len(set(h[(A[:,0]==d)&(A[:,1]==c)&(A[:,2]>0)]))>1 for d in np.unique(A[A[:,1]==c][:,0])]
      print(name,CLASSES[c],'orig %.2f quiet %.2f mid %.2f noisy %.2f | ->none quiet %.2f noisy %.2f | pred changes with bg %.2f'%(*z,*nn_,np.mean(fl)))
  F=f-f.mean(0); F/=np.linalg.norm(F,axis=1,keepdims=True); 
  for c in(6,2,4):
    D=np.unique(A[A[:,1]==c][:,0]); sd=[];sb=[]
    for d in D:
      I=F[(A[:,0]==d)&(A[:,1]==c)&(A[:,2]>0)]; B=F[(A[:,0]==d)&(A[:,1]==8)]; G=I@I.T; sd.append(G[np.triu_indices(6,1)].mean()); sb.append((I*B).sum(1).mean())
    print('  ',name,CLASSES[c],'cos same defect/diff bg %.2f ; same bg with vs without defect %.2f ; closer to bare bg than to same defect %.2f'%(np.mean(sd),np.mean(sb),np.mean(np.array(sb)>np.array(sd))),flush=True)
fr=A[:,4]; print('bg fail rate quiet/mid/noisy',[round(float(fr[np.isin(A[:,2],r)].mean()),3) for r in((1,2),(20,21),(38,39))],'n defects',[len(np.unique(A[A[:,1]==c][:,0])) for c in(6,2,4)],time.time()-t)
