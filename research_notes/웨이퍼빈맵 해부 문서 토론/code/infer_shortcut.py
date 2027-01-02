# inference only, no training. Saves argmax/probs for train+val, all zero-fail wafers, shuffled-val and erased-val
import sys,os,json,time,numpy as np,torch
R=r'F:\umm_export\capstone-WM-811K'; sys.path.insert(0,R); os.chdir(R)
from wafer import models as wm
from wafer.data import unpack2bit,_resize_nearest,pack2bit
SC=sys.argv[1]; D=np.load(SC+'/anatomy.npz',allow_pickle=True)
P=np.load(r'F:\umm_export\umm_models\wafer_cache\wm811k_96_packed.npy',mmap_mode='r')
lab=np.load(r'F:\umm_export\umm_models\wafer_cache\wm811k_labels.npy'); assert (lab==D['lab']).all()
tr,va=D['tr'],D['va']; h,w=D['h'],D['w']
A=np.sort(np.concatenate([tr,va])); Z=np.flatnonzero(D['fails']==0)
rng=np.random.default_rng(0); vs=va[np.maximum(h,w)[va]<=96]
shuf=np.empty((len(vs),96,24),np.uint8); er=shuf.copy()
for j,i in enumerate(vs):
    m=unpack2bit(torch.from_numpy(P[i][None].copy())).numpy()[0,0].astype(np.uint8)
    ri=((np.arange(96)+.5)*h[i]/96).astype(int); ci=((np.arange(96)+.5)*w[i]/96).astype(int)
    n=m[np.searchsorted(ri,np.arange(h[i]))][:,np.searchsorted(ci,np.arange(w[i]))]
    v=n[n>0]
    if j<300: assert (v==2).sum()==D['fails'][i] and len(v)==D['dies'][i],(i,len(v),D['dies'][i])
    e=n.copy(); e[n>0]=1; er[j]=pack2bit(_resize_nearest(e[None],96))[0]
    n[n>0]=rng.permutation(v); shuf[j]=pack2bit(_resize_nearest(n[None],96))[0]
print('perturb ok',len(vs),flush=True)
@torch.no_grad()
def run(m,get,n):
    o=[]
    for s in range(0,n,1024):
        x=unpack2bit(torch.from_numpy(get(s,min(n,s+1024))).cuda()); o.append(m(wm.to_input(x)).float().softmax(1).cpu().numpy())
    return np.concatenate(o).astype(np.float32)
T='results/tourney_ft_wmr131k_rzp'; Q=r'F:\umm_export\umm_models\wafer_cache\strong_recipe_audit\resnet18\p0.05'
out={'A':A,'Z':Z,'vs':vs}
for nm,arch,f,mj in (('R1','wmr131k_rzp',T+'_diegrid/seed{}/wmr131k_rzp_diegrid_best.pt',T+'_diegrid/seed{}/wmr131k_rzp_diegrid_metrics.json'),('R0','wmr131k_rzp',T+'/seed{}/wmr131k_rzp_nossl_best.pt',T+'/seed{}/wmr131k_rzp_nossl_metrics.json'),('RN','resnet18',Q+r'\seed{}\resnet18_nossl_best.pt','results/strong_recipe_audit/resnet18/p0.05/seed{}/resnet18_nossl_metrics.json')):
  for s in range(3):
    t=time.time(); m=wm.build_model(arch,9).cuda(); m.load_state_dict(torch.load(f.format(s),map_location='cpu',weights_only=True)); m.eval()
    pa=run(m,lambda a,b:np.asarray(P[A[a:b]]),len(A)); q=pa[np.searchsorted(A,va)].argmax(1)
    C=np.zeros((9,9),int); np.add.at(C,(lab[va],q),1); C0=np.array(json.load(open(mj.format(s),encoding='utf8'))['val']['all']['confusion'])
    print(nm,s,'val confusion L1 diff vs stored',abs(C-C0).sum(),end=' ')
    out[f'{nm}{s}_A']=pa; out[f'{nm}{s}_Z']=run(m,lambda a,b:np.asarray(P[Z[a:b]]),len(Z)); out[f'{nm}{s}_sh']=run(m,lambda a,b:shuf[a:b],len(vs)); out[f'{nm}{s}_er']=run(m,lambda a,b:er[a:b],len(vs))
    print(round(time.time()-t),'s',flush=True)
np.savez(SC+'/shortcut_preds.npz',**out)
import ctypes,ctypes.wintypes as W
class C_(ctypes.Structure): _fields_=[('cb',W.DWORD),('pf',W.DWORD)]+[(k,ctypes.c_size_t) for k in 'pws ws a b c d pu ppu'.split()]
c=C_(); c.cb=ctypes.sizeof(c); G=ctypes.windll.kernel32.GetCurrentProcess; G.restype=W.HANDLE; f=ctypes.windll.psapi.GetProcessMemoryInfo; f.argtypes=[W.HANDLE,ctypes.c_void_p,W.DWORD]; f(G(),ctypes.byref(c),c.cb); print('peak RAM GB',c.pws/1e9)
