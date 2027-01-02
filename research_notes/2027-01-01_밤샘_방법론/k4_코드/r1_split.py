"""Share of lots with an odd/even split found from (a) whole maps, (b) our classifier's 36 features, (c) its defect probability, (d) the failing share. Same lots, same 400 shuffles, p <= 0.01."""
import numpy as np
from peakmem import cap, peak
cap(1.0)
z=np.load("r1_sees.npz"); g=np.load("gram48.npz"); C=g["C"][z["pick"]]; f=g["f"][z["pick"]]; N=len(C); X=z["feat"].reshape(N,25,-1); L=z["logit"].reshape(N,25,9); p=np.exp(L-L.max(2,keepdims=True)); p/=p.sum(2,keepdims=True); d=1-p[:,:,8]; pred=L.argmax(2); s=np.arange(25); rng=np.random.default_rng(0)
z0=np.where(s%2==1,1/12,-1/13); Z=np.stack([z0]+[rng.permutation(z0) for _ in range(400)]).astype(np.float32); K=np.einsum("ri,rj->rij",Z,Z).reshape(401,625)
def test(G): t=G.reshape(N,625)@K.T; return (1+(t[:,1:]>=t[:,:1]-1e-6*np.abs(t[:,:1])).sum(1))/401
R=X-X.mean(1,keepdims=True); W=R.reshape(-1,R.shape[2]); cov=W.T@W/len(W); e,U=np.linalg.eigh(cov); wh=(R@U)/np.sqrt(e+1e-3*e.max()); un=wh/np.sqrt((wh*wh).sum(2,keepdims=True)+1e-12); gram=lambda x: np.einsum("nik,njk->nij",x,x)
one=lambda v: gram((v-v.mean(1,keepdims=True))[:,:,None]); tests={"whole map (48x48)":C,"classifier: 36 features":gram(R),"classifier: 36 features, whitened":gram(wh),"classifier: whitened, unit length":gram(un),"classifier: defect probability":one(d),"classifier: defect score (logit)":one(np.log((d+1e-6)/(1-d+1e-6))),"failing share":one(f)}
P={k:test(v) for k,v in tests.items()}; m=P["whole map (48x48)"]<=.01; print("%d random full lots; split found (p <= 0.01, chance 1%%) and, among the lots found from maps, p <= 0.05"%N)
for k,v in P.items(): print("  %-36s %5.1f%%   %5.1f%%"%(k,100*(v<=.01).mean(),100*(v[m]<=.05).mean()))
print("predicted names in split lots (share of wafers called none): %.1f%%, other lots %.1f%%"%(100*(pred[m]==8).mean(),100*(pred[~m]==8).mean())); a=(pred[m]==8).mean(1); print("split lots where every wafer is called none: %.1f%%; at least 23 of 25: %.1f%%"%(100*(a==1).mean(),100*(a>=.92).mean())); print("peak",peak())
