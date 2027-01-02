# is the higher none false-alarm in defect-prone products explained by shape? logistic with shape controls + within bins
import sys,numpy as np
SC=sys.argv[1];D=np.load(SC+'/anatomy.npz',allow_pickle=True);K=np.load(SC+'/shortcut_preds.npz')
lab,tr=D['lab'],D['tr'];d=D['dies'];fr=D['fails']/d;S=np.nan_to_num(D['S'])
prod=np.unique(np.stack([D['h'],D['w'],d],1),axis=0,return_inverse=True)[1].ravel()
n=prod.max()+1;c=np.bincount(prod[tr],minlength=n);dd=np.bincount(prod[tr],lab[tr]!=8,minlength=n)
from sklearn.linear_model import LogisticRegression as LR
from sklearn.preprocessing import StandardScaler as SS, SplineTransformer as ST
def sub(s):
    r=np.random.default_rng(s); return np.concatenate([(lambda i:i[:max(1,int(round(.05*len(i))))])(r.permutation(tr[lab[tr]==k])) for k in range(9)])
rf=D['rad_f']/np.maximum(D['rad_n'],1)
for M in ('R1','R0','RN'):
  for s in range(3):
    q=K[f'{M}{s}_A'][np.searchsorted(K['A'],tr)].argmax(1); L=sub(s); lc=np.bincount(prod[L],minlength=n); ld=np.bincount(prod[L],lab[L]!=8,minlength=n)
    m=(lab[tr]==8)&~np.isin(tr,L); p=(dd[prod[tr]]+.74)/(c[prod[tr]]+5); hi=(p>=.3)[m]; lo=(p<.05)[m]; y=(q!=8)[m]; k=hi|lo
    X=np.c_[np.log1p(np.abs(S)),np.log(d[tr])[:,None],np.log(fr[tr]+.001)[:,None],rf][m][k]; X=ST(5,degree=2,extrapolation='linear').fit_transform(SS().fit_transform(X))
    f=LR(C=1,max_iter=400).fit(np.c_[X],y[k]&lo[k] if 0 else y[k],sample_weight=None)
    g=LR(C=1,max_iter=400).fit(X[lo[k]],y[k][lo[k]]); e=g.predict_proba(X[hi[k]])[:,1]
    print(M,s,f'high-prior products: observed FP {100*y[k][hi[k]].mean():.1f}%  expected from shape+size (model fit on low-prior products) {100*e.mean():.1f}%  n={hi[k].sum()} products={len(np.unique(prod[tr][m][hi]))}  low-prior observed {100*y[k][lo[k]].mean():.2f}%')
