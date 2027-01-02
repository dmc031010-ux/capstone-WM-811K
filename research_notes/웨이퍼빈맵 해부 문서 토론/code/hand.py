# hand-feature + boosting vs CNN on the SAME hidden-train wafers, 5% labels
import sys,time,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as H, ExtraTreesClassifier as E
from sklearn.metrics import f1_score
SC=sys.argv[1];s=int(sys.argv[2]); D=np.load(SC+'/anatomy.npz',allow_pickle=True);K=np.load(SC+'/shortcut_preds.npz')
lab,tr=D['lab'],D['tr']; fr=(D['fails']/D['dies'])[tr]; rf=D['rad_f']/np.maximum(D['rad_n'],1); sf=np.sort(D['sec_f']/np.maximum(D['sec_n'],1),1)
S=np.nan_to_num(D['S']); X6=np.c_[S,fr]; X=np.c_[X6,rf,sf,D['dies'][tr]]
r=np.random.default_rng(s); L=np.concatenate([(lambda i:i[:max(1,int(round(.05*len(i))))])(r.permutation(tr[lab[tr]==c])) for c in range(9)])
a=np.isin(tr,L); y=lab[tr]; q=K[f'R1{s}_A'][np.searchsorted(K['A'],tr)].argmax(1)
o=[f'seed{s} n_lab {a.sum()} hidden {(~a).sum()}']
for n,x in (('blob6+failrate',X6),('all hand feats',X)):
    for nm,m in (('ET',E(300,class_weight='balanced',min_samples_leaf=2,n_jobs=2,random_state=s)),('HGB',H(max_iter=150,learning_rate=.08,random_state=s,class_weight='balanced'))):
        p=m.fit(x[a],y[a]).predict(x[~a]); f=f1_score(y[~a],p,average=None); o.append(f'{n} {nm} macro {f.mean():.4f} Scratch {f[6]:.3f}')
f=f1_score(y[~a],q[~a],average=None); o.append(f'R1 CNN macro {f.mean():.4f} Scratch {f[6]:.3f}'); print('\n'.join(o))
