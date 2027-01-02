import json,sys,numpy as np
D=np.load(sys.argv[1]+'/anatomy.npz',allow_pickle=True); K=np.load(sys.argv[1]+'/shortcut_preds.npz')
_,iv,ct=np.unique(D['hsh'],return_inverse=True,return_counts=True); z=D['fails']==0; dup=ct[iv]>1
print('dup',dup.sum(),'dup&zero',(dup&z).sum(),'zero',z.sum(),'zero labelled',(z&(D['lab']>=0)).sum())
for nm,p in (('R1','results/tourney_ft_wmr131k_rzp_diegrid/seed{}/wmr131k_rzp_diegrid_metrics.json'),('R0','results/tourney_ft_wmr131k_rzp/seed{}/wmr131k_rzp_nossl_metrics.json'),('RN','results/strong_recipe_audit/resnet18/p0.05/seed{}/resnet18_nossl_metrics.json')):
  for sp in ('val','test_argmax'):
    for g in ('small_lt1200','large_ge1200'):
      v=[json.load(open(p.format(s),encoding='utf8')).get('x') or json.load(open(p.format(s),encoding='utf8')).get(sp,json.load(open(p.format(s),encoding='utf8')).get('test'))[g] for s in range(3)]
      print(nm,sp,g,v[0]['n'],'macro',[round(x['macro_f1'],3) for x in v],round(np.mean([x['macro_f1'] for x in v]),3),'scr',round(np.mean([x['scratch_f1'] for x in v]),3))
lab,d=D['lab'],D['dies']; te=D['te']
for nm,m in (('test small',d[te]<1200),('test large',d[te]>=1200)): print(nm,np.bincount(lab[te][m],minlength=9))
from sklearn.metrics import f1_score
A,va,tr=K['A'],D['va'],D['tr']
def sub(s):
    r=np.random.default_rng(s); return np.concatenate([(lambda i:i[:max(1,int(round(.05*len(i))))])(r.permutation(tr[lab[tr]==c])) for c in range(9)])
for s in range(3):
    h=~np.isin(A,sub(s))&~np.isin(A,va); I=A[h]; q=K[f'R1{s}_A'][h].argmax(1); y=lab[I]
    print('hidden R1 s',s,'all',round(f1_score(y,q,average='macro'),4),*[(n,round(f1_score(y[m],q[m],average='macro',labels=range(9)),4),'scr',round(f1_score(y[m]==6,q[m]==6),3)) for n,m in (('small',d[I]<1200),('large',d[I]>=1200))])
zz=K['Z']; un=lab[zz]<0; P=np.stack([D['h'],D['w'],D['dies']],1); pid=np.unique(P,axis=0,return_inverse=True)[1].ravel(); nl=~np.isin(pid[zz],pid[lab>=0])
for M in ('R1','R0','RN'): print('blank',M,[(round(100*(K[f'{M}{s}_Z'].argmax(1)!=8).mean(),2),round(100*(K[f'{M}{s}_Z'][nl].argmax(1)!=8).mean(),2)) for s in range(3)],'n unlabelled-product',nl.sum())
