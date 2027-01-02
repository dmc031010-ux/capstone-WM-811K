import sys,numpy as np
from scipy.stats import rankdata
SC=sys.argv[1]; D=np.load(SC+'/anatomy.npz',allow_pickle=True); K=np.load(SC+'/shortcut_preds.npz')
lab=D['lab'];tr,va=D['tr'],D['va'];h,w,d,f=D['h'],D['w'],D['dies'],D['fails'];num=np.array([int(x[3:]) for x in D['lot']])
prod=np.unique(np.stack([h,w,d],1),axis=0,return_inverse=True)[1].ravel(); A=K['A'];Z=K['Z'];vs=K['vs']
clu=np.full(len(lab),np.nan); clu[tr]=np.nan_to_num(D['S'][:,1])
def sub(s):
    r=np.random.default_rng(s); return np.concatenate([(lambda i:i[:max(1,int(round(.05*len(i))))])(r.permutation(tr[lab[tr]==c])) for c in range(9)])
def auc(s,y):
    if y.sum()==0 or (~y).sum()==0: return np.nan
    r=rankdata(s); return (r[y].sum()-y.sum()*(y.sum()+1)/2)/y.sum()/(~y).sum()
def wauc(s,y,g):
    o=np.argsort(g,kind='stable'); b=np.flatnonzero(np.diff(g[o]))+1; n=t=0
    for ix in np.split(o,b):
        p=y[ix].sum()*(~y[ix]).sum()
        if p: n+=p*auc(s[ix],y[ix]); t+=p
    return n/t
cnt=np.bincount(prod[tr],minlength=prod.max()+1); dd=np.bincount(prod[tr],(lab[tr]!=8)*1.,minlength=prod.max()+1); pr=(dd+.148*5)/(cnt+5)
era=num>40000
for M in ('R1','R0','RN'):
    R=[]
    for s in range(3):
        p=K[f'{M}{s}_A']; hid=~np.isin(A,sub(s)); I=A[hid]; q=p[hid]; y=lab[I]; L=np.log(q+1e-12); g=prod[I]; g2=g*2+era[I]
        sn=(y==6)|(y==8); ss=(L[:,6]-L[:,8])[sn]; ys=y[sn]==6; de=-L[:,8]+np.log1p(-np.minimum(q[:,8],1-1e-7)); yd=y!=8
        r={'SvN pooled':auc(ss,ys),'SvN in-product':wauc(ss,ys,g[sn]),'SvN in-prod+era':wauc(ss,ys,g2[sn]),'DvN pooled':auc(de,yd),'DvN in-product':wauc(de,yd,g),'DvN in-prod+era':wauc(de,yd,g2)}
        a=q.argmax(1); nn=(y==8)&~np.isnan(clu[I]); lo=pr[g]<.05; hi=pr[g]>=.3
        cb=np.digitize(clu[I],[4,7,10,14,20,40]); W=[];
        x1=x2=t=0
        for b in range(7):
            u=nn&(cb==b)&lo; v=nn&(cb==b)&hi
            if u.sum()>20 and v.sum()>20: k=v.sum(); x1+=k*(a[u]!=8).mean(); x2+=k*(a[v]!=8).mean(); t+=k
        r['none FP% lowprior prod']=100*(a[nn&lo]!=8).mean(); r['none FP% highprior']=100*(a[nn&hi]!=8).mean(); r['clu-matched low']=100*x1/t; r['clu-matched high']=100*x2/t; r['n none highprior']=(nn&hi).sum()
        df=yd&~np.isnan(clu[I]); x1=x2=t=0
        for c in range(8):
          for b in range(7):
            u=df&(y==c)&(cb==b)&lo; v=df&(y==c)&(cb==b)&hi
            if u.sum()>=10 and v.sum()>=10: k=u.sum(); x1+=k*(a[u]==8).mean(); x2+=k*(a[v]==8).mean(); t+=k
        r['defect miss% matched low']=100*x1/t; r['defect miss% matched high']=100*x2/t
        yv=lab[vs]!=8; pv=pr[prod[vs]]
        for t_ in ('sh','er'):
            e=K[f'{M}{s}_{t_}']; e8=-np.log(e[:,8]+1e-12); r[t_+' %defect']=100*(e.argmax(1)!=8).mean(); r[t_+' AUC orig label']=auc(e8,yv); r[t_+' %def low']=100*(e.argmax(1)!=8)[pv<.05].mean(); r[t_+' %def high']=100*(e.argmax(1)!=8)[pv>=.3].mean()
            fr=f[vs]/d[vs]; m=(fr>.05)&(fr<.2); r[t_+' fr5-20 low/high']=100*(e.argmax(1)!=8)[m&(pv<.05)].mean(); r[t_+' fr5-20 high']=100*(e.argmax(1)!=8)[m&(pv>=.3)].mean()
        z=K[f'{M}{s}_Z'].argmax(1); r['blank %defect']=100*(z!=8).mean(); r['blank %Scr']=100*(z==6).mean()
        ms=np.maximum(h,w)[I]; big=ms>96; mid=(d[I]>=2000)&~big
        r['n big']=big.sum()
        for nm,m in (('big',big),('ctl',mid)):
            r[nm+' nScr']=(m&(y==6)).sum(); r[nm+' Scr recall']=100*(a[m&(y==6)]==6).mean(); r[nm+' Scr->none']=100*(a[m&(y==6)]==8).mean(); r[nm+' defect recall']=100*(a[m&yd]!=8).mean(); r[nm+' none FP']=100*(a[m&(y==8)]!=8).mean(); r[nm+' acc']=100*(a[m]==y[m]).mean()
        R.append(r)
    print('##',M)
    for k in R[0]: print(f'{k:28s}',*[f'{r[k]:9.3f}' for r in R],f'  mean {np.mean([r[k] for r in R]):.3f}')
y=lab[vs]!=8; print('product prior AUC on vs',auc(pr[prod[vs]],y),'cells low/high n',(pr[prod[vs]]<.05).sum(),(pr[prod[vs]]>=.3).sum())
