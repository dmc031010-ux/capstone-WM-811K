import glob, numpy as np
N=["mirror up-down","mirror left-right","turn 180","right 1","left 1","down 1","up 1","down-right","up-left","down-left","up-right"]; INV=[0,1,2,4,3,6,5,8,7,10,9]
A=np.concatenate([np.load(f"s8b_{i}.npy") for i in range(16)]); r=A[:,0].astype(int); g=A[:,1].astype(int); Z=A[:,2:]; lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); num=np.load("wm811k_waferno.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy")
O=np.concatenate([np.load(q) for q in glob.glob("s8_hits_*.npy")]); O=O[O[:,0]==0]; known=np.unique(O[:,2:4].astype(int)); print("%d wafers, %d products, %d lots"%(len(r),len(np.unique(g)),len(np.unique(lot[r])))); k=~np.isin(r,known); G=np.unique(g); half=np.isin(g,G[np.random.default_rng(0).permutation(len(G))[::2]])
mx=Z.max(1); fa=[]; pw=np.zeros((2,11))
for a in (0,1):
    dev,te=(half==a)&k,(half!=a)&k; tau=np.quantile(mx[dev],.99); fa.append((mx[te]>tau).mean()); pw[a]=[(-Z[te,INV[t]]>tau).mean() for t in range(11)]; print("threshold %.1f, real false alarms %.2f%%"%(tau,100*fa[-1]))
for t in range(11): print("   %-18s caught from one map: %.1f%% / %.1f%%"%(N[t],*100*pw[:,t]))
print("MIRRORS %.1f%%  SHIFTS %.1f%%  false alarms %.2f%%"%(100*pw[:,:3].mean(),100*pw[:,3:].mean(),100*np.mean(fa)))
# lots
L,l=np.unique(lot[r],return_inverse=True); nl=np.bincount(l); LZ=np.stack([np.bincount(l,Z[:,t]) for t in range(11)],1); sg=np.stack([np.bincount(l,Z[:,t]>0) for t in range(11)],1)/nl[:,None]; best=LZ.argmax(1); fl=(LZ.max(1)>0)&(nl>=5)&(sg[np.arange(len(L)),best]>=.9); print("lots with 5+ wafers: %d; whole lot fits another placement better, 90%%+ of wafers agreeing: %d"%((nl>=5).sum(),fl.sum())); print("   by placement:",{N[t]:int((best[fl]==t).sum()) for t in range(11) if (best[fl]==t).any()}); gl=np.zeros(len(L),int); gl[l]=g; up=np.unique(s,axis=0)
for q in np.unique(gl[fl]): print("   product %s: %d flagged of %d lots (%s)"%(up[q].tolist(),(fl&(gl==q)).sum(),(gl==q).sum(),", ".join(N[t] for t in np.unique(best[fl&(gl==q)]))))
# real mirrored pairs
pos=-np.ones(len(lot),int); pos[r]=np.arange(len(r)); M={8:2,9:1,10:0}; R=[(lot[int(a)],lot[int(b)],M[int(m)],Z[pos[int(a)],M[int(m)]],Z[pos[int(b)],M[int(m)]]) for _,m,a,b,_,_ in O if pos[int(a)]>=0 and pos[int(b)]>=0 and int(m) in M]; print("real mirrored pairs scored: %d of %d"%(len(R),len(O)))
from collections import defaultdict
B=defaultdict(list)
for a,b,t,x,y in R: B[a,b,t].append((x,y))
ok=0; n=0
for (a,b,t),v in sorted(B.items()):
    v=np.array(v); d=v[:,0]-v[:,1]; agree=max((d>0).mean(),(d<0).mean()); n+=1; ok+=agree>=.9; print("   lots %d/%d %-17s %2d wafers, agree %.0f%%, mirrored one: %s, median |score| %.1f"%(a,b,N[t],len(v),100*agree,a if np.median(d)>0 else b,np.median(np.abs(d))/2)) if len(v)>=3 else None
print("lot pairs where 90%%+ of wafers agree: %d of %d (%.0f%%)"%(ok,n,100*ok/max(n,1)))
p=pw.mean(0); print("VERDICT (1)",p[:3].mean()>=.5 and np.mean(fa)<=.015,"(2)",p[3:].mean()>=.3 and np.mean(fa)<=.015,"(3)",ok>=.8*n)
np.savez("s8b_lots.npz",L=L,g=gl,LZ=LZ,sg=sg,n=nl,fl=fl,best=best)
