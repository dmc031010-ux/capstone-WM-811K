"""K6. Process or tester? Parity test on dies that failed in both measurements of a wafer and on dies that changed between them."""
import time
import numpy as np
from peakmem import cap, peak
cap(0.9); t0=time.time(); tw=np.load("C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/r2_claude_lot/pairs.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); num=np.load("wm811k_waferno.npy"); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); V=np.array([[(b>>q)&3 for q in (0,2,4,6)] for b in range(256)],np.uint8); rng=np.random.default_rng(0)
tw=np.sort(tw,1); same=(num[tw[:,0]]==num[tw[:,1]])&(s[tw[:,0]]==s[tw[:,1]]).all(1)&(lot[tw[:,0]]!=lot[tw[:,1]]); print("pairs %d, same wafer number, product and different lots %d"%(len(tw),same.sum())); tw=tw[same&(s[tw[:,0],0]<=96)&(s[tw[:,0],1]<=96)]; key=lot[tw[:,0]].astype(np.int64)*100000+lot[tw[:,1]]; o=np.argsort(key,kind="stable"); tw,key=tw[o],key[o]; K,st,ct=np.unique(key,return_index=True,return_counts=True); print("lot pairs %d, with 12+ shared wafers %d"%(len(K),(ct>=12).sum()))
P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r")
def grid(r):
    h,w,_=s[r[0]]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); return (V[np.asarray(P[r])].reshape(-1,96,96)[:,ri][:,:,ci]==2).reshape(len(r),-1)
def test(M,odd,perm):
    x=M.astype(np.float32); ok=x.sum(1)>=2
    if ok.sum()<10 or min(odd[ok].sum(),(~odd[ok]).sum())<4: return np.nan
    x=x[ok]; x=x-x.mean(0); x/=np.sqrt((x**2).sum(1,keepdims=True))+1e-9; G=x@x.T; np.fill_diagonal(G,0); z=np.where(odd[ok],1.,-1.); Q=np.stack([z]+[z[np.argsort(perm[k][:len(z)])] for k in range(999)]); q=(Q@G*Q).sum(1); a=(Q>0).sum(1); return ((q>=q[0]-1e-9).sum())/1000
R=[]; use=np.flatnonzero(ct>=12)
for k in use:
    r=tw[st[k]:st[k]+ct[k]]; _,u=np.unique(num[r[:,0]],return_index=True); r=r[u]; odd=num[r[:,0]]%2==1
    if len(r)<12 or min(odd.sum(),(~odd).sum())<5: continue
    A,B=grid(r[:,0]),grid(r[:,1]); both=A&B; ch=A^B; thin=np.zeros_like(both)
    for i in range(len(r)):
        d=np.flatnonzero(both[i]); m=min(len(d),int(ch[i].sum())); thin[i,rng.choice(d,m,replace=False)]=True if m else False
    pm=rng.random((999,len(r))); R.append((lot[r[0,0]],lot[r[0,1]],len(r),both.sum(1).mean(),ch.sum(1).mean(),*[test(m,odd,pm) for m in (both,ch,thin,A&~B,B&~A,A,B)],*s[r[0,0]]))
R=np.array(R,float); np.save("k6.npy",R); print("lot pairs tested %d, products %d; per wafer: failed twice %.1f dies, changed %.1f"%(len(R),len(np.unique(R[:,-3:],axis=0)),R[:,3].mean(),R[:,4].mean()))
for n,c in (("(a) failed both times",5),("(b) changed between the two",6),("(c) failed both times, thinned to the count of (b)",7),("only first time",8),("only second time",9),("first measurement alone",10),("second measurement alone",11)): v=R[:,c]; k=~np.isnan(v); print("  %-52s split in %.1f%% of %d lots (p<=.01); p<=.05 %.1f%%"%(n,100*(v[k]<=.01).mean(),k.sum(),100*(v[k]<=.05).mean()))
k=~np.isnan(R[:,5])&~np.isnan(R[:,6]); print("both tests possible in %d lots: split only in (a) %d, only in (b) %d, in both %d"%(k.sum(),((R[k,5]<=.01)&(R[k,6]>.01)).sum(),((R[k,5]>.01)&(R[k,6]<=.01)).sum(),((R[k,5]<=.01)&(R[k,6]<=.01)).sum())); a,b,c=[np.nanmean(R[:,i]<=.01) for i in (5,6,7)]
print("VERDICT","process" if a>=.1 and b<=.03 and c>=2*b else "tester" if b>=.1 and a<=.03 else "mixed or not enough power","| %.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
