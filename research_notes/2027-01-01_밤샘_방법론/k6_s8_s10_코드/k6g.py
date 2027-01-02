"""K6g (exploratory, no gate). Do failures that appear only in the second test step have an odd/even split of their own? Compared with first-step failures thinned to the same count per wafer. usage: k6g.py <part> <parts>"""
import sys
src=open("k6f.py",encoding="utf8").read().split("for i in fresh[part::parts]:")[0]; exec(src); R=[]
for i in use[part::parts]:
    r=np.c_[a,b][st[i]:st[i]+ct[i]]; _,u=np.unique(num[r[:,0]],return_index=True); r=r[u]; odd=num[r[:,0]]%2==1; A,B=grid(r[:,0]),grid(r[:,1]); new=B&~A; n=new.sum(1); k=n>=2
    if k.sum()<12 or min(odd[k].sum(),(~odd[k]).sum())<5: continue
    th=np.zeros_like(new)
    for j in range(len(r)): d=np.flatnonzero(A[j]); th[j,rng.choice(d,min(len(d),int(n[j])),replace=False)]=True
    pm=rng.random((999,len(r))); R.append((la[i],np.median(n[k]),test(new,odd,pm),test(th,odd,pm),test(A,odd,pm),*s[r[0,0]]))
np.save(f"k6g_{part}.npy",np.array(R,float)); print("part",part,len(R),"lots","%.0fs"%(time.time()-t0))
