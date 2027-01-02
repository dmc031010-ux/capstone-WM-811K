"""Rank the pool without names, keep the top share, compare; then ask only inside it. usage: y2_keep.py <seed>"""
import sys; src=open("x2_ask.py").read().split("G={}")[0]; exec(src)
T=[np.load(f"y1_{a}.npz") for a in(0,8000,16000)]; re,tw=(np.concatenate([t[k] for t in T]) for k in("real","twin"))
def score(S,A,B):
    half=np.random.default_rng(0).permutation(N)%2; a=np.empty(N)
    for h in(0,1):
        k=half!=h; c=HistGradientBoostingClassifier(max_iter=80,random_state=0).fit(np.r_[A[k],B[k]],np.r_[np.ones(k.sum()),np.zeros(k.sum())]); a[~k]=c.decision_function(A[~k])
    return a
rk=lambda v:v.argsort().argsort()/N; S=z(x["rad"])
sc={"dead share":rk(re[:,2]),"densest patch":rk(re[:,0]),"largest blob":rk(re[:,1]),"twin test (net)":rk(score(S,U,S)),"gap to twin (net)":rk(np.linalg.norm(U-S,axis=1))}
sc["blob+patch+gap"]=rk(sc["densest patch"]+sc["largest blob"]+sc["gap to twin (net)"])
df=u!=8
if s==0:
    for n,v in sc.items():
        r=rk(v); print(f"{n:18s} AUC {(r[df].mean()*N-(df.sum())/2)/(~df).sum():.3f}",end=" ")
        for q in(.15,.2,.3): k=r>=1-q; print(f"| keep {q:.0%}: defects {k[df].mean():.2f} none {k[~df].mean():.2f} purity {df[k].mean():.2f}",end=" ")
        k=r>=.8; print("| @20% per name",[round(float(k[u==c].mean()),2) for c in range(8)])
for K in(10,20,30):
    for r in range(4):
        a,m=km(U,K,r); out.append(("plain clusters",K,*f1(lin(u[m][a])),len(np.unique(u[m])),(u[m]==8).sum(),K))
        for n in("largest blob","gap to twin (net)","blob+patch+gap"):
            i=np.flatnonzero(rk(sc[n])>=.8); a,m=km(U[i],K,r); t=np.full(N,8); t[i]=u[i[m]][a]; out.append((n+" top 20%",K,*f1(lin(t)),len(np.unique(u[i[m]])),(u[i[m]]==8).sum(),K))
pickle.dump(out,open(f"x2_s{s}_y.pkl","wb")); print(s,"%.0fs"%(time.time()-t0))
