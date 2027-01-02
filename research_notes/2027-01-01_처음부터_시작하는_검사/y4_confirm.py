"""Fresh-pool check. Fixed before looking: blob top 20%. Others show sensitivity. usage: y4_confirm.py <seed>"""
src=open("x2_ask.py").read().split("G={}")[0].replace('x=np.load(f"x1_f{s}.npz"); ','').replace('u,e=Y[d["Ui"]]','n_=np.load(f"y3_s{s}.npz"); d=dict(U=n_["U"],Ui=n_["Ui"],E=d["E"],Ei=d["Ei"]); u,e=Y[d["Ui"]]'); exec(src)
b=np.load("y3_blob.npy"); rb=(b+np.random.default_rng(0).random(N)*.5).argsort().argsort()/N
if s==0:
    for q in(.1,.15,.2,.3,.5): k=rb>=1-q; print(f"keep {q:.0%}: defects {k[u!=8].mean():.3f} none {k[u==8].mean():.3f}")
for K in(10,20,30):
    for r in range(6):
        a,m=km(U,K,r); out.append(("plain clusters",K,*f1(lin(u[m][a])),len(np.unique(u[m])),(u[m]==8).sum(),K))
        for q in(.1,.15,.2,.3,.5):
            i=np.flatnonzero(rb>=1-q); a,m=km(U[i],K,r); t=np.full(N,8); t[i]=u[i[m]][a]; out.append((f"blob top {q:.0%}",K,*f1(lin(t)),len(np.unique(u[i[m]])),(u[i[m]]==8).sum(),K))
pickle.dump(out,open(f"x2_s{s}_y4.pkl","wb")); print(s,"%.0fs"%(time.time()-t0))
