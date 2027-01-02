import sys; sys.argv=["race.py","none","0"]; from race import *; from explain import *
z=Pool(0); e,_=encoder(); e.load_state_dict(torch.load(OUT+"wmr131k_rzp_simclr_s0_4000.pt",map_location="cpu",weights_only=True)["enc"]); e.eval(); g=np.random.default_rng(1)
k=np.concatenate([g.permutation(np.flatnonzero(z.e==c))[:n] for c,n in zip(range(9),[120]*8+[500])]); xe=unpack2bit(packed(z.Ei[k])); w=np.array([(z.w[z.e==c].sum())/(z.e[k]==c).sum() for c in z.e[k]]); R={}
def f1(q): c=np.zeros((9,9)); np.add.at(c,(z.e[k],q),w); f=200*np.diag(c)/(c.sum(0)+c.sum(1)+1e-9); return f
with torch.inference_mode():
    fe,ve=polar(xe); re=profile(fe,ve); he=F.normalize(e(to_input(xe)),dim=1)
    for d in range(5):
        h=np.random.default_rng([0,11,d]); i=np.concatenate([h.permutation(np.flatnonzero(z.u==c))[:11] for c in range(9)]); y=z.u[i]; xu=unpack2bit(packed(z.Ui[i])); fu,vu=polar(xu); ru=profile(fu,vu); A1=fraction(fe,ve,re,ru).numpy(); A2=fraction(fu,vu,ru,re).numpy().T; hs=(he@F.normalize(e(to_input(xu)),dim=1).T).numpy(); px=(F.normalize(F.avg_pool2d((xe==2).float(),4).flatten(1),dim=1)@F.normalize(F.avg_pool2d((xu==2).float(),4).flatten(1),dim=1).T).numpy()
        for n,S in(("SimCLR 1-NN",hs),("pixel cosine",px),("j explains i",A1),("i explains j",A2),("both (mean)",(A1+A2)/2),("both (min)",np.minimum(A1,A2))): R.setdefault(n,[]).append(f1(y[S.argmax(1)]))
for n,x in R.items(): print(f"{n:14s} {np.mean(x):.1f} | "+" ".join("%.0f"%q for q in np.mean(x,0)))
