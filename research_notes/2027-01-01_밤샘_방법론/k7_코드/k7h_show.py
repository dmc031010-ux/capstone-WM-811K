import numpy as np
O={}; [O.update(np.load(f"k7h_{i}.npy",allow_pickle=True).item()) for i in range(2)]; rng=np.random.default_rng(0); N=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
print("share of wafers with a full test group, by label")
for k,o in sorted(O.items(),key=lambda t:-len(t[1]["r"])): print("  %-11s step %s x%d: "%(k,o["v"],o["n"])+"  ".join("%s %.0f%% of %d"%(N[c] if c>=0 else "unlab",100*o["has"][o["y"]==c].mean(),(o["y"]==c).sum()) for c in range(-1,9) if (o["y"]==c).sum()>=3))
def mh(items):
    a=b=0
    for h1,n1,h0,n0 in items: t=n1+n0; a+=h1*(n0-h0)/t; b+=(n1-h1)*h0/t
    return a/max(b,1e-9)
def gate(keys,name):
    it=[]; sets=[]
    for k in keys:
        o=O[k]; s1,s0=o["has"][(o["y"]==6)&o["use"]],o["has"][(o["y"]==-1)&o["use"]]
        if len(s1) and len(s0): it.append((s1.sum(),len(s1),s0.sum(),len(s0))); sets.append((len(s1),s0.sum()+s1.sum(),len(s1)+len(s0)))
    obs=mh(it); perm=np.array([mh([(lambda h1:(h1,n1,tot-h1,m-n1))(rng.hypergeometric(tot,m-tot,n1)) for n1,tot,m in sets]) for _ in range(5000)]); print("%s: Scratch wafers %d in %d products, with a group %d; odds ratio %.2f, p %.4f"%(name,sum(x[1] for x in it),len(it),sum(x[0] for x in it),obs,(1+(perm>=obs).sum())/5001)); return obs,(1+(perm>=obs).sum())/5001,sum(x[1] for x in it)
r=gate([k for k in O if k!="52_59_2393"],"GATE B, other products"); print("GATE B","not readable (under 30)" if r[2]<30 else "PASS" if r[0]>=2 and r[1]<.01 else "FAIL"); gate(["52_59_2393"],"already seen, 52x59")
def side(rows,name):
    if len(rows)<3: return
    f=lambda x:x[:,2].sum()/max(x[:,3].sum(),1e-9); b=[f(rows[rng.integers(0,len(rows),len(rows))]) for _ in range(3000)]; lo,hi=np.quantile(b,[.025,.975]); print("  %-22s %4d lots, %5d wafers, dies next to a group %7d: failing %d, expected %.0f, ratio %.2f (%.2f to %.2f)"%(name,len(rows),rows[:,1].sum(),rows[:,4].sum(),rows[:,2].sum(),rows[:,3].sum(),f(rows),lo,hi)); return hi
print("GATE C, dies next to a group"); [side(o["rows"],k) for k,o in sorted(O.items(),key=lambda t:-len(t[1]["r"]))]; hi=side(np.concatenate([o["rows"] for o in O.values() if len(o["rows"])]),"ALL"); print("GATE C","(first half) test side" if hi<1.5 else "not test side")
