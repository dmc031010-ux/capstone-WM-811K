"""K7 gates B and C. Tag every wafer of the confirmed products that carries a full test group; compare labels; compare the dies next to a group with the same places in lot mates without a group. usage: k7h.py <part> <parts>"""
import sys, time
import numpy as np
src=open("k7g.py",encoding="utf8").read().split("for h,w,d,n0,k in big[part::parts]:")[0]; exec(src); y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); R=[x for i in range(3) for x in np.load(f"k7g_{i}.npy",allow_pickle=True)]; ok=[x for x in R if x[5] is not None and x[5][9]]; ok.sort(key=lambda x:-x[3]); out={}
for x in ok[part::parts]:
    h,w,d=x[:3]; v,n=x[5][0],x[5][1]; a,b=D[v]; k=h*10**8+w*10**5+d; r=np.flatnonzero(key==k); M=np.concatenate([load(r[t:t+1000],h,w) for t in range(0,len(r),1000)]); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; q=F.sum((1,2)); use=(q>=2)&(q<=.15*d); G=F.copy(); G[~use]=False; fixed=G.mean(0)>.3; die=die&~fixed; G&=die
    qi,i,j,m=starts(G,die,a,b); z=m==n; qi,i,j=qi[z],i[z],j[z]; P0=np.bincount(i*w+j,minlength=h*w); Z=P0>=max(2,.05*P0.max()); z=Z[i*w+j]; qi,i,j=qi[z],i[z],j[z]; has=np.zeros(len(r),bool); has[qi]=True
    mem=np.zeros_like(G); [mem.__setitem__((qi,i+a*t,j+b*t),True) for t in range(n)]; nb=np.zeros_like(G)
    for da in (-1,0,1):
        for db in (-1,0,1):
            if da or db: I=slice(max(0,da),h+min(0,da)); J=slice(max(0,db),w+min(0,db)); I0=slice(max(0,-da),h+min(0,-da)); J0=slice(max(0,-db),w+min(0,-db)); nb[:,I,J]|=mem[:,I0,J0]
    nb&=die[None]&~mem; l=np.asarray(lot[r]); ul,li=np.unique(l,return_inverse=True); rows=[]
    for g in range(len(ul)):
        t=np.flatnonzero(li==g); e=t[has[t]]; c=t[~has[t]&use[t]]
        if len(e)==0 or len(c)<3: continue
        base=G[c].mean(0); N=nb[e]; rows.append((ul[g],len(e),(G[e]&N).sum(),(N*base[None]).sum(),N.sum(),G[e][:,die].mean(),base[die].mean()))
    out["%d_%d_%d"%(h,w,d)]=dict(v=(a,b),n=n,r=r,has=has,y=y[r],rows=np.array(rows,float),use=use)
np.save(f"k7h_{part}.npy",out,allow_pickle=True); print("part",part,"%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
