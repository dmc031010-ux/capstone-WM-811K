"""K7 gate A. Learn the parallel-test layout (step, number of dies, start positions) on half of the lots, check it on the other half; the mirrored step is the control. Then mark every wafer that carries a group. usage: k7g.py <part> <parts>"""
import sys, time
import numpy as np
src=open("k7f.py",encoding="utf8").read().split('if __name__=="__main__":')[0].replace("p[3]>=150","p[3]>=300"); exec(src); res=[]; grp=[]
def starts(F,die,a,b):
    """(wafer, row, column of the first die, length) of every run that is closed at both ends by good dies inside the wafer"""
    L=ends(F,a,b); q,i,j=np.nonzero(L); n=L[q,i,j].astype(int); h,w=die.shape; i2,j2=i+a,j+b; i1,j1=i-a*n,j-b*n; k=(i2>=0)&(i2<h)&(j2>=0)&(j2<w)&(i1>=0)&(i1<h)&(j1>=0)&(j1<w); q,i1,j1,n,i2,j2=q[k],i1[k],j1[k],n[k],i2[k],j2[k]; k=die[i2,j2]&die[i1,j1]; return q[k],i1[k]+a,j1[k]+b,n[k]
def spike(c,n): return c[n]/max(np.sqrt((c[n-1]+.5)*(c[n+1]+.5)),.5)
def judge(ca,cb,Pa,Pb,cells):
    """best (step, n) on A (named by its shortest step), then the three checks on B"""
    best=None
    for v in range(len(D)):
        for n in range(2,X-1):
            z=spike(ca[v],n)
            if ca[v][n]>=30 and z>=2 and (best is None or ca[v][n]*np.log(z)>best[0]): best=(ca[v][n]*np.log(z),v,n)
    if best is None: return None
    _,v,n=best
    for m in (4,3,2):
        a,b=D[v]
        if a%m==0 and b%m==0 and (a//m,b//m) in D:
            v0=D.index((a//m,b//m)); c=[x for x in range(m*n-m+1,m*n+1) if x<X-1 and ca[v0][x]>=30 and spike(ca[v0],x)>=2]
            if c: n=max(c,key=lambda x:ca[v0][x]); v=v0; break
    Z=Pa[(v,n)]>=max(2,.05*Pa[(v,n)].max()); b=Pb[v]; inn=b[n][Z].sum()/max(b[n].sum(),1); o=sum(b[m] for m in range(1,X) if m!=n and m>=2); out_=o[Z].sum()/max(o.sum(),1); lift=inn/max(out_,1e-3); ok=spike(cb[v],n)>=2 and cb[v][n]>=30 and lift>=1.5; return v,n,ca[v][n],spike(ca[v],n),cb[v][n],spike(cb[v],n),lift,Z.sum()/cells,inn,ok
for h,w,d,n0,k in big[part::parts]:
    r=np.flatnonzero(key==k); r=np.sort(rng.choice(r,min(len(r),4000),replace=False)); l=np.asarray(lot[r]); ul,li=np.unique(l,return_inverse=True); half=(rng.permutation(len(ul))%2)[li]; M=np.concatenate([load(r[a:a+1000],h,w) for a in range(0,len(r),1000)]); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; q=F.sum((1,2)); F[(q<2)|(q>.15*d)]=False; fixed=F[half==0].mean(0)>.3; die=die&~fixed; F&=die; one=[]
    C=np.zeros((2,len(D),X+2)); Pos=[{},{}]; Pa={}
    for v,(a,b) in enumerate(D):
        pass
        qi,i,j,n=starts(F,die,a,b); n=np.minimum(n,X)
        for t in (0,1):
            m=half[qi]==t; C[t,v]=np.bincount(n[m],minlength=X+2)
            if t==0:
                for x in range(2,X-1):
                    if C[0,v][x]>=30 and spike(C[0,v],x)>=2: y=m&(n==x); Pa[(v,x)]=np.bincount(i[y]*w+j[y],minlength=h*w)
            else: y=m&(n>=1); Pos[1][v]=np.bincount(n[y]*h*w+i[y]*w+j[y],minlength=(X+1)*h*w).reshape(X+1,h*w)
    one.append(judge(C[0],C[1],Pa,Pos[1],int(die.sum())))
    if one[0] is None: one.append(None)
    else:
        v,n=one[0][0],one[0][1]; a,b=D[v]; mv=D.index((a,-b)) if a and b else D.index((b,a)) if a==0 else D.index((0,a)); ca,cb=C[0,mv],C[1,mv]; one.append((mv,n,ca[n],spike(ca,n),cb[n],spike(cb,n),np.nan,0,0,spike(cb,n)>=2 and cb[n]>=30 and spike(ca,n)>=2 and ca[n]>=30))
    res.append((h,w,d,n0,len(r),one[0],one[1]))
np.save(f"k7g_{part}.npy",np.array(res,object),allow_pickle=True); print("part",part,"products",len(res),"%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
