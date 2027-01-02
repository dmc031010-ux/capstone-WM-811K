"""K7b (looking only). Dies that fail together although they are not simply neighbours: residual correlation at every offset, spikes that appear in both halves of the lots. usage: k7b.py <part> <parts>"""
import sys, time
import numpy as np
src=open("k7a.py",encoding="utf8").read().split("def auto(")[0].replace("c[k]>=2500","c[k]>=1200").replace("][:48]","][:120]"); exec(src)
def acf(R,ok):
    h,w=ok.shape; H,W=2*h,2*w; S=np.zeros((H,W)); 
    for a in range(0,len(R),256): f=np.fft.rfft2(R[a:a+256],(H,W)); S+=np.fft.irfft2((np.abs(f)**2).sum(0),(H,W))
    f=np.fft.rfft2(ok.astype(float),(H,W)); n=np.round(np.fft.irfft2(np.abs(f)**2,(H,W))); return np.fft.fftshift(S),np.fft.fftshift(n)
for k in big[part::parts]:
    r=np.flatnonzero(g==k); r=np.sort(rng.choice(r,min(len(r),3000),replace=False)); h,w,d=u[k]; M=load(r,h,w); die=(M>0).mean(0)>.5; F=(M==2)&die; n=F.sum((1,2)); q=(n>=3)&(n<=.3*d); F=F[q]; l=lot[r[q]]; ul,li=np.unique(l,return_inverse=True); hf=rng.permutation(len(ul))[li]%2; R,ok=resid(F,die); C=[]
    for t in (0,1): S,m=acf(R[hf==t],ok); C.append(np.where(m>.25*ok.sum(),S/np.maximum(m,1)/max((hf==t).sum(),1),np.nan))
    Z=[]
    for c0 in C:
        p=np.pad(c0,2,constant_values=np.nan); nb=np.stack([p[2+i:2+i+c0.shape[0],2+j:2+j+c0.shape[1]] for i in range(-2,3) for j in range(-2,3) if (i,j)!=(0,0)]); Z.append(c0-np.nanmedian(nb,0))
    lim=[6*1.4826*np.nanmedian(np.abs(z-np.nanmedian(z))) for z in Z]; hit=(Z[0]>lim[0])&(Z[1]>lim[1])&(C[0]>.01)&(C[1]>.01); L=[]
    for a,b in np.argwhere(hit):
        dr,dc=a-h,b-w
        if dr<0 or (dr==0 and dc<=0) or max(abs(dr),abs(dc))<=1: continue
        L.append((min(C[0][a,b],C[1][a,b]),dr,dc))
    L.sort(reverse=True); at=lambda dr,dc:(C[0][h+dr,w+dc]+C[1][h+dr,w+dc])/2; out.append((int(k),len(F),len(ul),at(0,1),at(1,0),at(1,1),at(1,-1),len(L)))
    print("%3dx%-3d %4d dies %4d wafers %3d lots | next in row %.3f, in column %.3f, diagonals %.3f %.3f | spikes %d: %s"%(h,w,d,len(F),len(ul),at(0,1),at(1,0),at(1,1),at(1,-1),len(L)," ".join("(%d,%+d) %.3f"%(a,b,v) for v,a,b in L[:7])),flush=True)
np.save(f"k7b_{part}.npy",np.array(out,float)); print("part",part,"%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
