"""K6e. Survivor test on the periodic failures found by the other tab: are they in the wafer (reticle) or in the measurement (probe card)?"""
import sys, time
import numpy as np
exec(open("k6.py",encoding="utf8").read().split("R=[]; use=")[0]); z=np.load("F:/umm_export/capstone-WM-811K/research_notes/2027-01-01_wafer_folding/lots.npz"); TT,AA,AB,meta,beg,end=z["T"][0],z["ARG"][0],z["AB"],z["meta"],z["beg"],z["end"]; lo=np.minimum(TT[0::2],TT[1::2]); c=np.nonzero((AA[0::2]==AA[1::2]).all(1)&(lo>=4))[0]; first={int(a):int(b) for a,b in tw}; second=set(tw[:,1].tolist()); Q=[]; info=[]; nf=ns=0
for i in c:
    g=meta[2*i,0]; w0=np.arange(beg[g],end[g]); a,b=AB[AA[2*i,0]]; ph=AA[2*i,1]; r=np.array([(x,first[x]) for x in w0.tolist() if x in first]); nf+=len(r)>0; ns+=any(x in second for x in w0.tolist())
    if len(r)<4: continue
    h,w,_=s[r[0,0]]; ri=((np.arange(h)+.5)*96/h).astype(int); ci=((np.arange(w)+.5)*96/w).astype(int); die=(V[np.asarray(P[r[0,0]])].reshape(96,96)[ri][:,ci]>0).reshape(-1); A,B=grid(r[:,0]),grid(r[:,1]); new=(B&~A).astype(np.float32); A=A.astype(np.float32); al=1-A; I,J=np.mgrid[:h,:w]; sig=((I%a==ph//b)&(J%b==ph%b)).reshape(-1)&die; ot=die&~sig
    Q.append([A[:,sig].sum(),sig.sum()*len(r),A[:,ot].sum(),ot.sum()*len(r),new[:,sig].sum(),al[:,sig].sum(),new[:,ot].sum(),al[:,ot].sum()]); info.append((h,w,int(a),int(b),len(r)))
Q=np.array(Q,float); print("lots with a confirmed lattice %d; with wafers that have a later step %d; that are themselves the later step %d; usable (4+ wafers) %d"%(len(c),nf,ns,len(Q)))
if len(Q):
    def est(Q): k=Q.sum(0)+1e-9; x=np.log((k[0]/k[1])/(k[2]/k[3])); y=np.log((k[4]/k[5])/(k[6]/k[7])); return np.exp(x),np.exp(y),y/(.885*x)
    e=est(Q); b=np.array([est(Q[rng.integers(0,len(Q),len(Q))]) for _ in range(2000)]); ci=np.quantile(b,[.025,.975],0); print("new failures at lattice dies %.0f, elsewhere %.0f"%(Q[:,4].sum(),Q[:,6].sum())); print("R1 %.2f (%.2f to %.2f)  R2 %.2f (%.2f to %.2f)  q %.2f (%.2f to %.2f)"%(e[0],*ci[:,0],e[1],*ci[:,1],e[2],*ci[:,2]))
    for i,q in zip(info,Q): print("   %dx%d period %dx%d, %d wafers: first step %.3f vs %.3f, new failures %d of %d vs %d of %d"%(*i,q[0]/q[1],q[2]/q[3],q[4],q[5],q[6],q[7])) if len(Q)<=30 else None
    print("VERDICT","too few" if len(Q)<10 or Q[:,4].sum()<30 else "in the wafer" if e[2]>=.5 and ci[0,2]>0 else "in the measurement" if ci[1,2]<.5 else "unknown")
