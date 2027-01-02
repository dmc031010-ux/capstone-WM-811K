"""K6h = second registered part of K6f: K6d's measurement (labelled defects) on lots never used for K6. usage: k6h.py"""
import sys, time, io, contextlib
import numpy as np
with contextlib.redirect_stdout(io.StringIO()): exec(open("k6.py",encoding="utf8").read().split("R=[]; use=")[0])
y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); N=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
O=np.concatenate([np.load(f"s10_{i}.npy") for i in range(12)]); a,b=O[:,0].astype(int),O[:,1].astype(int); gap=lot[b]-lot[a]; k=(O[:,4]/O[:,2]>=.98)&(gap>0)&(gap<=5); a,b=a[k],b[k]; used=np.load("k6.npy")[:,:2].astype(int).reshape(-1)
key=lot[a].astype(np.int64)*100000+lot[b]; o=np.argsort(key,kind="stable"); a,b,key=a[o],b[o],key[o]; K,st,ct=np.unique(key,return_index=True,return_counts=True); la,lb=K//100000,K%100000; best={}
for i in np.argsort(-ct,kind="stable"):
    if la[i] not in best: best[la[i]]=i
use=sorted(i for i in best.values() if ct[i]>=5); fresh=[i for i in use if la[i] not in used and lb[i] not in used]; tw=np.c_[a,b]; lab=np.where(y[a]>=0,y[a],y[b]); inf=np.concatenate([np.arange(st[i],st[i]+ct[i]) for i in fresh])
print("fresh lot pairs",len(fresh),"| wafers by label:",{(N[c] if c>=0 else "unlabelled"):int((lab[inf]==c).sum()) for c in range(-1,9)}); src=open("k6d.py",encoding="utf8").read()
exec("def smooth"+src.split("def smooth")[1].split("Q=[]; C=[]; F=.885")[0]); body="Q=[]; C=[]; F=.782\n"+src.split("Q=[]; C=[]; F=.885\n")[1].split("Q=np.array(Q); C=np.array(C)")[0].replace("for k in range(len(K)):","for k in fresh:").replace("sib=np.flatnonzero(l==-1)","sib=np.flatnonzero((l==-1)|(l==8))"); assert "for k in fresh" in body and "(l==8)" in body
fin="def est"+src.split("def est")[1].split("if mode==")[0]
for mode in ("defect","none"):
    exec(body); Q=np.array(Q); C=np.array(C); exec(fin); print("==",mode)
    if mode=="defect": ci=line("ALL DEFECTS",np.ones(len(C),bool)); [line(N[c],C[:,0]==c) for c in range(7)]; F=.885; line("ALL, old f 0.885",np.ones(len(C),bool)); F=.782
    else: line("ordinary wafers as if defect",np.ones(len(C),bool))
print("%.0fs, peak RAM %.2f GB"%(time.time()-t0,peak()[0]))
