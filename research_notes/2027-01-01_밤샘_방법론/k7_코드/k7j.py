"""Reference for gate B: product 52x59. How many groups of 8 (edges allowed) does a wafer carry, by label; and two Scratch-labelled wafers as text."""
import sys, time
import numpy as np
src=open("k7d.py",encoding="utf8").read().split("r=np.flatnonzero")[0]; exec(src); r=np.flatnonzero((s==[H,W,D]).all(1)); M=load(r,H,W); die=(M>0).mean(0)>.5; F=(M==2)&die; del M; A=runs(F,-1); nx=np.zeros_like(F); nx[:,:-2,2:]=F[:,2:,:-2]; E=np.where(nx,0,A); c8=(E==8).sum((1,2)); lab=y[r]; n=F.sum((1,2)); N=["Center","Donut","Edge-Loc","Edge-Ring","Loc","Random","Scratch","Near-full","none"]
for c in range(-1,9):
    k=lab==c
    if k.any(): print("%-10s %5d wafers | groups of 8 per wafer: 0: %.0f%%, 1-2: %.0f%%, 3-5: %.0f%%, 6+: %.0f%% | median share of all failures that sit in groups %.0f%%"%(N[c] if c>=0 else "unlabelled",k.sum(),100*(c8[k]==0).mean(),100*((c8[k]>0)&(c8[k]<3)).mean(),100*((c8[k]>=3)&(c8[k]<6)).mean(),100*(c8[k]>=6).mean(),100*np.median(8*c8[k]/np.maximum(n[k],1))))
q=np.flatnonzero((lab==6)); q=q[np.argsort(-c8[q])]
for t in (q[len(q)//4],q[len(q)//2]):
    g=np.zeros((H,W),bool)
    for i,j in np.argwhere(E[t]==8):
        for a in range(8): g[i-2*a,j+2*a]=True
    print("\nScratch-labelled wafer, groups of 8:",c8[t],"(O = in a group, # = other failure)")
    for i in range(H): print("".join(" " if not die[i,j] else "O" if g[i,j] else "#" if F[t,i,j] else "." for j in range(W)))
