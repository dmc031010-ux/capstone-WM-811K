import numpy as np
from scipy.ndimage import label
Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); g=np.random.default_rng(5); A=np.load("v1_r1_s0.npz"); Ei,Ui=A["Ei"],A["Ui"]; Fi=np.load("y3_s0.npz")["Ui"]; fb=np.load("y3_blob.npy"); nd=int((Y[Ui]!=8).sum())
a=np.sort(g.choice(np.flatnonzero(Y[Ei]!=8),nd,replace=False)); b=np.sort(g.choice(len(Fi),24000-nd,replace=False)); assert (Y[Fi]==8).all() and not np.isin(np.r_[Ei[a],Fi[b]],Ui).any()
P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); HW=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); sh=np.array([0,2,4,6])
def blob(i):
    M=((P[i][:,:,None]>>sh)&3).reshape(96,96); H,W=min(HW[i,0],96),min(HW[i,1],96); f=M[np.ix_(((2*np.arange(H)+1)*96)//(2*H),((2*np.arange(W)+1)*96)//(2*W))]==2
    if not f.any(): return 0
    L,_=label(f,np.ones((3,3))); return np.bincount(L.ravel())[1:].max()
assert all(blob(Fi[k])==fb[k] for k in range(50))
np.save("y5_blob.npy",np.r_[[blob(i) for i in Ei[a]],fb[b]])
for s in range(3):
    A=np.load(f"v1_r1_s{s}.npz"); F=np.load(f"y3_s{s}.npz"); np.savez(f"y5_s{s}.npz",U=np.r_[A["E"][a],F["U"][b]],Ui=np.r_[Ei[a],Fi[b]],E=A["U"],Ei=A["Ui"])
print("pool",np.bincount(Y[np.r_[Ei[a],Fi[b]]],minlength=9),"test",np.bincount(Y[Ui],minlength=9))
