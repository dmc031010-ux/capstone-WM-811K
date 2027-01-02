import glob, numpy as np
from collections import Counter
N=["right 1","down 1","down-right 1","down-left 1","left 1","up 1","up-left 1","up-right 1","turn 180","mirror left-right","mirror up-down","transpose","quarter turn A","quarter turn B","anti-transpose"]
O=np.concatenate([np.load(f) for f in sorted(glob.glob("s8_hits_*.npy"))]); s=np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); lot=np.load("F:/umm_export/capstone-WM-811K/results/lot_recurrence/wm811k_lot.npy"); num=np.load("wm811k_waferno.npy"); y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy"); f=np.load("F:/umm_export/umm_records/wafer_cache/fail_ratio.npy")
print(len(glob.glob("s8_hits_*.npy")),"parts; real",(O[:,0]==0).sum(),"control",(O[:,0]==1).sum())
for m in range(15): print("%-18s real %4d control %4d"%(N[m],((O[:,1]==m)&(O[:,0]==0)).sum(),((O[:,1]==m)&(O[:,0]==1)).sum()))
R=O[O[:,0]==0]; a,b=R[:,2].astype(int),R[:,3].astype(int); print("different wafers involved:",len(np.unique(np.r_[a,b])),"products",len(np.unique(s[a],axis=0)),"lot pairs",len(set(zip(lot[a],lot[b]))))
for (h,w,d,m),k in Counter((*map(int,s[i]),N[int(t)]) for i,t in zip(a,R[:,1])).most_common(20): print("  product %dx%d, %d dies: %-18s %d pairs"%(h,w,d,m,k))
for (x,z,m),k in Counter((int(lot[i]),int(lot[j]),N[int(t)]) for i,j,t in zip(a,b,R[:,1])).most_common(25): q=[(int(num[i]),round(float(c),2),round(float(e),2)) for i,j,c,e,t in zip(a,b,R[:,4],R[:,5],R[:,1]) if lot[i]==x and lot[j]==z and N[int(t)]==m]; print("  lots %d and %d (%s): %d wafers, e.g. number/shifted/in place %s"%(x,z,m,k,q[:4]))
print("labels of the wafers involved:",Counter(y[np.unique(np.r_[a,b])].tolist())); print("failing share quantiles",np.round(np.quantile(f[np.unique(np.r_[a,b])],[.1,.5,.9]),3)); C=O[O[:,0]==1]; print("control pairs by product:",Counter(tuple(map(int,s[int(i)])) for i in C[:,2]).most_common(6))
