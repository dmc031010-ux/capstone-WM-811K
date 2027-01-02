import os; os.environ["OMP_NUM_THREADS"]="4"
import numpy as np
from sklearn.cluster import KMeans
Y=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_labels.npy")
for K in(10,20,30):
    R=[]
    for s in range(3):
        d=np.load(f"v1_r1_s{s}.npz"); U=d["U"]; u=Y[d["Ui"]]; U=((U-U.mean(0))/U.std(0)).astype("f4")
        for r in range(3): m=KMeans(K,n_init=1,random_state=100*s+r,max_iter=40).fit(U).transform(U).argmin(0); R.append(np.bincount(u[m],minlength=9))
    R=np.array(R); print(K,"questions per name",R.mean(0).round(1),"names found %.1f"%(R>0).sum(1).mean())
print("pool",np.bincount(u))
