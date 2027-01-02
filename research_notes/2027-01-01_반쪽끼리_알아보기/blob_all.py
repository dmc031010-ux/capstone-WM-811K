"""모든 웨이퍼의 가장 큰 불량 덩어리(die 수). usage: blob_all.py <part> <parts>"""
import sys,time,numpy as np
from scipy.ndimage import label
from peakmem import cap,peak
cap(1.0); k,n=int(sys.argv[1]),int(sys.argv[2]); t=time.time(); O="F:/umm_export/umm_models/wafer_cache/ver3/blob_%d.npy"%k
P=np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy",mmap_mode="r"); HW=np.minimum(np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy",mmap_mode="r")[:,:2],96); L=len(P); a,b=L*k//n,L*(k+1)//n
B=np.zeros(b-a,"u2"); S=np.ones((3,3)); sh=np.array([0,2,4,6]); C={}
ix=lambda m:C.setdefault(m,((2*np.arange(m)+1)*96)//(2*m))
for s in range(a,b,4096):
    Q=np.array(P[s:min(s+4096,b)])
    for j,q in enumerate(Q):
        f=((q[:,:,None]>>sh)&3).reshape(96,96)[np.ix_(ix(int(HW[s+j,0])),ix(int(HW[s+j,1])))]==2
        if f.any(): B[s+j-a]=np.bincount(label(f,S)[0].ravel())[1:].max()
np.save(O,B); print(k,"%.0fs %.2fGB"%(time.time()-t,peak()[0]))
