"""관문: 5% 모델의 답을 글 모델의 반대쪽으로 밀면 비라벨의 이름이 더 정확해지나. 저장된 예측만 씀."""
import numpy as np; R="F:/umm_export/capstone-WM-811K/"; D="C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/30a07d24ee773f7a5ddf61a471c43811/cc/data/"
Y=np.load(D+"wm811k_labels.npy"); S=[np.load(D+f"splits/random_lab_s{s}.npy") for s in range(3)]; tr=np.setdiff1d(np.nonzero(Y>=0)[0],np.r_[np.load(D+"splits/random_va.npy"),np.load(D+"splits/random_te.npy")]); h=~np.isin(tr,np.concatenate(S)); y=Y[tr][h].astype(int)
def mf(p): c=np.bincount(y*9+p,minlength=81).reshape(9,9); return 100*(2*np.diag(c)/np.maximum(c.sum(0)+c.sum(1),1)).mean()
lg=lambda p:np.log(np.clip(p,1e-6,1)); al=(-.5,-.25,-.1,0,.1,.25,.5,1); print("밀기 세기",al)
for s in range(3):
    a=lg(np.load(R+f"results/label_pick/m5_s{s}.npy")[h]); t=lg(np.load(R+f"results/label_pick/pool_s{s}.npz")["p0"][h]); print(s,[round(mf((a+k*(a-t)).argmax(1)),2) for k in al],flush=True)
