"""채점 웨이퍼의 가장 큰 불량 덩어리 die 수 (y5_pool.py의 blob과 같은 식)."""
import numpy as np; from scipy.ndimage import label
W = "C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/a199de6b93e9ff9ec5f0b0b7a8aa726b/unl/"; P = np.load("F:/umm_export/umm_models/wafer_cache/wm811k_96_packed.npy", mmap_mode="r"); HW = np.load("F:/umm_export/umm_records/wafer_cache/wm811k_shapes_dies.npy"); sh = np.array([0, 2, 4, 6])
def blob(i):
    M = ((P[i][:, :, None] >> sh) & 3).reshape(96, 96); H, L = min(HW[i, 0], 96), min(HW[i, 1], 96); f = M[np.ix_(((2 * np.arange(H) + 1) * 96) // (2 * H), ((2 * np.arange(L) + 1) * 96) // (2 * L))] == 2
    return np.bincount(label(f, np.ones((3, 3)))[0].ravel())[1:].max() if f.any() else 0
d = np.load(W + "y5_s0.npz"); b = np.load(W + "y5_blob.npy"); assert all(blob(d["Ui"][k]) == b[k] for k in range(100)); np.save("eblob.npy", np.array([blob(i) for i in d["Ei"]])); print("ok")
