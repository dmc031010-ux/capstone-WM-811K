import json, sys, numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "C:/Users/annan/umm_y16")
from scipy.ndimage import label
from wafer.data import WM811K
from sklearn.metrics import roc_auc_score as auc
k = json.load(open("debate/y21/blind_key.json")); y = np.array(k["y"]); ix = np.array(k["idx"]); a = np.ones(len(y), int); a[json.load(open("debate/y21/blind_answers.json", encoding="utf8"))["not_scratch"]] = 0
print("none 중 Scratch 로 봄", a[y == 0].sum(), "/", (y == 0).sum(), "| 진짜 Scratch 중 Scratch 로 봄", a[y == 1].sum(), "/", (y == 1).sum())
print("none 인데 Scratch 로 본 번호", np.nonzero((y == 0) & (a == 1))[0].tolist()); print("Scratch 인데 아니라고 본 번호", np.nonzero((y == 1) & (a == 0))[0].tolist())
C = "C:/Users/annan/wafer_cache"; ds = WM811K(C, size=96, split_seed=0); sh = np.load(C + "/wm811k_shapes_dies.npy"); di = lambda h: ((np.arange(h) + .5) * 96 / h).astype(int); F = []
for i in ix:
    h, w = sh[i, :2]; g = ds.fetch([i], "cpu")[0, 0].numpy()[di(h)][:, di(w)]; lb, n = label(g == 2, np.ones((3, 3))); p = np.argwhere(lb == np.bincount(lb.ravel())[1:].argmax() + 1)
    q = p / [h, w]; F.append([len(p), np.linalg.norm(q.max(0) - q.min(0)), (g == 2).sum() / (g > 0).sum(), np.linalg.norm(q.mean(0) - .5) * 2])
F = np.array(F)
for j, n in enumerate(["덩어리 칩 수", "덩어리 길이/지름", "불량률", "중심에서 거리"]): print(f"{n}: none {np.median(F[y==0,j]):.3f} Scratch {np.median(F[y==1,j]):.3f} AUC {auc(y, F[:, j]):.3f}")
m = a == 1; print("내가 Scratch 로 본 것만, 길이: none %.3f Scratch %.3f AUC %.3f" % (np.median(F[m & (y == 0), 1]), np.median(F[m & (y == 1), 1]), auc(y[m], F[m, 1])))
P = [np.load(f"runs/y16/ver3ft_resnet18_K4_wc_lab0_s{s}_valprobs.npz") for s in range(3)]; pos = {v: j for j, v in enumerate(P[0]["val_idx"])}; q = np.mean([z["last"] for z in P], 0)[[pos[i] for i in ix], 6]
print("같은 100장 K4 3개 평균 Scratch 확률 AUC %.3f | 내 판단 AUC %.3f" % (auc(y, q), auc(y, a))); r = [16, 17, 65, 71, 96]; print("비슷한 다섯 장 y", y[r], "순번", ix[r], "크기", sh[ix[r], :2].tolist())
