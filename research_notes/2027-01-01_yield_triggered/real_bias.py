"""WM-811K의 실제 라벨은 불량률에 따라 붙었는가. 지도는 보지 않고 라벨 유무, 불량률, 제품(die 수), lot만 쓴다."""
import numpy as np
C = "F:/umm_export/umm_records/wafer_cache/"; lab = np.load(C + "wm811k_labels.npy"); fr = np.load(C + "fail_ratio.npy"); sh = np.load(C + "wm811k_shapes_dies.npy"); lot = np.load("C:/Users/HoMe/AppData/Roaming/orca/chat-scratch/f42998fa33b0a255106a199141395654/lot.npy")
L = lab >= 0; print("불량률 범위", fr.min().round(4), fr.max().round(3), "| 라벨 있음", L.sum(), "| lot", lot.min(), lot.max())
e = [0, .01, .02, .04, .06, .08, .10, .13, .17, .25, .4, 1.01]
def table(m, name):
    print(f"\n{name}: 웨이퍼 {m.sum()}, 라벨 비율 {L[m].mean()*100:.1f}%"); print("불량률 구간(%) | 웨이퍼 | 라벨 비율(%) | 라벨 중 결함 비율(%)")
    for a, b in zip(e[:-1], e[1:]):
        k = m & (fr >= a) & (fr < b)
        if k.sum() >= 50: q = k & L; print(f"  {a*100:4.0f}-{min(b,1)*100:3.0f} | {k.sum():6d} | {L[k].mean()*100:5.1f} | {(lab[q] != 8).mean()*100 if q.any() else float('nan'):5.1f}")
early = lot <= 40000; table(early, "앞 lot (1~40000)"); table(~early, "뒤 lot (40001~)")
# 같은 lot 안에서: 라벨이 붙은 웨이퍼가 안 붙은 형제보다 불량률이 높은가 (제품, 시기 차이를 없앰)
for m, name in ((early, "앞 lot"), (~early, "뒤 lot")):
    i = np.nonzero(m)[0]; i = i[np.argsort(lot[i], kind="stable")]; cut = np.nonzero(np.diff(lot[i]))[0] + 1; win = n = top = mix = 0; size = []
    for g in np.split(i, cut):
        a = L[g]
        if 0 < a.sum() < len(g):
            x, z = fr[g[a]], fr[g[~a]]; mix += 1; win += (x[:, None] > z[None]).mean() + .5 * (x[:, None] == z[None]).mean(); top += a[np.argmax(fr[g])]; size.append(a.mean())
    print(f"{name}: 라벨이 일부만 붙은 lot {mix}개(평균 {np.mean(size)*100 if size else 0:.0f}%에 라벨) | 라벨 있는 쪽의 불량률이 더 높을 확률 {win/max(mix,1):.3f} (우연 0.5) | lot에서 가장 불량률이 높은 웨이퍼에 라벨이 있는 비율 {top/max(mix,1):.3f}")
# 이름별로 앞/뒤
N9 = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full", "none"]
print("이름별 불량률 중앙값(%) 앞 / 뒤:", {n: (round(float(np.median(fr[early & (lab == k)]) * 100), 1), round(float(np.median(fr[~early & (lab == k)]) * 100), 1), int((early & (lab == k)).sum()), int((~early & (lab == k)).sum())) for k, n in enumerate(N9)})
