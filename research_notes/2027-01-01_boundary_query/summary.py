"""bbq.py 결과 집계와 관문 1 판정. 사용: summary.py OUT [--test]  (--test는 Val 관문을 통과한 뒤에만)"""
import json
import os
import sys

import numpy as np

out, split = sys.argv[1], "test" if "--test" in sys.argv else "val"
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
NAMES, RULES, NS = "Center Donut Edge-Loc Edge-Ring Loc Random Scratch Near-full none".split(), ("margin", "name", "badge", "pair"), (1384, 6919)
SEEDS = [s for s in range(3) if all(os.path.exists(f"{out}/s{s}/{r}_{n}.json") for r in RULES for n in NS)]
load = lambda f: json.load(open(f, encoding="utf-8"))
M = {(r, n): [load(f"{out}/s{s}/{r}_{n}.json") for s in SEEDS] for r in RULES for n in NS}
f1 = {k: np.array([d["best"][split]["all"]["macro_f1"] for d in v]) for k, v in M.items()}
base = {}
for n, g in ((1384, lambda s: load(f"{REPO}/results/label_pick/s{s}/rand1_1384.json")["best"][split]),
             (6919, lambda s: load(f"{REPO}/results/tourney_ft_wmr131k_rzp_diegrid/seed{s}/wmr131k_rzp_diegrid_metrics.json")[{"val": "val", "test": "test_argmax"}[split]])):
    try:
        base[n] = np.array([g(s)["all"]["macro_f1"] for s in SEEDS])
    except FileNotFoundError:
        base[n] = None
print("시드", SEEDS, "|", split)
for n in NS:
    if base[n] is not None:
        print(f"{n} 무작위    {base[n].mean():.4f}", base[n].round(4))
    for r in RULES:
        d = M[r, n]
        cm = np.mean([x["best"][split]["all"]["confusion"] for x in d], 0)
        print(f"{n} {r:7s} {f1[r, n].mean():.4f} {f1[r, n].round(4)} 마지막 {np.mean([x['last'][split]['all']['macro_f1'] for x in d]):.4f} S→none {cm[6][8]:.1f} none→S {cm[8][6]:.1f} "
              f"Small/Large {np.mean([x['best'][split]['small_lt1200']['macro_f1'] for x in d]):.3f}/{np.mean([x['best'][split]['large_ge1200']['macro_f1'] for x in d]):.3f} "
              f"종류별 {np.mean([[x['best'][split]['all']['per_class_f1'][c] for c in NAMES] for x in d], 0).round(3).tolist()} 장수 {np.mean([x['counts'] for x in d], 0).round().astype(int).tolist()}")
both = {r: np.concatenate([f1[r, n] for n in NS]) for r in RULES}
riv = max(RULES[:-1], key=lambda r: both[r].mean())
diff = (both["pair"] - both[riv]) * 100
print(f"\n가장 강한 상대 {riv}: 차이 {diff.round(2).tolist()} 평균 {diff.mean():+.2f}%p, {(diff > 0).sum()}/{len(diff)}승")
a, b = diff.mean() >= 1.0 and (diff > 0).sum() >= 5 / 6 * len(diff), base[6919] is not None and (f1["pair", 6919] - base[6919]).mean() * 100 >= 1.5
print("(가)", "통과" if a else "실패", f"| (나) 무작위 5%보다 {(f1['pair', 6919] - base[6919]).mean() * 100:+.2f}%p", "통과" if b else "실패")
