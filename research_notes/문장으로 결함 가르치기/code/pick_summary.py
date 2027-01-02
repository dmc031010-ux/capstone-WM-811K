"""pick.py 결과 집계와 판정. 사용: pick_summary.py OUT 1384|6919"""
import json
import os
import sys

import numpy as np

out, N = sys.argv[1], int(sys.argv[2])
NAMES = "Center Donut Edge-Loc Edge-Ring Loc Random Scratch Near-full none".split()
SEEDS = [s for s in range(3) if os.path.isdir(f"{out}/s{s}")]


def row(name):
    R = [json.load(open(f"{out}/s{s}/{name}.json", encoding="utf-8")) for s in SEEDS if os.path.exists(f"{out}/s{s}/{name}.json")]
    if len(R) < len(SEEDS):
        return None
    f = lambda k, sp, g: np.array([g(r[k][sp]) for r in R], float)
    mac, no_nf = lambda x: x["all"]["macro_f1"], lambda x: np.mean([v for c, v in x["all"]["per_class_f1"].items() if c != "Near-full"])
    d = {f"{sp}": f("best", sp, mac) for sp in ("val", "test")}
    d.update(both=(d["val"] + d["test"]) / 2, both8=(f("best", "val", no_nf) + f("best", "test", no_nf)) / 2,
             last=(f("last", "val", mac) + f("last", "test", mac)) / 2,
             S_val=f("best", "val", lambda x: x["all"]["per_class_f1"]["Scratch"]), S_test=f("best", "test", lambda x: x["all"]["per_class_f1"]["Scratch"]),
             S2n=f("best", "test", lambda x: x["all"]["confusion"][6][8]), n2S=f("best", "test", lambda x: x["all"]["confusion"][8][6]),
             small=f("best", "test", lambda x: x["small_lt1200"]["macro_f1"]), large=f("best", "test", lambda x: x["large_ge1200"]["macro_f1"]),
             counts=np.mean([r["counts"] for r in R], 0), pc={c: np.mean([(r["best"]["val"]["all"]["per_class_f1"][c] + r["best"]["test"]["all"]["per_class_f1"][c]) / 2 for r in R]) for c in NAMES})
    return d


rows = {n: row(n) for n in [f"{a}{r}_{b}" for b in ((277, 1384) if N == 1384 else (1384, 6919)) for r in (1, 2) for a in ("rand", "km", "tab", "ours")]}
print("| 조건 | Val | Test | 시드별 (Val+Test)/2 | NF 뺀 8종 | 마지막 step | Scratch V/T | S→none | none→S | Small/Large |\n|---|---|---|---|---|---|---|---|---|---|")
for n, d in rows.items():
    if d:
        print(f"| {n} | {d['val'].mean():.4f} | {d['test'].mean():.4f} | {' '.join(f'{v:.3f}' for v in d['both'])} | {d['both8'].mean():.4f} | {d['last'].mean():.4f} | "
              f"{d['S_val'].mean():.3f}/{d['S_test'].mean():.3f} | {d['S2n'].mean():.1f} | {d['n2S'].mean():.1f} | {d['small'].mean():.3f}/{d['large'].mean():.3f} |")
print("\n평균 장수", NAMES)
for n, d in rows.items():
    if d:
        print(f"  {n:10s}", d["counts"].round(1).tolist(), "| F1", {c: round(v, 3) for c, v in d["pc"].items()})
o, riv = rows.get(f"ours2_{N}"), [n for n in (f"rand2_{N}", f"km2_{N}", f"tab2_{N}") if rows.get(n)]
if o and len(riv) == 3:
    b = max(riv, key=lambda n: rows[n]["both"].mean()); r = rows[b]; diff = (o["both"] - r["both"]) * 100; d8 = (o["both8"] - r["both8"]) * 100
    print(f"\n가장 강한 상대 {b}: 차이 {diff.round(1).tolist()} 평균 {diff.mean():+.2f}%p | 8종 {d8.round(1).tolist()} 평균 {d8.mean():+.2f}%p | 마지막 step {((o['last'] - r['last']) * 100).round(1).tolist()}")
    if N == 1384:
        ga, gb = diff.mean() >= 1.5 and (diff > 0).all() and d8.mean() >= 1.0, o["val"].mean() > .8235 and o["test"].mean() > .8401
        print("(가) 문장의 몫:", "통과" if ga else "실패", "| (나) 라벨 5배 쓴 ver3보다 높음:", "통과" if gb else "실패", "=> 1단계", "통과" if ga and gb else "탈락")
    else:
        q = rows[f"rand1_{N}"]; g1 = (o["val"] - q["val"]).mean() * 100, (o["test"] - q["test"]).mean() * 100
        print(f"무작위 5%와의 차이 Val {g1[0]:+.2f} Test {g1[1]:+.2f}%p => 2단계", "통과" if min(g1) >= 1.5 and diff.mean() >= 0 else "탈락")
