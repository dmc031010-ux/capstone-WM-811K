"""Gate B1 and the stop rule of 사전등록_2.md from the finished runs. usage: judge_b1.py STEPS"""
import glob
import json
import re
import sys

import numpy as np

KNOWN = ["fail rate", "autocorrelation", "Fourier", "epoch folding chi2", "fold, whole wafer", "known tools + trees"]
runs = {}
for f in sorted(glob.glob(f"runs_b/s?_f?_{sys.argv[1]}.json")):
    s, d = map(int, re.search(r"s(\d)_f(\d)", f).groups())
    runs[s, d] = {n: float(np.mean(v)) for n, v in json.load(open(f))["planted"].items()}
names = list(next(iter(runs.values())))
print("found % at 1 % false alarms, mean over five kill probabilities")
print(f"{'':24}" + " ".join(f"s{s}f{d}".rjust(7) for s, d in runs) + "     mean")
for n in names:
    r = [q[n] for q in runs.values()]
    print(f"{n:24}" + " ".join(f"{x:7.1f}" for x in r) + f"  {np.mean(r):7.1f}")
best = max(KNOWN, key=lambda n: np.mean([q[n] for q in runs.values()]))                # one tool for all runs, the strongest on average
g = np.array([q["cell"] - q["gap"] for q in runs.values()]); t = np.array([q["cell"] - q[best] for q in runs.values()])
print(f"cell - gap net: {np.round(g, 1)} mean {g.mean():+.1f} | cell - best known tool ({best}): {np.round(t, 1)} mean {t.mean():+.1f}")
print("B1", "PASS" if len(runs) == 6 and min(g.mean(), t.mean()) >= 5 and min(g.min(), t.min()) > 0 else "not passed (or not all six runs yet)")
if len(runs) == 2:
    print("stop rule:", "STOP" if t.min() < 0 or g.min() < 0 or t.mean() < 2 else "continue with seeds 1 and 2")
