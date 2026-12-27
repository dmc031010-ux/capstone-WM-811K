import json, os, sys, numpy as np
H=os.path.dirname(os.path.abspath(__file__)); D=sys.argv[1] if len(sys.argv)>1 else os.path.join(H,"runs")
K=dict(best=[.847156,.858315,.856521],late=[.839594,.845899,.845478],S=[.664384,.662069,.684211]); R=dict(best=[],late=[],S=[])
for s in range(3):
    f=json.load(open(os.path.join(D,f"PC_wc_lab0_s{s}.json"),encoding="utf-8"))["ft"]; v=f["val"]["all"]; c=v["confusion"]; h=f["history"]
    R["best"].append(v["macro_f1"]); R["late"].append(np.mean([x["val_macro_f1"] for x in h if x["epoch"]>=61])); R["S"].append(v["per_class_f1"]["Scratch"])
    print(f"s{s} k={f['k']} best={R['best'][-1]:.4f}@{f['best_epoch']} late={R['late'][-1]:.4f} S={R['S'][-1]:.4f} S->n={c[6][8]} n->S={c[8][6]} mem={f['peak_mem_mb']} sec={f['ft_sec']}",v["per_class_f1"])
d={q:np.array(R[q])-np.array(K[q]) for q in K}
for q in d: print(q,"PC",round(np.mean(R[q]),4),"K4",round(np.mean(K[q]),4),"diff",d[q].round(4),"mean",round(d[q].mean(),4))
print("1",bool((d["late"]>0).all() and d["late"].mean()>=.005),"2",bool(d["best"].mean()>=0),"3",bool(d["S"].mean()>=0))
