"""M10 관문: 라벨 절반 모델 -> 전체 모델의 변화를 더 이어 그린 답이 전체 모델보다 정확한가. 사용: python e1.py 시드 [--smoke|--gpusmoke]"""
import sys, time, json, numpy as np, torch; import m as M
from pick import load_net, predict_probs, T
s, D, O = M.seed, M.D, M.O; full, yf = M.lab, M.yl; H = M.hid[:: 400 if M.smoke else 1]; yh, dh = M.ds.labels[H], M.ds.dies[H]; perm = np.random.default_rng(900 + s).permutation(len(full)); Z = {}
for n, k in (("half", 2), ("quarter", 4)):
    t0 = time.time(); q = np.sort(perm[:len(full) // k]); M.lab, M.yl = full[q], yf[q]; net, lg = M.train("sup"); Z[n] = np.log(np.clip(predict_probs(net, M.ds, H, M.dev), 1e-7, 1)); print(n, np.bincount(M.yl, minlength=9).tolist(), lg[-1], "%.0fs" % (time.time() - t0), flush=True)
    if not M.smoke: torch.save(net.state_dict(), O + f"{n}_s{s}.pt")
Z["full"] = np.log(np.clip(predict_probs(load_net(O + f"sup_s{s}.pt", M.dev).eval(), M.ds, H, M.dev), 1e-7, 1)); f1 = lambda z: T._stratify(yh, np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True), dh)["all"]
if not M.smoke: np.savez(O + f"extrap_s{s}.npz", **{k: v.astype(np.float16) for k, v in Z.items()})
R = {"quarter": Z["quarter"], "half": Z["half"], "full": Z["full"]}
for b in ("half", "quarter"):
    for w in (-.5, .25, .5, 1.): R[f"{b} {w:+}"] = Z["full"] + w * (Z["full"] - Z[b])
for k, z in R.items(): r = f1(z); c = r["confusion"]; print(f"시드 {s} {k:14s} 숨긴 {r['macro_f1']:.4f} Scr {r['per_class_f1']['Scratch']:.3f} S>n {c[6][8]} n>S {c[8][6]}", flush=True)
