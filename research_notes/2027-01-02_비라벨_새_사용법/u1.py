"""천장 진단: 비라벨에 붙인 가짜 이름을 완벽하게 거를 수 있다면 얼마나 오르나. 사용: python u1.py 시드 [--gpusmoke]"""
import json, time, numpy as np, torch, m as M
from pick import predict_probs, load_net, T
s, O, L = M.seed, M.O, M.ds.labels; H = M.hid; p = np.load(O + f"extrap_s{s}.npz")["full"].argmax(1); h = np.random.default_rng(70 + s).random(len(H)) < .5; A, B = H[h], H[~h]; pa = p[h].astype(L.dtype); ok = pa == L[A]
lab, yl = M.lab, M.yl; B = B[::400] if M.smoke else B; print("풀", len(A), "모델이 맞힌 비율 %.4f" % ok.mean(), "틀린 장수", int((~ok).sum()), flush=True)
def show(n, net, t0):
    r = {k: T._stratify(L[i], predict_probs(net, M.ds, i, M.dev), M.ds.dies[i])["all"] for k, i in (("hidden", B), ("val", M.ds.va[::40] if M.smoke else M.ds.va))}; c = r["hidden"]["confusion"]
    print(f"시드 {s} {n:8s} 숨긴 절반 {r['hidden']['macro_f1']:.4f} Val {r['val']['macro_f1']:.4f} Scr {r['hidden']['per_class_f1']['Scratch']:.3f} S>n {c[6][8]} n>S {c[8][6]} {time.time()-t0:.0f}s", flush=True)
    if not M.smoke: json.dump(r, open(O + f"ceil_{n}_s{s}.json", "w"))
show("sup", load_net(O + f"sup_s{s}.pt", M.dev).eval(), time.time())
for n, i, y in (("self", A, pa), ("filter", A[ok], pa[ok]), ("true", A, L[A])):
    t0 = time.time(); M.lab, M.yl = np.concatenate([lab, i]), np.concatenate([yl, y]); net, lg = M.train("sup"); show(n, net, t0)
