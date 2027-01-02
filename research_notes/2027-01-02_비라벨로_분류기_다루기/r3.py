"""3회차 흘러드는 정보. 사용: r3.py SEED --data D [--steps N --cpu --out O]"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "문장으로 결함 가르치기", "code"))
import pick as P
from pick import wm, A, T
from peakmem import peak
ap = argparse.ArgumentParser(); ap.add_argument("seed", type=int); ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/head_unl/leak")
ap.add_argument("--steps", type=int, default=1680); ap.add_argument("--cpu", action="store_true"); a = ap.parse_args()
s, dev, t0 = a.seed, torch.device("cpu" if a.cpu else "cuda"), time.time(); os.makedirs(a.out, exist_ok=True)
ds = P.Pool(a.data, dev); lab = np.load(os.path.join(a.data, "splits", f"random_lab_s{s}.npy")); hid = np.setdiff1d(ds.tr, lab)
AUX = torch.randn(36, 4, generator=torch.Generator().manual_seed(4000 + s)).to(dev) / 6
vidx = ds.va if not a.cpu else ds.va[:512]

def start(enc_seed):
    P.set_seed(s); return P.load_net(os.path.join(a.data, f"enc_s{enc_seed}.pt"), dev, encoder=True)     # fc 시작값은 시드 s로 같다
def val(m):
    c = P.compute_metrics(ds.labels[vidx], P.predict_probs(m, ds, vidx, dev)); cm = np.array(c["confusion"])
    return dict(macro=c["macro_f1"], scratch=c["per_class_f1"]["Scratch"], s2n=int(cm[6, 8]), n2s=int(cm[8, 6]))
def train(m, idx, prob, target=None):
    """target이 없으면 진짜 이름으로 배우고, 있으면 (선생, 'aux'|'cls')를 따라 한다."""
    P.set_seed(s); rng = np.random.default_rng(s); best = -1.
    o = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-4); sch, sc = T._make_scheduler(o, a.steps, max(a.steps // 12, 1)), torch.amp.GradScaler(enabled=dev.type == "cuda")
    for t in range(1, a.steps + 1):
        m.train(); b = idx[rng.choice(len(idx), 256, p=prob)]
        with torch.no_grad(): x = wm.to_input(A.hflip(A.rotate(ds.fetch(b, dev))))
        o.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            if target is None: loss = F.cross_entropy(m(x), torch.from_numpy(ds.labels[b]).to(dev))
            else:
                tm, kind = target
                with torch.no_grad(): ft = tm.encode_with_spatial(x)[0].float(); qt = ft @ AUX if kind == "aux" else tm.fc(ft).float()
                f = m.encode_with_spatial(x)[0].float()
                loss = ((f @ AUX - qt) ** 2).mean() / SD if kind == "aux" else F.kl_div(m.fc(f).float().log_softmax(1), qt.log_softmax(1), log_target=True, reduction="batchmean")
        sc.scale(loss).backward()
        if t == 1: print("   첫 손실 %.3f" % loss.item(), "| fc 기울기", m.fc.weight.grad is not None, flush=True)
        k0 = sc.get_scale(); sc.step(o); sc.update()
        if sc.get_scale() >= k0: sch.step()
        if target is None and t % max(a.steps // 30, 1) == 0:
            v = val(m)
            if v["macro"] > best: best, keep, bv = v["macro"], {k: z.detach().clone() for k, z in m.state_dict().items()}, v
    assert np.isfinite(loss.item())
    if target is None: m.load_state_dict(keep); return m, bv
    return m, dict(val(m), last_loss=loss.item())

js = os.path.join(a.out, f"s{s}.json"); R = json.load(open(js)) if os.path.exists(js) else {}
plab, uni = P.sample_prob(ds.labels[lab], np.ones(len(lab)), 0.), lambda ix: np.full(len(ix), 1 / len(ix))
def put(k, v): R[k] = v; json.dump(R, open(js, "w")); print(k, v, "%.0fs" % (time.time() - t0), flush=True)
tp = os.path.join(a.out, f"T_s{s}.pt")
if "T" not in R: m, v = train(start(s), lab, plab); torch.save(m.state_dict(), tp); put("T", v)
tm = P.load_net(tp, dev).eval()
with torch.no_grad():
    z = tm.encode_with_spatial(wm.to_input(ds.fetch(hid[:1024], dev)))[0].float() @ AUX; SD = z.var(0).mean()
if "start" not in R: put("start", val(start(s)))
for arm, enc, ix, kind in (("leak", s, hid, "aux"), ("leakx", (s + 1) % 3, hid, "aux"), ("leaklab", s, lab, "aux"), ("kd9", s, hid, "cls")):
    if arm + "_ft" in R: continue
    m, v = train(start(enc), ix, uni(ix), (tm, kind)); put(arm, v)
    m, v = train(m, lab, plab); torch.save(m.state_dict(), os.path.join(a.out, f"{arm}_s{s}.pt")); put(arm + "_ft", v)
print("peak", peak(), "" if a.cpu else "GPU %.1fGB" % (torch.cuda.max_memory_allocated() / 2**30))
