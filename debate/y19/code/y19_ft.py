"""y19: 점구름 모델 학습 (무작위 초기화, 라벨 5%, val 만). 학습 설정은 y16 공통 FT 와 같음:
BalancedSampler(power 0, 같은 seed), CE, AdamW 1e-3 / wd 3e-4, batch 256, 90 epoch, warmcos (eval_ver3_ft.make_warmcos_lambda), fp16 AMP.
점 파일 (y19_points.py) 에 라벨 5%·val 만 들어 있어 test 행은 읽지 않는다. 평가는 fp32."""
import argparse, hashlib, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from run_spwnet_bench import compute_metrics
from run_spwnet_v2_tournament import _stratify
from scripts.eval_ver3_ft import make_warmcos_lambda
from wafer.engine import BalancedSampler, set_seed
from y19_pointnet import NF, PointNetY19

MAXP = 512


class Points:
    """점 파일. 번호 r = 파일 안의 행 (앞 n_lab 이 라벨 5%, 나머지가 val)."""

    def __init__(self, path, max_points=MAXP):
        z = np.load(path); self.maxp = max_points
        for k in ("idx", "labels", "rc", "off", "n_fail", "n_valid", "h", "w", "dies"):
            setattr(self, k, z[k])
        self.n_lab, self.n_val, self.label_seed = int(z["n_lab"]), int(z["n_val"]), int(z["label_seed"])
        self.lab_rows = np.arange(self.n_lab); self.val_rows = np.arange(self.n_lab, self.n_lab + self.n_val)
        g = np.stack([np.log1p(self.n_fail), np.log(self.n_valid)], 1).astype(np.float64)
        self.mu, self.sd = g[:self.n_lab].mean(0), g[:self.n_lab].std(0)  # 라벨 5% 만
        self.glob = ((g - self.mu) / self.sd).astype(np.float32)

    def one(self, r, rng=None):
        """→ p [n,2] (x=열, y=행, 칩 중심, 웨이퍼 가장자리 ±1). 512 초과면 rng (학습) 또는 웨이퍼 번호로 고정한 난수 (평가) 로 고름."""
        rc = self.rc[self.off[r]:self.off[r + 1]]
        if len(rc) > self.maxp:
            g = rng if rng is not None else np.random.default_rng(int(self.idx[r]))
            rc = rc[np.sort(g.choice(len(rc), self.maxp, replace=False))]
        return np.stack([(rc[:, 1] + .5) / self.w[r] * 2 - 1, (rc[:, 0] + .5) / self.h[r] * 2 - 1], 1).astype(np.float32)

    def batch(self, rows, device, rng=None, rotate=False):
        ps = [self.one(r, rng) for r in rows]; n = np.array([len(p) for p in ps]); N = max(int(n.max()), 1)
        X = np.zeros((len(rows), N, NF), np.float32)
        ang = rng.uniform(0, 2 * np.pi, len(rows)) if rotate else np.zeros(len(rows))
        for b, p in enumerate(ps):
            if rotate:
                c, s = np.cos(ang[b]), np.sin(ang[b]); p = (p @ np.array([[c, s], [-s, c]])).astype(np.float32)
            X[b, :n[b], :2] = p; X[b, :n[b], 2] = np.sqrt((p ** 2).sum(1)); X[b, :n[b], 3:] = self.glob[rows[b]]
        mask = np.arange(N)[None] < n[:, None]
        sc = (np.sqrt(self.h[rows] * self.w[rows]) / 2).astype(np.float32)
        return [torch.from_numpy(v).to(device) for v in (X, mask, sc)]


@torch.no_grad()
def predict(model, P, rows, device, bs=256):
    """fp32 평가. 점 수가 비슷한 웨이퍼끼리 묶어 계산하고 원래 순서로 돌려놓는다."""
    model.eval(); order = np.argsort(np.minimum(P.n_fail[rows], P.maxp), kind="stable"); out = np.zeros((len(rows), 9), np.float32)
    for i in range(0, len(rows), bs):
        o = order[i:i + bs]; out[o] = F.softmax(model(*P.batch(rows[o], device)), 1).cpu().numpy()
    return out


def train(P, seed, k, out_dir, name, device, epochs=90, sched_epochs=None, batch_size=256, lr=1e-3, wd=3e-4, log=print):
    os.makedirs(out_dir, exist_ok=True); set_seed(seed)
    model = PointNetY19(k=k).to(device); y_lab = P.labels[P.lab_rows]; y_val = P.labels[P.val_rows]
    steps = math.ceil(P.n_lab / batch_size); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_warmcos_lambda(steps, sched_epochs or epochs))
    sampler = BalancedSampler(y_lab, seed, power=0.0); rng = np.random.default_rng([19, seed])  # 점 고르기·회전 전용 난수
    best, best_ep, hist = -1.0, 0, []; bp, lp = (os.path.join(out_dir, f"{name}_s{seed}_{t}.pt") for t in ("best", "last")); t0 = time.time()
    log(f"=== [y19:{name}] seed={seed} k={k} ep={epochs} steps={steps} params={sum(p.numel() for p in model.parameters())} ===")
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0; te = time.time()
        for _ in range(steps):
            r = P.lab_rows[sampler(batch_size)]; y = torch.from_numpy(P.labels[r]).to(device).long()
            X = P.batch(r, device, rng, rotate=True); opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                lg = model(*X)
            loss = F.cross_entropy(lg.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss ep={ep}")
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        tr_sec = time.time() - te; pv = predict(model, P, P.val_rows, device); m = compute_metrics(y_val, pv)
        if not np.isfinite(pv).all():
            raise RuntimeError(f"non-finite val probs ep={ep}")
        hist.append({"epoch": ep, "loss": tot / steps, "val_macro_f1": float(m["macro_f1"]), "val_per_class_f1": m["per_class_f1"],
                     "lr_end": float(opt.param_groups[0]["lr"]), "train_sec": round(tr_sec, 2), "epoch_sec": round(time.time() - te, 2)})
        if m["macro_f1"] > best:
            best, best_ep, pbest = m["macro_f1"], ep, pv; torch.save(model.state_dict(), bp)
        if ep % 15 == 0 or ep in (1, 2, epochs):
            log(f"  ep={ep:02d}/{epochs} loss={tot / steps:.4f} val_macro={m['macro_f1']:.4f} best={best:.4f}@{best_ep} "
                f"S_F1={m['per_class_f1']['Scratch']:.4f} {hist[-1]['epoch_sec']:.1f}s")
    torch.save(model.state_dict(), lp); vp = os.path.join(out_dir, f"{name}_s{seed}_valprobs.npz")
    np.savez_compressed(vp, val_idx=P.idx[P.val_rows], best=pbest, last=pv, best_epoch=best_ep); dv = P.dies[P.val_rows]
    return {"name": name, "k": k, "params": sum(p.numel() for p in model.parameters()), "ft_sec": round(time.time() - t0, 1), "schedule": "warmcos",
            "no_test": True, "best_epoch": best_ep, "best_path": bp, "last_path": lp, "val_probs_path": vp, "val": _stratify(y_val, pbest, dv),
            "last_val": _stratify(y_val, pv, dv), "history": hist,
            "peak_mem_mb": torch.cuda.max_memory_reserved() / 2 ** 20 if device.type == "cuda" else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--points", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--k", type=int, default=16); ap.add_argument("--epochs", type=int, default=90); ap.add_argument("--tag", default="PC_wc_lab0")
    ap.add_argument("--out", required=True); a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"--out already exists: {a.out}")
    device = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
    P = Points(a.points); print(f"[points] lab={P.n_lab} val={P.n_val} mu={P.mu} sd={P.sd}", flush=True)
    ft = train(P, a.seed, a.k, os.path.dirname(os.path.abspath(a.out)), f"y19_{a.tag}", device, a.epochs, log=lambda s: print(s, flush=True))
    d = {"runner": "y19_ft", "tag": a.tag, "seed": a.seed, "label_seed": P.label_seed, "n_labeled": P.n_lab, "ft_epochs": a.epochs, "schedule": "warmcos",
         "no_test": True, "points": a.points, "points_sha256": hashlib.sha256(open(a.points, "rb").read()).hexdigest(),
         "glob_mean": P.mu.tolist(), "glob_std": P.sd.tolist(), "ft": ft}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(d, fh, indent=1)
    print(f"[saved] {a.out}", flush=True)


if __name__ == "__main__":
    main()
