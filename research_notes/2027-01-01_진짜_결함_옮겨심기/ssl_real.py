"""R1(scripts/run_diegrid_ssl.py --hn similar --grid die)과 같고, 손으로 그린 결함 6종 대신 웨이퍼에서 떼어 낸 진짜 덩어리를 심는다.
usage: ssl_real.py <unlab|lab> <seed> [--smoke out.pt]
  unlab: 비라벨 덩어리 + R1의 비라벨 바탕 10만 장   lab: 그 시드의 라벨 5% 덩어리 + 라벨 5% 바탕 (비라벨 0장 대조군)"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [ROOT, HERE]
import numpy as np, torch
from peakmem import peak
from scripts import run_diegrid_ssl as D
from wafer import die_grid as G
from wafer.selfsup import V3

CACHE = r"F:\umm_export\umm_models\wafer_cache"; DIES = r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy"
P_THIN = 1 / 3   # 가늘고 긴 덩어리를 뽑는 비율 (R1의 Scratch 비율 25/75 와 같음)
NBIN = 4         # 칸 수가 비슷한 제품끼리만 옮긴다 (선의 굵기가 바뀌지 않게)

class Library:
    def __init__(self, z, keep, dev):
        self.mask = torch.from_numpy(z["mask"][keep]).to(dev); self.hw = torch.from_numpy(z["geo"][keep, :2].astype(np.int64)).to(dev); thin = torch.from_numpy(z["thin"][keep]).to(dev)
        a = self.hw.prod(1).float(); self.edge = torch.quantile(a, torch.linspace(0, 1, NBIN + 1, device=dev)[1:-1]); b = torch.bucketize(a, self.edge)
        g = b * 2 + thin; self.order = g.argsort(); n = torch.bincount(g, minlength=2 * NBIN); self.n = n; self.start = n.cumsum(0) - n
        assert (n > 0).all(), n
        self.shift = torch.arange(7, -1, -1, device=dev)

    def draw(self, hw):
        """대상 격자 (h, w) 의 칸 마스크. 원판을 기준으로 같은 상대 위치에 놓고, 8방향 중 하나로 돌리거나 뒤집는다."""
        b, dev = len(hw), hw.device
        g = torch.bucketize(hw.prod(1).float(), self.edge) * 2 + (torch.rand(b, device=dev) < P_THIN)
        i = self.order[self.start[g] + (torch.rand(b, device=dev) * self.n[g]).long()]
        m = ((self.mask[i].long()[..., None] >> self.shift) & 1).bool().view(b, G.S, G.S); src = self.hw[i]
        yy, xx = G._coords(hw); s = torch.randint(0, 2, (3, b, 1, 1), device=dev)
        yy, xx = torch.where(s[2] > 0, xx, yy) * (2 * s[0] - 1), torch.where(s[2] > 0, yy, xx) * (2 * s[1] - 1)
        r = ((yy + 1) / 2 * src[:, :1, None]).long(); c = ((xx + 1) / 2 * src[:, 1:, None]).long()
        inside = (yy.abs() < 1) & (xx.abs() < 1)
        return m[torch.arange(b, device=dev)[:, None, None], r.clamp(0, G.S - 1), c.clamp(0, G.S - 1)] & inside, 1 + (g % 2 == 0).long()

def fail_ratio(packed):
    v = np.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], -1)
    return (v == 2).sum((1, 2, 3)) / np.maximum((v > 0).sum((1, 2, 3)), 1)

def main():
    p = argparse.ArgumentParser(); p.add_argument("arm", choices=["unlab", "lab"]); p.add_argument("seed", type=int); p.add_argument("--smoke"); a = p.parse_args()
    tag = f"real_{a.arm}_die"; out = a.smoke or os.path.join(CACHE, "ver3", "runs", "wmr131k_rzp", "p0.05", f"seed{a.seed}", f"{tag}_wmr131k_rzp_e50.pt")
    if os.path.exists(out): sys.exit(print(f"이미 있음: {out}"))
    dev = torch.device("cpu" if a.smoke else "cuda"); torch.manual_seed(a.seed)
    ds = D.SizedWM811K(CACHE, DIES); ds.packed = np.load(os.path.join(CACHE, "wm811k_96_packed.npy"), mmap_mode="r"); lab = ds.labeled_subset(0.05, a.seed); z = np.load(os.path.join(CACHE, "ver3", "real_clusters.npz"))
    if a.arm == "unlab": sub = D.ssl_subset(ds, CACHE, a.seed); keep = ds.labels[z["ids"]] < 0
    else: sub = np.resize(lab[fail_ratio(ds.packed[lab]) >= V3["r0"]], V3["n_sub"]); keep = np.isin(z["ids"], lab)
    assert not np.isin(np.concatenate([sub, z["ids"][keep]]), np.concatenate([ds.val, ds.test])).any()
    lib = Library(z, keep, dev); print(f"[{tag}] 덩어리 {keep.sum()}개 (가늘고 긴 것 {z['thin'][keep].sum()}), 바탕 {len(np.unique(sub))}장, 칸별 {lib.n.tolist()}", flush=True)
    G.draw_defects = lib.draw
    D.H.make_hybrid_batch = lambda x, coords, **kw: D.make_diegrid_batch(x, ds.last_hw, hn="similar", grid="die", hn_prob=kw["hn_prob"], bg_noise_max=kw["bg_noise_max"])
    args = argparse.Namespace(mode=tag, seed=a.seed, ssl_epochs=1 if a.smoke else 50, no_resume=False, batch_size=128, ssl_lr=1e-3, ssl_wd=1e-4, temp=0.2, bg_noise_max=0.04, hn_prob=0.80, grad_clip=1.0,
        lam_vicreg=1.0, lam_twin=1.0, no_grain=False, no_cmv=True, two_view_cd=False, hn_mode=tag, nested_hn=True, count_match_hn=False, cross_twin=False)
    if a.smoke: sub = sub[:512]
    else: torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    D.H.pretrain_hybrid("wmr131k_rzp", None, ds, sub, args, 0.0, 0.0, True, tag, dev, out)
    print("peak RAM/commit GB %.2f %.2f" % peak(), flush=True)

if __name__ == "__main__": main()
