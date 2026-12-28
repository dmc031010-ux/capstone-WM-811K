"""실제 die 격자에 그린 SymTwin SSL (사전학습만). 배치 생성만 wafer/die_grid.py 로 바꾸고
모델/손실/학습 루프는 run_hybrid_ssl.pretrain_hybrid 를 그대로 쓴다.

  A1 결함쌍만      --hn none
  A2 무작위 잡음    --hn random
  A3 닮은 잡음      --hn similar
  B1 96 픽셀 격자   --hn similar --grid pixel
  B2 뒤섞은 격자    --hn similar --grid shuffle
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import run_hybrid_ssl as H
from wafer import selfsup
from wafer.data import WM811K
from wafer.die_grid import make_diegrid_batch
from wafer.selfsup import V3


class SizedWM811K(WM811K):
    """fetch 한 웨이퍼들의 원본 (h, w) 를 last_hw 에 남긴다."""

    def __init__(self, cache, dies):
        super().__init__(cache, size=96, split_seed=0)
        self.hw = torch.from_numpy(np.load(dies)[:, :2].copy())
        assert len(self.hw) == len(self.packed)

    def fetch(self, idx, device):
        self.last_hw = self.hw[np.asarray(idx)].to(device)
        return super().fetch(idx, device)


def ssl_subset(ds, cache, seed):
    """run_hybrid_ssl.main 과 같은 비라벨 10만 장."""
    d = os.path.join(cache, "ver3") if seed == 0 else os.path.join(cache, "ver3", "runs", "resnet18", "p0.05", f"seed{seed}")
    path = os.path.join(d, "ssl_subset_random.npy")
    if os.path.exists(path):
        return np.load(path)
    sub, _ = selfsup.select_subset(ds, V3["r0"], V3["n_sub"], seed)
    os.makedirs(d, exist_ok=True)
    np.save(path, sub)
    return sub


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hn", choices=["none", "random", "similar"], required=True)
    p.add_argument("--grid", choices=["die", "pixel", "shuffle"], default="die")
    p.add_argument("--backbone", default="wmr131k_rzp")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--ssl_epochs", type=int, default=50)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--dies", default=r"F:\umm_export\umm_records\wafer_cache\wm811k_shapes_dies.npy")
    p.add_argument("--no_resume", action="store_true")
    a = p.parse_args()

    tag = f"diegrid_{a.hn}_{a.grid}"
    out = os.path.join(a.cache, "ver3", "runs", a.backbone, "p0.05", f"seed{a.seed}", f"{tag}_{a.backbone}_e{a.ssl_epochs}.pt")
    if os.path.exists(out):
        print(f"이미 있음: {out}")
        return
    ds = SizedWM811K(a.cache, a.dies)
    H.make_hybrid_batch = lambda x, coords, **kw: make_diegrid_batch(
        x, ds.last_hw, hn=a.hn, grid=a.grid, hn_prob=kw["hn_prob"], bg_noise_max=kw["bg_noise_max"])

    # 기존 SymTwin-RZP 학습 설정과 동일
    args = argparse.Namespace(
        mode=tag, seed=a.seed, ssl_epochs=a.ssl_epochs, no_resume=a.no_resume, batch_size=128,
        ssl_lr=1e-3, ssl_wd=1e-4, temp=0.2, bg_noise_max=0.04, hn_prob=0.80, grad_clip=1.0,
        lam_vicreg=1.0, lam_twin=1.0, no_grain=False, no_cmv=True, two_view_cd=False,
        hn_mode=tag, nested_hn=True, count_match_hn=False, cross_twin=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    H.pretrain_hybrid(a.backbone, None, ds, ssl_subset(ds, a.cache, a.seed), args, 0.0, 0.0, True, tag, device, out)


if __name__ == "__main__":
    main()
