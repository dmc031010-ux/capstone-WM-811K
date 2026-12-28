"""격자 이동 증강 파인튜닝 (사전학습 없음, 강한 레시피, wmr131k_rzp). 증강 없는 기준은 기존 nossl 결과를 쓴다.

  --mode native   G_N 원본 격자 그대로 입력 (참고 대조군)
  --mode nearest  G1 단순 축소
  --mode count    G2 단순 축소 + 무작위 불량으로 개수 맞춤
  --mode shift    G3 격자 이동
"""
import argparse
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run_spwnet_v2_tournament as T
from wafer import grid_shift as G
from wafer import models as wm
from wafer.data import CLASSES, NUM_CLASSES, WM811K


class ShiftDS(WM811K):
    """라벨 학습 웨이퍼를 꺼낼 때만 증강한다. native 는 Val/Test 도 같은 형식으로 바꾼다."""

    def setup(self, sizes, mode, lab, seed, device, n_target=4000):
        self.sizes, self.mode, self.seed, self.step = torch.from_numpy(sizes), mode, seed, 0
        self.is_lab = np.zeros(len(self.labels), bool)
        self.is_lab[lab] = True
        if mode in ("nearest", "count", "shift"):
            t = np.sort(np.random.default_rng(seed).choice(self.unlabeled, n_target, replace=False))
            s = self.sizes[t].to(device)
            self.aug = G.GridShift(super().fetch(t, device), s[:, :2], s[:, 2], mode)

    def fetch(self, idx, device):
        x = super().fetch(idx, device)
        s = self.sizes[np.asarray(idx)].to(device)
        if self.mode == "native":
            return G.center_native(x, s[:, :2])
        if self.mode == "none" or not self.is_lab[idx].all():
            return x
        # Random 은 불량이 늘면 Near-full 과 겹치므로 옮기지 않는다
        allowed = torch.from_numpy(self.labels[idx] != CLASSES.index("Random")).to(device)
        self.step += 1
        with torch.random.fork_rng():   # 회전/반전 난수는 증강 없는 기준과 똑같이 유지
            torch.manual_seed(self.seed * 1_000_003 + self.step)
            return self.aug(x, s[:, :2], s[:, 2], allowed)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["none", "native", "nearest", "count", "shift"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\grid_shift_ft")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()

    device = torch.device(a.device)
    sizes = np.load(T.DEFAULT_DIES)
    ds = ShiftDS(a.cache, size=96, split_seed=0)
    lab = ds.labeled_subset(a.frac, seed=a.seed)
    ds.setup(sizes, a.mode, lab, a.seed, device)

    def build(spec, args):
        m = wm.build_model("wmr131k_rzp", NUM_CLASSES)
        if a.mode == "native":
            m.zpool.forward = types.MethodType(G.rzp_forward_by_size, m.zpool)
        return m

    T.build_model_from_spec = build
    if a.mode == "native":
        T.A.rotate = G.rot90
    # tourney_ft_wmr131k_rzp 의 nossl 과 같은 레시피
    spec = dict(arch="wmr131k_rzp", wd=3e-4, warmup_epochs=5, label_smoothing=0.0, init="nossl", frac=a.frac,
                n_lab=len(lab), grid_shift=a.mode, recipe=f"spwnet_v2_tournament_{a.epochs}ep")
    args = types.SimpleNamespace(
        out_dir=os.path.join(a.out, f"p{a.frac:g}", f"seed{a.seed}"), overwrite=False, seed=a.seed, epochs=a.epochs,
        batch_size=256, lr=1.5e-3, wd=1e-4, warmup_epochs=0, sample_pow=0.35, label_smoothing=0.0, gate_reg=1e-3, dropout=0.1)
    T.run_one_config(f"grid_{a.mode}", spec, ds, lab, sizes[ds.val, 2], sizes[ds.test, 2], args, device)


if __name__ == "__main__":
    main()
