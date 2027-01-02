"""라벨 5% 경량 백본 비교: wmr131k_rzp 대 ShuffleNetV2 0.5x, MobileNetV3-Small.

학습과 평가는 run_strong_recipe_audit.run_one 을 그대로 쓰고 모델 생성만 바꾼다.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_strong_recipe_audit as audit
from run_strong_recipe_audit import NUM_CLASSES, T, WM811K, wm

PLAN = [
    ("wmr131k_rzp", "nossl"),
    ("shufflenet_v2_x0_5", "nossl"),
    ("shufflenet_v2_x0_5", "imagenet"),
    ("mobilenet_v3_small", "nossl"),
    ("mobilenet_v3_small", "imagenet"),
]


def build_and_init(arch, init, seed, device):
    if arch == "wmr131k_rzp":
        assert init == "nossl"
        return wm.build_model(arch, NUM_CLASSES, in_ch=1).to(device), None, init
    # 분류층을 포함한 모든 초기값은 run_one 이 정한 시드를 따른다. ImageNet 가중치는 그 위에 덮어쓴다.
    model = getattr(tv, arch)(weights=None)
    if arch == "shufflenet_v2_x0_5":
        stem, head = "conv1.0.weight", "fc."
        model.conv1[0] = nn.Conv2d(1, 24, 3, 2, 1, bias=False)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    else:
        stem, head = "features.0.0.weight", "classifier.3."
        model.features[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, NUM_CLASSES)
    if init == "imagenet":
        sd = tv.get_model_weights(arch).IMAGENET1K_V1.get_state_dict(check_hash=True)
        sd[stem] = sd[stem].sum(dim=1, keepdim=True)  # ResNet18 비교와 같은 1채널 변환
        sd = {k: v for k, v in sd.items() if not k.startswith(head)}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert set(missing) == {head + "weight", head + "bias"} and not unexpected, (missing, unexpected)
        print(f"[init:{arch}:{init}] missing={missing} unexpected={unexpected}", flush=True)
    return model.to(device), None, init


audit.build_and_init = build_and_init


def check():
    for arch, init in PLAN:
        T.set_seed(0)
        model, _, _ = build_and_init(arch, init, 0, torch.device("cpu"))
        x = wm.to_input(torch.randint(0, 3, (8, 1, 96, 96)).float())
        out = model(x)
        loss = nn.functional.cross_entropy(out, torch.arange(8))
        loss.backward()
        no_grad = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
        assert out.shape == (8, NUM_CLASSES) and torch.isfinite(loss)
        print(f"{arch} {init} params={sum(p.numel() for p in model.parameters()):,} input={tuple(x.shape)} "
              f"loss={loss.item():.3f} zero_grad={no_grad}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--frac", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cache", default=r"F:\umm_export\umm_models\wafer_cache")
    p.add_argument("--out", default=r"F:\umm_export\capstone-WM-811K\results\light_backbone_compare")
    p.add_argument("--ckpt_dir", default=r"F:\umm_export\umm_models\wafer_cache\light_backbone_compare")
    p.add_argument("--check", action="store_true", help="CPU: 출력 크기, 손실, 기울기, 가중치 로딩만 확인")
    a = p.parse_args()
    if a.check:
        return check()
    ds = WM811K(a.cache, size=96, split_seed=0)
    dies = np.load(T.DEFAULT_DIES)[:, 2]
    for seed in a.seeds:
        for arch, init in PLAN:
            audit.run_one(arch, init, seed, a.frac, a.epochs, ds, dies, a.out, a.ckpt_dir, torch.device("cuda"))


if __name__ == "__main__":
    main()
