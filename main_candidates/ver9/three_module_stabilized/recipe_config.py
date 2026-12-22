import math
import torch


VER94_RECIPE = {
    "sample_pow": 0.35,
    "label_smoothing": 0.05,
    "attn_wd": 0.02,
    "warmup_epochs": 5,
    "cosine": True,
    "grad_clip": 1.0,
    "aux_belief_w": 0.3,
    "use_hflip": True,
}


def build_stabilized_optimizer(model, lr: float, backbone_wd: float, attn_wd: float = 0.02):
    """ver9.4: 백본(backbone_wd)과 새 모듈(attn_wd)을 분리해 Weight Decay를 적용."""
    bb_decay, bb_no_decay, sa_decay, sa_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_new = name.startswith(("layer3.sa.", "layer2.sa.", "layer3_sa.", "line_branch.", "line_scale", "avgpool.", "fc."))
        no_decay = (param.ndim < 2) or name.endswith(".bias") or ("rel_pos_bias" in name) or ("pos_emb" in name)
        if is_new:
            (sa_no_decay if no_decay else sa_decay).append(param)
        else:
            (bb_no_decay if no_decay else bb_decay).append(param)
    return torch.optim.AdamW([
        {"params": bb_decay, "weight_decay": backbone_wd},
        {"params": bb_no_decay, "weight_decay": 0.0},
        {"params": sa_decay, "weight_decay": attn_wd},
        {"params": sa_no_decay, "weight_decay": 0.0},
    ], lr=lr)


def build_warmup_cosine_scheduler(opt, steps_per_epoch: int, total_epochs: int, warmup_epochs: int = 5):
    """ver9.4: 초반 warmup_epochs 동안 0.1->1.0 선형 워밍업 후 1.0->0.05 코사인 감쇠."""
    total_steps = steps_per_epoch * total_epochs
    warmup_steps = warmup_epochs * steps_per_epoch

    def _lr_lambda(k: int) -> float:
        if warmup_steps > 0 and k < warmup_steps:
            return 0.1 + 0.9 * (k / max(1, warmup_steps))
        progress = (k - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
