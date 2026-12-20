"""Loss functions and Macro-F1 post-processing optimizer for imbalanced wafer maps."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score


class ClassBalancedFocalLoss(nn.Module):
    """Effective-number class-balanced Focal Loss (Cui et al., CVPR 2019)."""

    def __init__(self, class_counts, beta: float = 0.999, gamma: float = 1.5):
        super().__init__()
        counts = np.asarray(class_counts, dtype=np.float64).clip(min=1.0)
        eff = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(eff, 1e-12)
        weights = weights / weights.mean()
        self.gamma = float(gamma)
        self.register_buffer("alpha", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp()
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        at = self.alpha.to(logits.device).gather(0, target)
        loss = -at * ((1.0 - pt) ** self.gamma) * log_pt
        return loss.mean()


def optimize_class_scales(val_probs: np.ndarray, val_y: np.ndarray, n_rounds: int = 3):
    """Coordinate ascent on per-class probability multipliers maximizing Validation Macro-F1."""
    num_classes = val_probs.shape[1]
    labels = list(range(num_classes))
    scales = np.ones(num_classes, dtype=np.float64)
    best_f1 = float(f1_score(val_y, val_probs.argmax(1), labels=labels, average="macro", zero_division=0))
    grid = np.array([0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.45, 1.8, 2.3, 3.0, 4.0], dtype=np.float64)

    for _ in range(n_rounds):
        improved = False
        for c in range(num_classes):
            cur = scales[c]
            best_c = cur
            for g in grid:
                scales[c] = g
                pred = (val_probs * scales[None, :]).argmax(1)
                score = float(f1_score(val_y, pred, labels=labels, average="macro", zero_division=0))
                if score > best_f1 + 1e-6:
                    best_f1 = score
                    best_c = g
                    improved = True
            scales[c] = best_c
        if not improved:
            break

    return scales, best_f1
