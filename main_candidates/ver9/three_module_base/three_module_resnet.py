import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("line_base", "belief_base", "pool_base"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from line_base import OrientedLineBranchBase
from belief_base import IterativeSpatialBeliefAttentionBase
from pool_base import SpatialEvidencePoolingBase


def attach_three_modules_base(resnet_model: nn.Module, num_classes: int = 9) -> nn.Module:
    """ver9.4B2 / ver3_B2: ResNet 백본에 Line + Belief + Pool 기본형 3모듈을 결합."""
    dim3 = resnet_model.layer3[-1].bn2.num_features
    resnet_model.line_branch = OrientedLineBranchBase(out_dim=dim3, dropout=0.1)
    resnet_model.line_scale = nn.Parameter(torch.tensor(0.05))
    resnet_model.layer3_sa = IterativeSpatialBeliefAttentionBase(
        in_dim=dim3, num_classes=num_classes, h=6, w=6, num_heads=4, num_steps=3, dropout=0.1
    )
    resnet_model.avgpool = SpatialEvidencePoolingBase(in_dim=resnet_model.fc.in_features, hidden_dim=128, dropout=0.1)

    def _forward_features_three(x: torch.Tensor) -> torch.Tensor:
        f_line = resnet_model.line_branch(x)
        h = resnet_model.maxpool(resnet_model.relu(resnet_model.bn1(resnet_model.conv1(x))))
        h = resnet_model.layer3(resnet_model.layer2(resnet_model.layer1(h)))
        if f_line.shape[-2:] != h.shape[-2:]:
            f_line = F.adaptive_max_pool2d(f_line, h.shape[-2:])
        h = h + resnet_model.line_scale * f_line
        h = resnet_model.layer3_sa(h)
        h = resnet_model.avgpool(resnet_model.layer4(h))
        return torch.flatten(h, 1)

    resnet_model.forward_features = _forward_features_three
    resnet_model._forward_impl = lambda x: resnet_model.fc(_forward_features_three(x))
    return resnet_model
