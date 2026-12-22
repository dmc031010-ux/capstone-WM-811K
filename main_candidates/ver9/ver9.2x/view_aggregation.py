import torch
import torch.nn as nn
import torch.nn.functional as F


class InterViewSelfAttention(nn.Module):
    """ver9.2A: 마스킹된 뷰 예측 벡터들 간 Self-Attention 후 뷰별 가중치를 학습해 결합."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_scale = nn.Parameter(torch.zeros(()))
        self.score = nn.Linear(dim, 1)
        # ver7 산술 평균(1/views)에서 출발하도록 0으로 초기화
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)

    def forward(self, p: torch.Tensor):
        # p: (B, views, dim)
        normed = self.norm(p)
        contextual, attn_weights = self.attn(
            normed, normed, normed, need_weights=True, average_attn_weights=False
        )
        context_delta = self.attn_scale * contextual
        refined = p + context_delta
        weights = self.score(self.norm(refined)).squeeze(-1).softmax(dim=1)
        pooled = (refined * weights.unsqueeze(-1)).sum(dim=1)
        diag = {
            "mha_scale": self.attn_scale.detach(),
            "mha_delta_ratio": (context_delta.norm(dim=-1) / p.norm(dim=-1).clamp_min(1e-12)).detach(),
            "mha_weights": attn_weights.detach(),
        }
        return pooled, weights, diag


def target_similarity_pool(p: torch.Tensor, z: torch.Tensor, tau: float = 0.2):
    """ver9.2B: EMA 타깃 벡터 z와의 코사인 유사도 기반 softmax 가중치로 4뷰를 결합."""
    alignment = F.cosine_similarity(p, z.unsqueeze(1), dim=-1)
    weights = (alignment.detach() / tau).softmax(dim=1)
    pooled = (p * weights.unsqueeze(-1)).sum(dim=1)
    return pooled, weights


class TargetConditionedViewGate(nn.Module):
    """ver9.2C: 뷰 간 어텐션 + EMA 타깃 벡터 z와의 관계를 함께 보고 뷰 가중치를 산출."""

    def __init__(self, dim: int, num_heads: int = 4):
        super().__init__()
        self.view_norm = nn.LayerNorm(dim)
        self.target_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.attn_scale = nn.Parameter(torch.zeros(()))
        self.score = nn.Sequential(
            nn.Linear(dim * 4, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, p: torch.Tensor, z: torch.Tensor):
        # p: (B, views, D); z: (B, D)
        normed = self.view_norm(p)
        contextual, attn_weights = self.attn(
            normed, normed, normed, need_weights=True, average_attn_weights=False
        )
        context_delta = self.attn_scale * contextual
        refined = p + context_delta
        target = self.target_norm(z).unsqueeze(1).expand_as(refined)
        view = self.view_norm(refined)
        gate_input = torch.cat((view, target, (view - target).abs(), view * target), dim=-1)
        weights = self.score(gate_input).squeeze(-1).softmax(dim=1)
        pooled = (refined * weights.unsqueeze(-1)).sum(dim=1)
        diag = {
            "mha_scale": self.attn_scale.detach(),
            "mha_delta_ratio": (context_delta.norm(dim=-1) / p.norm(dim=-1).clamp_min(1e-12)).detach(),
            "mha_weights": attn_weights.detach(),
        }
        return pooled, weights, diag
