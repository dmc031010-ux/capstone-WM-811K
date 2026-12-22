import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialEvidencePoolingBase(nn.Module):
    """pool_base (ver9.90): 균등 AvgPool 대신 결함 신호가 켜진 공간 칸에 가중치를 집중하는 0-초기화 어텐션 풀링 기본형."""

    def __init__(self, in_dim: int = 512, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.gate = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        scores = self.gate(self.norm(tokens)).float()  # (B, H*W, 1)
        weights = F.softmax(scores, dim=1).to(x.dtype)
        pooled = (tokens * weights).sum(dim=1)  # (B, C)
        return pooled.unsqueeze(-1).unsqueeze(-1)
