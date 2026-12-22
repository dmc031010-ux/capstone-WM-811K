import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding2D(nn.Module):
    """(B, C, H, W) 특징 맵에 더해주는 학습 가능한 2D 위치 임베딩."""

    def __init__(self, channels: int, h: int = 3, w: int = 3):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.randn(1, channels, h, w) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos_emb = self.pos_emb
        if pos_emb.shape[-2:] != x.shape[-2:]:
            pos_emb = F.interpolate(pos_emb, size=x.shape[-2:], mode="bicubic", align_corners=False)
        return x + pos_emb


class SpatialSelfAttention(nn.Module):
    """ver9.1x: (B, C, H, W) 특징 맵의 spatial grid(H*W 토큰) 간 Multi-Head Self-Attention.

    - ver9.1A: layer4 뒤 (3x3), use_gate=False
    - ver9.1B: layer3 뒤 (6x6), use_gate=True (0-init 잔차 게이트, 최적 위치 확정)
    - ver9.1C: layer2 뒤 (12x12), use_gate=True
    """

    def __init__(
        self,
        in_dim: int = 256,
        h: int = 6,
        w: int = 6,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_gate: bool = True,
    ):
        super().__init__()
        self.use_gate = use_gate
        self.pos_enc = PositionalEncoding2D(in_dim, h, w)
        self.norm1 = nn.LayerNorm(in_dim)
        self.mha = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(in_dim)
        ffn_layers = [nn.Linear(in_dim, in_dim * 2), nn.GELU()]
        if dropout > 0.0:
            ffn_layers.append(nn.Dropout(dropout))
        ffn_layers.append(nn.Linear(in_dim * 2, in_dim))
        self.ffn = nn.Sequential(*ffn_layers)
        if use_gate:
            self.drop = nn.Dropout(dropout)
            self.attn_scale = nn.Parameter(torch.zeros(()))
            self.ffn_scale = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if self.use_gate:
            base = x.flatten(2).transpose(1, 2)  # (B, H*W, C), 초기에는 기존 특징 보존
            x_pos = self.pos_enc(x).flatten(2).transpose(1, 2)
            norm_tokens = self.norm1(x_pos)
            attn_out, _ = self.mha(norm_tokens, norm_tokens, norm_tokens)
            tokens = base + self.attn_scale * self.drop(attn_out)
            tokens = tokens + self.ffn_scale * self.drop(self.ffn(self.norm2(tokens)))
            return tokens.transpose(1, 2).reshape(B, C, H, W)
        x = self.pos_enc(x)
        tokens = x.flatten(2).transpose(1, 2)
        norm_tokens = self.norm1(tokens)
        attn_out, _ = self.mha(norm_tokens, norm_tokens, norm_tokens)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens.transpose(1, 2).reshape(B, C, H, W)


def attach_spatial_self_attention(resnet_model: nn.Module, variant: str = "ver9.1B") -> nn.Module:
    """ResNet-18 백본에 ver9.1A/B/C 위치별 SpatialSelfAttention을 부착하는 예시."""
    if variant == "ver9.1A":
        dim = resnet_model.fc.in_features
        resnet_model.avgpool = nn.Sequential(
            SpatialSelfAttention(in_dim=dim, h=3, w=3, num_heads=4, dropout=0.0, use_gate=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
    elif variant == "ver9.1B":
        dim = resnet_model.layer3[-1].bn2.num_features
        resnet_model.layer3.add_module(
            "sa", SpatialSelfAttention(in_dim=dim, h=6, w=6, num_heads=4, dropout=0.1, use_gate=True)
        )
    elif variant == "ver9.1C":
        dim = resnet_model.layer2[-1].bn2.num_features
        resnet_model.layer2.add_module(
            "sa", SpatialSelfAttention(in_dim=dim, h=12, w=12, num_heads=4, dropout=0.1, use_gate=True)
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return resnet_model
