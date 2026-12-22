import torch
import torch.nn as nn
import torch.nn.functional as F


class IterativeSpatialBeliefAttentionBase(nn.Module):
    """belief_base (ver9.80): 2D 상대 위치 연속성 + 칸별 클래스 belief 점등 + 가중치 공유 반복 추론(3-step) 기본형."""

    def __init__(
        self,
        in_dim: int = 256,
        num_classes: int = 9,
        h: int = 6,
        w: int = 6,
        num_heads: int = 4,
        num_steps: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        if in_dim % num_heads != 0:
            raise ValueError(f"in_dim({in_dim}) must be divisible by num_heads({num_heads})")
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.h, self.w = h, w
        self.num_heads = num_heads
        self.head_dim = in_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.num_steps = num_steps

        # 2D Relative Position Bias table: (num_heads, (2h-1)*(2w-1))
        self.rel_pos_bias = nn.Parameter(torch.zeros(num_heads, (2 * h - 1) * (2 * w - 1)))
        self.register_buffer("rel_pos_idx", self._build_rel_idx(h, w), persistent=False)

        # 칸별 임시 클래스 belief 점등 및 특징 주입 (스텝 간 가중치 공유)
        self.belief_norm = nn.LayerNorm(in_dim)
        self.belief_head = nn.Linear(in_dim, num_classes)
        self.belief_proj = nn.Linear(num_classes, in_dim, bias=False)
        self.cell_gate = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.cell_gate.weight)
        nn.init.zeros_(self.cell_gate.bias)

        # Weight-shared Relative Multi-Head Self-Attention
        self.norm1 = nn.LayerNorm(in_dim)
        self.qkv = nn.Linear(in_dim, in_dim * 3)
        self.proj = nn.Linear(in_dim, in_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.drop = nn.Dropout(dropout)

        # Weight-shared Continuity FFN (3x3 depthwise conv로 인접 연속성 보강)
        self.norm2 = nn.LayerNorm(in_dim)
        self.ffn_fc1 = nn.Linear(in_dim, in_dim * 2)
        self.ffn_dwconv = nn.Conv2d(in_dim * 2, in_dim * 2, kernel_size=3, padding=1, groups=in_dim * 2)
        self.ffn_act = nn.GELU()
        self.ffn_drop = nn.Dropout(dropout)
        self.ffn_fc2 = nn.Linear(in_dim * 2, in_dim)

        self.attn_scales = nn.Parameter(torch.full((num_steps,), 0.05))
        self.ffn_scales = nn.Parameter(torch.full((num_steps,), 0.05))
        self.last_step_logits = None

    @staticmethod
    def _build_rel_idx(h: int, w: int, device=None) -> torch.Tensor:
        cy = torch.arange(h, device=device)
        cx = torch.arange(w, device=device)
        coords = torch.stack(torch.meshgrid(cy, cx, indexing="ij"), dim=0).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel_y = rel[0] + (h - 1)
        rel_x = rel[1] + (w - 1)
        return rel_y * (2 * w - 1) + rel_x

    def _get_rel_bias(self, H: int, W: int, device, dtype) -> torch.Tensor:
        if H == self.h and W == self.w:
            bias = self.rel_pos_bias[:, self.rel_pos_idx]
        else:
            table = self.rel_pos_bias.view(1, self.num_heads, 2 * self.h - 1, 2 * self.w - 1)
            table = F.interpolate(table, size=(2 * H - 1, 2 * W - 1), mode="bicubic", align_corners=False)
            idx = self._build_rel_idx(H, W, device=device)
            bias = table.view(self.num_heads, -1)[:, idx]
        return bias.unsqueeze(0).to(dtype=dtype)

    def _rel_mha(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q.float() @ k.float().transpose(-2, -1)) * self.scale
        attn = attn + self._get_rel_bias(H, W, x.device, torch.float32)
        attn = self.attn_drop(attn.softmax(dim=-1)).to(v.dtype)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(out)

    def _conv_ffn(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, _ = x.shape
        h = self.ffn_fc1(x)
        h_2d = h.transpose(1, 2).reshape(B, -1, H, W)
        h = self.ffn_dwconv(h_2d).flatten(2).transpose(1, 2)
        h = self.ffn_drop(self.ffn_act(h))
        return self.ffn_fc2(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        step_logits = [] if self.training else None

        for step in range(self.num_steps):
            bn = self.belief_norm(tokens)
            cell_logits = self.belief_head(bn)
            belief = F.softmax(cell_logits.float(), dim=-1).to(tokens.dtype)
            ctx_in = self.norm1(tokens) + self.belief_proj(belief)
            attn_out = self._rel_mha(ctx_in, H, W)
            tokens = tokens + self.attn_scales[step] * self.drop(attn_out)
            tokens = tokens + self.ffn_scales[step] * self.drop(self._conv_ffn(self.norm2(tokens), H, W))
            if step_logits is not None:
                post_bn = self.belief_norm(tokens)
                post_logits = self.belief_head(post_bn).float()
                w = F.softmax(self.cell_gate(post_bn).float(), dim=1)
                step_logits.append((post_logits * w).sum(dim=1))

        self.last_step_logits = step_logits
        return tokens.transpose(1, 2).reshape(B, C, H, W)
