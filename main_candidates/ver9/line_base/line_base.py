import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrientedLineBranchBase(nn.Module):
    """line_base (ver9.70): 원본 96x96 웨이퍼 맵에서 얇은 선형(Scratch) 리지를 추출해 6x6으로 전달하는 보조 스트림 기본형.

    1. 웨이퍼 내부 평균 불량 밀도를 제거한 anomaly 맵 계산 (_anom)
    2. 다중 스케일(9x9, 15x15) 8방향 zero-mean 리지 필터 적용
    3. 회전 불변 방향성 이방성(max - mean)으로 등방성 노이즈를 억제하고 얇은 선만 강조
    4. stride-2 평균 희석 대신 MaxPool2d(2) 4회(96->48->24->12->6)로 선형 피크 보존
    """

    def __init__(self, out_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("k9", self._make_oriented_kernels(9, n_ori=8), persistent=False)
        self.register_buffer("k15", self._make_oriented_kernels(15, n_ori=8), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(6, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.MaxPool2d(2),  # 96 -> 48
            nn.Conv2d(24, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            nn.MaxPool2d(2),  # 48 -> 24
            nn.Conv2d(48, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.MaxPool2d(2),  # 24 -> 12
            nn.Conv2d(96, 96, 3, padding=1, groups=96, bias=False),
            nn.Conv2d(96, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(2),  # 12 -> 6
        )

    @staticmethod
    def _make_oriented_kernels(
        ks: int,
        sigma_v: float = 0.14,
        v0: float = 0.35,
        sigma_neg: float = 0.18,
        sigma_u: float = 0.75,
        n_ori: int = 8,
    ) -> torch.Tensor:
        coords = torch.linspace(-1.0, 1.0, ks)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        kernels = []
        for k in range(n_ori):
            th = k * math.pi / n_ori
            c, s_ = math.cos(th), math.sin(th)
            u = xx * c + yy * s_
            v = -xx * s_ + yy * c
            line = (
                torch.exp(-(v ** 2) / (2 * sigma_v ** 2))
                - 0.5 * torch.exp(-((v - v0) ** 2) / (2 * sigma_neg ** 2))
                - 0.5 * torch.exp(-((v + v0) ** 2) / (2 * sigma_neg ** 2))
            )
            env = torch.exp(-(u ** 2) / (2 * sigma_u ** 2))
            kern = line * env
            kern = kern - kern.mean()
            kern = kern / (kern.abs().sum() + 1e-8)
            kernels.append(kern)
        return torch.stack(kernels).unsqueeze(1)  # (n_ori, 1, ks, ks)

    @staticmethod
    def _anom(defect: torch.Tensor, wafer: torch.Tensor) -> torch.Tensor:
        mean_d = defect.sum(dim=(2, 3), keepdim=True) / wafer.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        return (defect - mean_d) * wafer

    @staticmethod
    def _resp(anom: torch.Tensor, wafer: torch.Tensor, kern: torch.Tensor):
        pad = kern.shape[-1] // 2
        r = F.conv2d(anom, kern, padding=pad)
        mx = r.max(dim=1, keepdim=True).values
        an = mx - r.mean(dim=1, keepdim=True)
        return mx * wafer, an * wafer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, H, W) in {0.0, 0.5, 1.0}
        defect = (x > 0.75).to(x.dtype)
        wafer = (x > 0.25).to(x.dtype)
        anom = self._anom(defect, wafer)
        max9, aniso9 = self._resp(anom, wafer, self.k9.to(x.dtype))
        max15, aniso15 = self._resp(anom, wafer, self.k15.to(x.dtype))
        feats = torch.cat((defect, anom, max9, aniso9, max15, aniso15), dim=1)
        return self.net(feats)
