"""y19: 불량 칩 점구름 모델 (ParticleNet 의 EdgeConv 를 torch 만으로 직접 구현).
입력은 padding 된 (B, N, 5) 와 mask. 안에서 유효한 점만 이어 붙여 (packed) 계산하므로 padding 은 이웃·BatchNorm·풀링에 들어가지 않는다.
격자에서는 거리가 같은 이웃이 많다. 점을 먼저 (웨이퍼, x, y) 로 정렬하고 안정 정렬로 이웃을 골라, 입력 순서가 결과를 바꾸지 않게 한다."""
import contextlib

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

NF = 5  # x, y, 중심까지 거리, log(1+전체 불량 수), log(유효 칩 수)


@torch.no_grad()
def knn(feat, counts, k, budget=2 ** 23):
    """feat [M, D] (웨이퍼 순서로 이어 붙임), counts: 웨이퍼별 점 수 list. → nb [M, k] (packed 번호), ok [M, k]. 자기 자신 제외."""
    dev = feat.device; feat = feat.float(); M = feat.shape[0]
    nb = torch.zeros(M, k, dtype=torch.long, device=dev); ok = torch.zeros(M, k, dtype=torch.bool, device=dev)
    start = [0]
    for c in counts:
        start.append(start[-1] + c)
    order = sorted((b for b in range(len(counts)) if counts[b] > 0), key=lambda b: counts[b]); i = 0
    while i < len(order):
        j = i + 1  # 점 수가 비슷한 웨이퍼끼리 묶어 거리 행렬 크기를 제한
        while j < len(order) and (j + 1 - i) * counts[order[j]] ** 2 <= budget:
            j += 1
        g = order[i:j]; i = j; n = counts[g[-1]]
        st = torch.tensor([start[b] for b in g], device=dev); ct = torch.tensor([counts[b] for b in g], device=dev)
        ar = torch.arange(n, device=dev); valid = ar[None] < ct[:, None]
        pos = torch.where(valid, st[:, None] + ar[None], 0); f = feat[pos]
        if f.shape[-1] == 2:
            d = (f[:, :, None] - f[:, None]).square().sum(-1)
        else:
            s = f.square().sum(-1); d = torch.baddbmm(s[:, :, None] + s[:, None], f, f.transpose(1, 2), alpha=-2)
        d.masked_fill_(~valid[:, None, :], float("inf")); d[:, ar, ar] = float("inf")
        m = min(k, n); v, o = torch.sort(d, dim=-1, stable=True); v, o = v[..., :m], o[..., :m]
        rows = pos[valid]
        nb[rows, :m] = (st[:, None, None] + o)[valid]; ok[rows, :m] = torch.isfinite(v)[valid]
    return nb, ok


class EdgeConv(nn.Module):
    ckpt = True

    def __init__(self, c_in, c_out, c_rel=0):
        super().__init__(); L = []; c = 2 * c_in + c_rel
        for _ in range(3):
            L += [nn.Linear(c, c_out, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True)]; c = c_out
        self.mlp = nn.Sequential(*L); self.sc = nn.Sequential(nn.Linear(c_in, c_out, bias=False), nn.BatchNorm1d(c_out))

    def _agg(self, x, nb, ok, rel):
        M, k = nb.shape; full = bool(ok.all()); dt = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else x.dtype
        i = torch.arange(M, device=x.device)[:, None].expand(M, k)
        i, j = (i.reshape(-1), nb.reshape(-1)) if full else (i[ok], nb[ok])
        e = [x[i].to(dt), (x[j] - x[i]).to(dt)]  # 차이는 fp32 로 계산한 뒤 변환
        if rel is not None:
            e.append(((rel[0][j] - rel[0][i]) * rel[1][i][:, None]).to(dt))
        h = self.mlp(torch.cat(e, 1))
        if full:
            return h.view(M, k, -1).mean(1, dtype=torch.float32)
        H = h.new_zeros(M, k, h.shape[1]); H[ok] = h  # 이웃이 k 보다 적은 점: 있는 이웃만 평균
        return H.sum(1, dtype=torch.float32) / ok.sum(1).clamp_min(1)[:, None]

    @contextlib.contextmanager
    def _recompute(self):
        """checkpoint 재계산 때 BatchNorm 이동 통계가 두 번 갱신되지 않게 한다."""
        bn = [m for m in self.mlp if isinstance(m, nn.BatchNorm1d)]; old = [m.momentum for m in bn]
        for m in bn:
            m.momentum = 0.0
        try:
            yield
        finally:
            for m, v in zip(bn, old):
                m.momentum = v

    def forward(self, x, nb, ok, rel=None):
        if self.training and self.ckpt:  # 메모리 절약용. 계산 결과는 같음 (y19_precheck 에서 비교)
            a = checkpoint(self._agg, x, nb, ok, rel, use_reentrant=False, context_fn=lambda: (contextlib.nullcontext(), self._recompute()))
        else:
            a = self._agg(x, nb, ok, rel)
        return torch.relu(a + self.sc(x).float())


class PointNetY19(nn.Module):
    def __init__(self, k=16, ch=(32, 64, 128), num_classes=9, p_drop=0.1):
        super().__init__(); self.k = k; c = NF; B = []
        for n, o in enumerate(ch):
            B.append(EdgeConv(c, o, 2 if n == 0 else 0)); c = o
        self.blocks = nn.ModuleList(B)
        self.head = nn.Sequential(nn.Linear(2 * c, 128), nn.ReLU(inplace=True), nn.Dropout(p_drop), nn.Linear(128, num_classes))

    def forward(self, pts, mask, scale):
        """pts [B, N, 5] (앞 2개가 위치 p), mask [B, N], scale [B] = sqrt(h·w)/2."""
        B = pts.shape[0]; w = torch.arange(B, device=pts.device)[:, None].expand_as(mask)[mask]; x = pts[mask]
        # 입력 순서와 무관한 표준 순서: 웨이퍼 → x → y (안정 정렬을 뒤 열쇠부터)
        o = torch.argsort(x[:, 1], stable=True); o = o[torch.argsort(x[o, 0], stable=True)]; o = o[torch.argsort(w[o], stable=True)]
        x, w = x[o], w[o]
        return self._packed(x, w, B, scale)

    def _packed(self, x, w, B, scale):
        cnt = torch.bincount(w, minlength=B); counts = cnt.tolist(); p = x[:, :2]; sc = scale[w]
        for n, blk in enumerate(self.blocks):
            nb, ok = knn(p if n == 0 else x.detach(), counts, self.k)
            x = blk(x, nb, ok, (p, sc) if n == 0 else None)  # 1블록: (p_j − p_i)·sqrt(h·w)/2 (칩 단위)
        c = x.shape[1]
        mean = x.new_zeros(B, c).index_add(0, w, x) / cnt.clamp_min(1)[:, None]
        mx = x.new_zeros(B, c).scatter_reduce(0, w[:, None].expand(-1, c), x, "amax", include_self=False)
        return self.head(torch.cat([mean, mx], 1)).float()
