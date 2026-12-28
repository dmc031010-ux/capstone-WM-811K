"""격자 이동 증강: 웨이퍼를 die 가 더 큰(칸이 더 적은) 다른 웨이퍼의 격자로 옮긴다.

  nearest: 목표 칸 중심에 있는 원본 die 값만 가져옴
  count:   nearest + 무작위 불량으로 shift 와 불량 수를 맞춤
  shift:   목표 칸에 중심이 들어온 원본 die 중 하나라도 불량이면 불량 (겹치지 않는 max-pool)
torch adaptive_max_pool2d 는 구간이 겹쳐 불량률이 부풀므로 쓰지 않는다.
"""
import torch
import torch.nn.functional as F

from wafer.die_grid import S, _scatter_random, to_pixels


def native_cells(x, hw):
    """96x96 캐시 (B,1,96,96) → 원본 격자 값 (B,96,96). 왼쪽 위 (h, w) 만 유효, 나머지 0."""
    i = torch.arange(S, device=x.device) * 2 + 1
    r, c = (i * S) // (2 * hw[:, :1]), (i * S) // (2 * hw[:, 1:])
    inside = (r < S)[:, :, None] & (c < S)[:, None, :]
    b = torch.arange(len(x), device=x.device)[:, None, None]
    return x[b, 0, r.clamp(max=S - 1)[:, :, None], c.clamp(max=S - 1)[:, None, :]] * inside


def move(cells, hw, mask, hw_t, mode):
    """원본 격자 값 → 목표 격자 값. mask 는 목표 웨이퍼의 유효 die."""
    b = torch.arange(len(cells), device=cells.device)[:, None, None]
    i = torch.arange(S, device=cells.device) * 2 + 1
    fail = cells == 2
    if mode != "shift":
        r = ((i * hw[:, :1]) // (2 * hw_t[:, :1])).clamp(max=S - 1)
        c = ((i * hw[:, 1:]) // (2 * hw_t[:, 1:])).clamp(max=S - 1)
        out = fail[b, r[:, :, None], c[:, None, :]] & mask
    if mode != "nearest":
        r = ((i * hw_t[:, :1]) // (2 * hw[:, :1])).clamp(max=S - 1)
        c = ((i * hw_t[:, 1:]) // (2 * hw[:, 1:])).clamp(max=S - 1)
        to = (r[:, :, None] * S + c[:, None, :]).flatten(1)
        pooled = torch.zeros(len(cells), S * S, device=cells.device).scatter_reduce_(1, to, fail.flatten(1).float(), "amax")
        pooled = (pooled.view(-1, S, S) > 0) & mask
        if mode == "shift":
            out = pooled
        else:
            need = (pooled.sum((1, 2)) - out.sum((1, 2))).clamp(min=0)
            out = out | _scatter_random(need, mask & ~out)
    return mask.float() + out.float()


class GridShift:
    """목표 웨이퍼 모음(비라벨)에서 유효 die 모양만 가져와 배치에 확률적으로 적용."""

    def __init__(self, target_x, target_hw, target_dies, mode, prob=0.5, min_dies=300, lo=0.25):
        ok = (target_hw <= S).all(1) & (target_dies >= min_dies)
        self.hw, self.dies = target_hw[ok], target_dies[ok]
        self.mask = native_cells(target_x[ok], self.hw) > 0
        self.mode, self.prob, self.lo = mode, prob, lo

    @torch.no_grad()
    def __call__(self, x, hw, dies, allowed):
        hw = hw.clamp(max=S)
        fit = (self.dies <= dies[:, None]) & (self.dies >= self.lo * dies[:, None]) & (self.hw[None] <= hw[:, None]).all(2)
        go = (torch.rand(len(x), device=x.device) < self.prob) & allowed & fit.any(1)
        pick = (torch.rand(fit.shape, device=x.device) * fit).argmax(1)
        new = move(native_cells(x, hw), hw, self.mask[pick], self.hw[pick], self.mode)
        new = to_pixels(new, self.hw[pick])[:, None]
        return torch.where(go[:, None, None, None], new, x), go


def center_native(x, hw):
    """크기 조정 없이 원본 격자를 96x96 가운데에 놓는다."""
    hw = hw.clamp(max=S)
    cells = native_cells(x, hw)
    off = (S - hw) // 2
    i = torch.arange(S, device=x.device)
    r, c = (i - off[:, :1]) % S, (i - off[:, 1:]) % S
    b = torch.arange(len(x), device=x.device)[:, None, None]
    return cells[b, r[:, :, None], c[:, None, :]][:, None]


def rot90(x):
    """장마다 0/90/180/270도. 자유 각도 회전은 한 칸 두께 선을 끊는다."""
    k = torch.randint(0, 4, (len(x), 1, 1, 1), device=x.device)
    return sum(torch.where(k == j, torch.rot90(x, j, (2, 3)), 0) for j in range(4))


def rzp_forward_by_size(pool, feat, x_in):
    """RadialZonePool2d.forward 와 같되 반지름을 실제 웨이퍼가 차지한 영역으로 정규화 (기본 설정 전용)."""
    v = (x_in[:, :1] > 0.25).to(feat.dtype)
    n = feat.shape[-1]
    lin = torch.arange(S, device=feat.device, dtype=feat.dtype)

    def norm(on):   # 유효 구간의 중심과 반폭
        lo = torch.where(on, lin, S).amin(1, keepdim=True)
        hi = torch.where(on, lin, -1).amax(1, keepdim=True)
        return (lin - (lo + hi) / 2) / ((hi - lo) / 2).clamp(min=1)

    yy, xx = norm(v[:, 0].amax(2) > 0), norm(v[:, 0].amax(1) > 0)
    r = F.adaptive_avg_pool2d((yy[:, :, None] ** 2 + xx[:, None, :] ** 2).sqrt()[:, None], n)
    m = F.adaptive_max_pool2d(v, n) > 0.5
    g = torch.cat([pool._masked_amax(feat, m), pool._masked_avg(feat, m)], 1)
    z = [pool._masked_amax(feat, k & m) for k in (r < pool.r_lo, (r >= pool.r_lo) & (r < pool.r_hi), r >= pool.r_hi)]
    return torch.cat([pool.proj_glob(g), pool.proj_in(z[0]), pool.proj_mid(z[1]), pool.proj_out(z[2])], 1)
