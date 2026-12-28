"""합성 결함/잡음을 웨이퍼의 실제 die 격자에 그리는 SSL 배치 생성기.

scripts/run_hybrid_ssl.py 의 make_hybrid_batch(SymTwin) 를 고친 별도 버전. 기존 파일은 바꾸지 않는다.
  기존: 96x96 맵 회전 → die 크기를 1~3 으로 추정 → 그 블록에 맞춰 그림
  수정: 저장된 원본 (h, w) 사용 → 원본 격자 칸에 그림 → 96 으로 확대 → 회전

마스크는 모두 "칸" 단위 bool (B, 96, 96) 이고 왼쪽 위 (h, w) 영역만 쓴다.
한 변이 96 을 넘으면 그 변은 96 칸으로 본다 (칸 = 픽셀).
"""
import math

import torch
import torch.nn.functional as F

from wafer import augment as A
from wafer.models import to_input

S = 96
MIN_DEFECT_CELLS = 4   # 새로 생긴 불량이 이보다 적으면 결함쌍 손실에서 제외
# 1:Scratch 2:Loc 3:Edge-Loc 4:Center 5:Donut 6:Edge-Ring (run_hybrid_ssl.DEFECT_6_PROBS 와 동일)
DEFECT_PROBS = (25.0, 12.0, 12.0, 9.0, 9.0, 8.0)


def _u(b, lo, hi, dev, *shape):
    return lo + torch.rand(b, *(shape or (1, 1)), device=dev) * (hi - lo)


def _index_maps(hw):
    """96 픽셀 → 칸 번호. wafer.data._resize_nearest 와 같은 식."""
    p = torch.arange(S, device=hw.device) * 2 + 1
    return (p * hw[:, :1]) // (2 * S), (p * hw[:, 1:]) // (2 * S)


def to_pixels(cells, hw):
    """칸 마스크 → 96x96 픽셀 마스크."""
    r, c = _index_maps(hw)
    b = torch.arange(len(cells), device=hw.device)[:, None, None]
    return cells[b, r[:, :, None], c[:, None, :]]


def pass_cells(x, hw):
    """칸의 가운데 픽셀이 정상 die(1) 인 칸."""
    i = torch.arange(S, device=hw.device) * 2 + 1
    r, c = (i * S) // (2 * hw[:, :1]), (i * S) // (2 * hw[:, 1:])
    inside = (r < S)[:, :, None] & (c < S)[:, None, :]
    b = torch.arange(len(x), device=hw.device)[:, None, None]
    return inside & (x[b, 0, r.clamp(max=S - 1)[:, :, None], c.clamp(max=S - 1)[:, None, :]] == 1)


def _coords(hw):
    """칸 중심의 정규화 좌표 [-1, 1]."""
    i = torch.arange(S, device=hw.device) + 0.5
    yy = (i / hw[:, :1] * 2 - 1)[:, :, None].expand(-1, S, S)
    xx = (i / hw[:, 1:] * 2 - 1)[:, None, :].expand(-1, S, S)
    return yy, xx


def _plot(px, py, keep, hw):
    """정규화 좌표의 점 (B, N) 이 들어가는 칸을 켠다."""
    h, w = hw[:, :1], hw[:, 1:]
    iy = torch.minimum(((py.clamp(-0.92, 0.92) + 1) / 2 * h).long(), h - 1)
    ix = torch.minimum(((px.clamp(-0.92, 0.92) + 1) / 2 * w).long(), w - 1)
    m = torch.zeros(len(hw), S * S, device=hw.device)
    m.scatter_reduce_(1, iy * S + ix, keep.float(), reduce="amax")
    return m.view(-1, S, S) > 0.5


def _disk_points(b, n, r, dev):
    a = _u(b, 0, 2 * math.pi, dev, n, 1)
    d = torch.rand(b, n, 1, device=dev).sqrt() * r
    return d * a.cos(), d * a.sin()


def draw_defects(hw):
    """6종 결함. 모양 범위는 _inject_6way_defects 와 같고 그리는 단위만 칸이다."""
    b, dev = len(hw), hw.device
    y = torch.multinomial(torch.tensor(DEFECT_PROBS, device=dev), b, replacement=True) + 1
    yy, xx = _coords(hw)
    rr, th = (xx ** 2 + yy ** 2).sqrt(), torch.atan2(yy, xx)

    # Scratch: 끊긴 곡선
    x0, y0 = (v[:, 0] for v in _disk_points(b, 1, 0.78, dev))
    a, ln, bend = _u(b, 0, 2 * math.pi, dev, 1), _u(b, 0.36, 1.26, dev, 1), _u(b, -0.35, 0.35, dev, 1)
    x2, y2 = (x0 + ln * a.cos()).clamp(-0.92, 0.92), (y0 + ln * a.sin()).clamp(-0.92, 0.92)
    xm, ym = (x0 + x2) / 2 - bend * a.sin(), (y0 + y2) / 2 + bend * a.cos()
    t = torch.linspace(0, 1, 96, device=dev)[None]
    k = torch.arange(96, device=dev)[None]
    g0, gl = torch.randint(15, 70, (b, 1), device=dev), torch.randint(5, 16, (b, 1), device=dev)
    gap = (torch.rand(b, 1, device=dev) < 0.6) & (k >= g0) & (k < g0 + gl)
    keep = (torch.rand(b, 96, device=dev) < _u(b, 0.55, 0.85, dev, 1)) & ~gap
    q = 1 - t
    scratch = _plot(q * q * x0 + 2 * q * t * xm + t * t * x2, q * q * y0 + 2 * q * t * ym + t * t * y2, keep, hw)

    # Loc: 기울어진 타원
    a, d, rot = _u(b, 0, 2 * math.pi, dev), _u(b, 0.12, 0.72, dev), _u(b, 0, math.pi, dev)
    dx, dy = xx - d * a.cos(), yy - d * a.sin()
    u, v = dx * rot.cos() + dy * rot.sin(), -dx * rot.sin() + dy * rot.cos()
    loc = (u / _u(b, 0.10, 0.30, dev)) ** 2 + (v / _u(b, 0.08, 0.24, dev)) ** 2 <= 1

    # Edge-Loc / Edge-Ring: 가장자리 호
    d_ang = th - _u(b, -math.pi, math.pi, dev)
    d_ang = torch.atan2(d_ang.sin(), d_ang.cos()).abs()
    edge_loc = (rr >= _u(b, 0.72, 0.86, dev)) & (d_ang <= _u(b, 0.22, 0.82, dev))
    edge_ring = (rr >= _u(b, 0.78, 0.90, dev)) & (d_ang <= _u(b, 2.15, 3.20, dev))

    # Center / Donut
    dist = ((xx - _u(b, -0.10, 0.10, dev)) ** 2 + (yy - _u(b, -0.10, 0.10, dev)) ** 2).sqrt()
    center = dist <= _u(b, 0.20, 0.42, dev)
    dist = ((xx - _u(b, -0.08, 0.08, dev)) ** 2 + (yy - _u(b, -0.08, 0.08, dev)) ** 2).sqrt()
    r_in = _u(b, 0.22, 0.40, dev)
    donut = (dist >= r_in) & (dist <= r_in + _u(b, 0.14, 0.28, dev))

    fill = torch.rand(b, S, S, device=dev) < _u(b, 0.35, 0.75, dev)
    shapes = torch.stack([scratch, loc & fill, edge_loc & fill, center & fill, donut & fill, edge_ring & fill], 1)
    return shapes[torch.arange(b, device=dev), y - 1], y


def draw_similar_noise(hw, prob):
    """Scratch 를 닮은 정상 잡음 4종 (_inject_linear_sym_hn 과 같은 비율 30/30/25/15). 길이는 die 개수 기준."""
    b, dev = len(hw), hw.device
    cy, cx = 2.0 / hw[:, :1, None], 2.0 / hw[:, 1:, None]   # 칸 하나의 정규화 크기
    on = lambda n, k: (torch.arange(n, device=dev)[None, :, None] < k)

    # 짧은 토막 1~2개, 각 2~3 die
    x0, y0 = _disk_points(b, 2, 0.80, dev)
    a, ln = _u(b, 0, 2 * math.pi, dev, 2, 1), _u(b, 1.5, 3.0, dev, 2, 1)
    t = torch.linspace(0, 1, 12, device=dev)[None, None]
    keep = on(2, 1 + (torch.rand(b, 1, 1, device=dev) < 0.5)) & (torch.rand(b, 2, 12, device=dev) < 0.62)
    stub = _plot((x0 + ln * t * a.cos() * cx).flatten(1), (y0 + ln * t * a.sin() * cy).flatten(1), keep.flatten(1), hw)

    # 한 줄 위에 띄엄띄엄 놓인 점. 이웃 점은 최소 2칸 이상 떨어지게 길이를 보장
    x0, y0 = _disk_points(b, 2, 0.55, dev)
    a = _u(b, 0, 2 * math.pi, dev, 2, 1)
    ln = torch.maximum(_u(b, 0.42, 0.94, dev, 2, 1), 2.0 / 0.16 * torch.maximum(cx, cy))
    t = torch.tensor([-0.39, -0.13, 0.13, 0.39], device=dev) + _u(b, -0.05, 0.05, dev, 2, 4)
    lat = _u(b, -0.7, 0.7, dev, 2, 4)
    px, py = x0 + ln * t * a.cos() - lat * a.sin() * cx, y0 + ln * t * a.sin() + lat * a.cos() * cy
    keep = on(2, 1 + (torch.rand(b, 1, 1, device=dev) < 0.35)) & (torch.rand(b, 2, 4, device=dev) < 0.85)
    keep &= (px.abs() < 0.92) & (py.abs() < 0.92)   # 밖으로 나간 점을 가장자리에 모으지 않고 버림
    dots = _plot(px.flatten(1), py.flatten(1), keep.flatten(1), hw)

    # 같은 방향의 짧은 점선 3~5개, 각 2~4 die
    x0, y0 = _disk_points(b, 5, 0.80, dev)
    a, ln = _u(b, 0, 2 * math.pi, dev), _u(b, 2.0, 4.0, dev, 5, 1)
    t = torch.linspace(-0.5, 0.5, 11, device=dev)[None, None]
    keep = on(5, torch.randint(3, 6, (b, 1, 1), device=dev)) & (torch.rand(b, 5, 11, device=dev) < _u(b, 0.40, 0.58, dev))
    ticks = _plot((x0 + ln * t * a.cos() * cx).flatten(1), (y0 + ln * t * a.sin() * cy).flatten(1), keep.flatten(1), hw)

    # 가장자리 전체에 드문 점
    yy, xx = _coords(hw)
    rim = ((xx ** 2 + yy ** 2).sqrt() >= _u(b, 0.78, 0.90, dev)) & (torch.rand(b, S, S, device=dev) < _u(b, 0.020, 0.055, dev))

    kind = torch.bucketize(torch.rand(b, device=dev), torch.tensor([0.30, 0.60, 0.85], device=dev))
    m = torch.stack([stub, dots, ticks, rim], 1)[torch.arange(b, device=dev), kind]
    return m & (torch.rand(b, 1, 1, device=dev) < prob)


def _scatter_random(count, avail):
    """웨이퍼마다 avail 칸 중 count 개를 무작위로 고른다."""
    score = torch.rand(avail.shape, device=avail.device).masked_fill(~avail, 2.0).flatten(1)
    rank = score.argsort(1).argsort(1).view_as(avail)
    return (rank < count[:, None, None]) & avail


def draw_noise(hn, hw, free, prob):
    """hn: none / random / similar. random 은 닮은 잡음과 실제로 켜지는 칸 수가 같은 무작위 점."""
    if hn == "none":
        return torch.zeros_like(free)
    m = draw_similar_noise(hw, prob) & free
    return _scatter_random(m.sum((1, 2)), free) if hn == "random" else m


def drawing_grid(hw, grid):
    """die: 실제 격자 / pixel: 96 픽셀 격자 / shuffle: 배치 안 다른 웨이퍼의 격자 크기."""
    hw = hw.clamp(max=S)
    if grid == "pixel":
        return torch.full_like(hw, S)
    if grid == "shuffle":
        return hw[torch.randperm(len(hw), device=hw.device)]
    return hw


@torch.no_grad()
def make_pairs(x, hw, hn="similar", grid="die", hn_prob=0.80, bg_noise_max=0.04):
    """회전 전 네 장을 만든다. 잡음은 결함 유무와 상관없이 양쪽에 같은 확률로 들어간다.

    base_neg = 배경 + 잡음1            base_pos = 배경 + 잡음1 + 결함   (차이는 결함뿐)
    view_neg = 배경 + 잡음2            view_pos = 배경 + 잡음3 + 결함
    """
    b, dev = len(x), x.device
    hw = drawing_grid(hw, grid)
    ok = pass_cells(x, hw)
    dust = lambda lo, hi: torch.rand(b, S, S, device=dev) < _u(b, lo, hi, dev)
    bg = dust(0.0, bg_noise_max)
    free = ok & ~bg
    n1 = draw_noise(hn, hw, free, hn_prob)
    n2 = draw_noise(hn, hw, free, hn_prob) | dust(0.002, 0.012)
    n3 = draw_noise(hn, hw, free, hn_prob) | dust(0.002, 0.012)
    d, y = draw_defects(hw)
    new = d & free & ~n1
    valid = new.sum((1, 2)) >= MIN_DEFECT_CELLS

    good = x[:, 0] == 1
    paint = lambda cells: torch.where(to_pixels(cells, hw) & good, 2.0, x[:, 0])[:, None]
    maps = paint(bg | n1), paint(bg | n1 | d), paint(bg | n2), paint(bg | n3 | d)
    return maps, y * valid, (to_pixels(new, hw) & good)[:, None].float(), valid


@torch.no_grad()
def make_diegrid_batch(x, hw, **kw):
    """run_hybrid_ssl.compute_hybrid_loss(use_cmv=False) 에 그대로 들어가는 배치."""
    (neg, pos, v_neg, v_pos), y, flip, valid = make_pairs(x, hw, **kw)
    # 결함쌍은 같은 각도로 돌려야 하므로 채널로 묶어 한 번에 회전
    neg, pos, flip = A.hflip(A.rotate(torch.cat([neg, pos, flip], 1))).split(1, 1)
    views = A.hflip(A.rotate(torch.cat([v_neg, v_pos])))
    m12 = (F.max_pool2d(flip, 8) > 0.5).float()[:, 0]
    return to_input(torch.cat([neg, pos, views])), y, m12, valid
