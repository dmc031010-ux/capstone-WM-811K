"""ver7~k10 Phase 1: Latent Multi-Masking Ensemble Consistency (디코더 없음, 잠재 공간 연산만).

원본 x → 타깃 인코더(EMA, gradient 멈춤) → z (원본 특징)
바둑판 마스킹 4장 → 온라인 인코더 (→ 선택적 Projector) → Predictor → 예측 4개 평균 = p
loss = 1 - cos(p, z) (또는 dense_6x6 / infonce / uniformity / vicreg / debiased_infonce)
Phase 2 는 labeled 미세조정 (selfsup.finetune) 을 사용.
"""
import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import augment as A
from .engine import set_seed
from .models import FiLMResNet, to_input
from .progress import log_line, pbar
from .selfsup import V3, _encoder

# ver6.1 기본 상수 (cell=12; ver7/ver9/k10 은 cell=6 을 인자로 전달)
V61 = dict(n_masks=4, cell=12, ema=0.996)


def _forward_dense_6x6(enc, x):
    """표준 ResNet-18 인코더 파라미터 이름 그대로 유지하면서 layer3(6x6, 256) + upsampled layer4(3x3->6x6, 512) 결합."""
    h = enc.conv1(x)
    h = enc.bn1(h)
    h = enc.relu(h)
    h = enc.maxpool(h)
    h = enc.layer1(h)
    h = enc.layer2(h)
    f3 = enc.layer3(h)
    f4 = enc.layer4(f3)
    f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((f3, f4_up), dim=1)


def _forward_enc_with_f2(enc, x):
    """표준 ResNet 인코더 순전파 중 layer2(12x12, 128ch)와 전역 특징(512ch)을 함께 반환."""
    h = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
    f1 = enc.layer1(h)
    f2 = enc.layer2(f1)
    f3 = enc.layer3(f2)
    f4 = enc.layer4(f3)
    return torch.flatten(enc.avgpool(f4), 1), f2


def _forward_target_f2(enc, x):
    """타깃 EMA 인코더에서 layer2(12x12, 128ch) 지역 특징만 추출."""
    h = enc.maxpool(enc.relu(enc.bn1(enc.conv1(x))))
    return enc.layer2(enc.layer1(h))


class MaskedLatentModel(nn.Module):
    """Encoder(ResNet-18, 512) + Predictor (+ 선택적 Projector). 타깃 인코더는 온라인 인코더의 EMA 복사본.

    use_projector: False | True | "wide" | "wide_bn"
    dense_6x6=True (k10.2): layer3+layer4 (768ch, 6x6) 1x1 Conv2d Projector/Predictor 사용.
    l2_masked=True (k10.9): 8x8 격자 정렬 마스킹된 칸의 layer2(12x12, 128ch) 지역 예측 Predictor 사용.
    """

    def __init__(self, arch, mlp=True, use_projector=False, size=None, dense_6x6=False, l2_masked=False):
        super().__init__()
        self.dense_6x6 = dense_6x6
        self.l2_masked = l2_masked
        self.encoder, dim = _encoder(arch)
        if size is not None:   # ver8.2: 인코더 (온라인 / 타깃 모두) 를 크기 조건 FiLM ResNet 으로
            self.encoder = FiLMResNet(self.encoder, size)
        if dense_6x6:
            self.projector = nn.Sequential(
                nn.Conv2d(768, 512, 1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 256, 1, bias=False),
                nn.BatchNorm2d(256),
            )
            self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)
            self.predictor = nn.Sequential(
                nn.Conv2d(256, 256, 1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 1),
            )
        elif use_projector:
            if use_projector in ("wide", "wide_bn"):
                proj_hid, proj_out, pred_hid = 512, 256, 256
            else:
                proj_hid, proj_out, pred_hid = 256, 128, 256
            proj_layers = [
                nn.Linear(dim, proj_hid),
                nn.BatchNorm1d(proj_hid),
                nn.ReLU(inplace=True),
                nn.Linear(proj_hid, proj_out, bias=(use_projector != "wide_bn")),
            ]
            if use_projector == "wide_bn":
                proj_layers.append(nn.BatchNorm1d(proj_out))
            self.projector = nn.Sequential(*proj_layers)
            self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)
            self.predictor = nn.Sequential(
                nn.Linear(proj_out, pred_hid), nn.BatchNorm1d(pred_hid), nn.ReLU(inplace=True), nn.Linear(pred_hid, proj_out)
            )
        else:
            self.projector = None
            self.target_projector = None
            self.predictor = (nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
                              if mlp else nn.Linear(dim, dim))
        self.local_predictor = (
            nn.Sequential(nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Linear(128, 128))
            if l2_masked else None
        )
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, m):
        pairs = [(self.target, self.encoder)]
        if self.target_projector is not None:
            pairs.append((self.target_projector, self.projector))
        for tgt, src in pairs:
            for t, o in zip(tgt.state_dict().values(), src.state_dict().values()):
                if t.dtype.is_floating_point:
                    t.mul_(m).add_(o.detach(), alpha=1 - m)
                else:
                    t.copy_(o)


def _pooled_loss(pooled, z, loss_mode=None):
    b = z.shape[0]
    if loss_mode == "infonce":
        p_norm = F.normalize(pooled, dim=1)
        z_norm = F.normalize(z, dim=1)
        logits = (p_norm @ z_norm.T) / V3["ssl_temp"]
        return F.cross_entropy(logits, torch.arange(b, device=z.device))
    if loss_mode == "uniformity":
        p_norm = F.normalize(pooled, dim=1)
        align = 1 - F.cosine_similarity(pooled, z, dim=1).mean()
        sq_pdist = (2.0 - 2.0 * (p_norm @ p_norm.T)).clamp_min(0.0)
        off_mask = ~torch.eye(b, dtype=torch.bool, device=z.device)
        unif = torch.log(torch.exp(-2.0 * sq_pdist[off_mask]).mean().clamp_min(1e-12))
        return align + 0.1 * unif
    if loss_mode == "vicreg":
        align = 1 - F.cosine_similarity(pooled, z, dim=1).mean()
        u = F.normalize(pooled, dim=1) * math.sqrt(pooled.shape[1])
        std = torch.sqrt(u.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        u_c = u - u.mean(dim=0, keepdim=True)
        cov = (u_c.T @ u_c) / max(b - 1, 1)
        off_cov = cov[~torch.eye(u.shape[1], dtype=torch.bool, device=z.device)]
        cov_loss = (off_cov ** 2).mean()
        return align + 0.1 * var_loss + 0.1 * cov_loss
    if loss_mode == "debiased_infonce":
        p_norm = F.normalize(pooled, dim=1)
        z_norm = F.normalize(z, dim=1)
        z_sim = (z_norm @ z_norm.T).detach()
        neg_w = (1.0 - z_sim.clamp_min(0.0)).clamp(min=0.05)
        log_w = torch.log(neg_w)
        log_w.fill_diagonal_(0.0)
        logits = (p_norm @ z_norm.T) / V3["ssl_temp"] + log_w
        return F.cross_entropy(logits, torch.arange(b, device=z.device))
    return 1 - F.cosine_similarity(pooled, z, dim=1).mean()


def _encode_target(model, x, idx=None):
    with torch.no_grad():
        model.target.train()  # BYOL 처럼 배치 통계로 BN (EMA 된 running 통계는 쓰지 않음)
        if model.dense_6x6:
            model.target_projector.train()
            return model.target_projector(_forward_dense_6x6(model.target, to_input(x))).float()
        z = model.target(to_input(x)) if idx is None else model.target(to_input(x), idx)
        if model.target_projector is not None:
            model.target_projector.train()
            z = model.target_projector(z)
        return z.float()


def _predict_online(model, xm_flat, idx_flat=None):
    if model.dense_6x6:
        h = model.projector(_forward_dense_6x6(model.encoder, to_input(xm_flat)))
        return model.predictor(h).float()
    h = model.encoder(to_input(xm_flat)) if idx_flat is None else model.encoder(to_input(xm_flat), idx_flat)
    if model.projector is not None:
        h = model.projector(h)
    return model.predictor(h).float()


def _l2_masked_loss(model, f2, x_clean_flat, masks_flat):
    """8x8 격자 정렬 마스킹에서 100% 가려진 웨이퍼 내부 칸(layer2, 12x12)만 1 - cos 계산."""
    wafer_cell = (F.avg_pool2d((x_clean_flat > 0).float(), 8, 8) > 0.1).squeeze(1)
    m_cell = (F.avg_pool2d(masks_flat.float(), 8, 8) > 0.99).squeeze(1) & wafer_cell
    if not m_cell.any():
        return 0.0 * sum(p.sum() for p in model.local_predictor.parameters())
    with torch.no_grad():
        model.target.train()
        f2_t = _forward_target_f2(model.target, to_input(x_clean_flat))
        z_m = f2_t.permute(0, 2, 3, 1)[m_cell].float()
        del f2_t
    p_m = model.local_predictor(f2.permute(0, 2, 3, 1)[m_cell]).float()
    return 1.0 - F.cosine_similarity(p_m, z_m, dim=-1).mean()


def consistency_loss(model, x, xm, loss_mode=None, idx=None, x_clean=None, masks=None):
    """x: 원본 (B,1,H,W), xm: 마스킹본 (n,B,1,H,W). 반환: (loss, z_for_std)."""
    n, b = xm.shape[:2]
    z = _encode_target(model, x, idx=idx)
    if model.l2_masked:
        h, f2 = _forward_enc_with_f2(model.encoder, to_input(xm.flatten(0, 1)))
        if model.projector is not None:
            h = model.projector(h)
        p = model.predictor(h).float()
        pooled = p.view(n, b, -1).mean(0)
        loss_global = _pooled_loss(pooled, z, loss_mode=loss_mode)
        loss_masked = _l2_masked_loss(model, f2, x_clean.flatten(0, 1), masks.flatten(0, 1))
        return loss_global + 0.5 * loss_masked, z
    idx_flat = idx.repeat(n) if idx is not None else None
    p = _predict_online(model, xm.flatten(0, 1), idx_flat=idx_flat)
    if model.dense_6x6:
        p_map = p.view(n, b, 256, 6, 6).mean(0)
        wafer_frac = F.avg_pool2d((x > 0).float(), 16, 16).squeeze(1)
        defect_frac = F.avg_pool2d((x == 2).float(), 16, 16).squeeze(1)
        w_cell = (wafer_frac > 0.05).float() * (1.0 + 2.0 * defect_frac)
        cos_map = F.cosine_similarity(p_map, z, dim=1)
        loss = ((1.0 - cos_map) * w_cell).sum() / w_cell.sum().clamp_min(1.0)
        return loss, z.permute(0, 2, 3, 1).reshape(-1, 256)
    pooled = p.view(n, b, -1).mean(0)
    return _pooled_loss(pooled, z, loss_mode=loss_mode), z


def _step_chunked_views(model, x, xm, scaler, loss_mode=None, idx=None):
    """k10.3용 메모리 절약 역전파: n개 뷰를 1개씩 순전파/역전파해 피크 VRAM을 < 2.5GB로 유지."""
    n, b = xm.shape[:2]
    z = _encode_target(model, x, idx=idx)
    bn_mods = [m for m in (model.encoder, model.projector, model.predictor)
               if m is not None for mod in m.modules() if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d))
               for m in [mod]]
    saved_track = [m.track_running_stats for m in bn_mods]
    for m in bn_mods:
        m.track_running_stats = False
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            p_list = [_predict_online(model, xm[i], idx_flat=idx) for i in range(n)]
            pooled = torch.stack(p_list, dim=0).mean(0)
    finally:
        for m, ts in zip(bn_mods, saved_track):
            m.track_running_stats = ts

    pooled_leaf = pooled.detach().requires_grad_(True)
    loss = _pooled_loss(pooled_leaf, z, loss_mode=loss_mode)
    scaler.scale(loss).backward()
    g_pooled = pooled_leaf.grad / n

    for i in range(n):
        with torch.autocast("cuda", dtype=torch.float16):
            p_i = _predict_online(model, xm[i], idx_flat=idx)
        p_i.backward(g_pooled)
    return loss.detach(), z


def _views(x, cell=6, n_masks=V61["n_masks"], ratio=0.5, dilate=0, crop=False, flip=False,
           mask_val=0.0, wafer_only_mask=False, align_geo=False, denoise_p=0.0, sym_crop=False,
           l2_masked=False, mask_mode=None):
    """(원본 입력, 마스킹본 (n,B,1,H,W)). align_geo=True 이면 타깃과 마스킹본이 같은 기하 좌표를 공유."""
    cells = tuple(cell) if isinstance(cell, (tuple, list)) else (cell,) * n_masks
    ratios = tuple(ratio) if isinstance(ratio, (tuple, list)) else (ratio,) * n_masks
    if len(cells) != n_masks:
        raise ValueError(f"Expected {n_masks} cell sizes, got {cells}")
    if len(ratios) != n_masks:
        raise ValueError(f"Expected {n_masks} mask ratios, got {ratios}")
    src = A.sym_crop(x) if sym_crop else x
    base_geo = (lambda v: A.hflip(A.rotate(v))) if flip else A.rotate
    rot = (lambda v: A.add_dilated(base_geo(v), dilate)) if dilate else base_geo
    add_n = (lambda v: A.noise(v, p=denoise_p)) if denoise_p > 0.0 else (lambda v: v)
    if align_geo:
        x_geo = rot(src)
        xm = torch.stack([
            A.checker_mask(add_n(x_geo), c_sz, r_val, mask_val=mask_val, wafer_only=wafer_only_mask)
            for c_sz, r_val in zip(cells, ratios)
        ])
        return x_geo, xm
    if l2_masked:
        x_list, xm_list, m_list = [], [], []
        for c_sz, r_val in zip(cells, ratios):
            xv = A.crop(rot(src)) if crop else rot(src)
            xmv, mv = A.checker_mask(
                add_n(xv), c_sz, r_val, mask_val=mask_val, wafer_only=wafer_only_mask,
                return_mask=True, grid_align=True,
            )
            x_list.append(xv)
            xm_list.append(xmv)
            m_list.append(mv)
        return rot(src), torch.stack(xm_list), torch.stack(x_list), torch.stack(m_list)
    if mask_mode == "polar":
        xm = torch.stack([
            A.polar_mask(add_n(A.crop(rot(src)) if crop else rot(src)), mask_val=mask_val)
            for _ in range(n_masks)
        ])
        return rot(src), xm
    if mask_mode == "mix_stripe":
        specs = (("checker", 6), ("checker", 10), ("stripe_v", 6), ("stripe_h", 10))
        xm = torch.stack([
            A.checker_mask(add_n(A.crop(rot(src)) if crop else rot(src)), sz, r_val, mask_val=mask_val, wafer_only=wafer_only_mask)
            if kind == "checker" else
            A.stripe_mask(add_n(A.crop(rot(src)) if crop else rot(src)), sz, "v" if kind == "stripe_v" else "h")
            for (kind, sz), r_val in zip(specs, ratios)
        ])
        return rot(src), xm
    xm = torch.stack([
        A.checker_mask(add_n(A.crop(rot(src)) if crop else rot(src)), c_sz, r_val, mask_val=mask_val, wafer_only=wafer_only_mask)
        for c_sz, r_val in zip(cells, ratios)
    ])
    return rot(src), xm


def pretrain(ds, sub, args, device, out_path, cell=6, n_masks=V61["n_masks"], ratio=0.5, mlp=True,
             dilate=0, crop=False, flip=False, loss_mode=None, use_projector=False, size=None,
             mask_val=0.0, wafer_only_mask=False, dense_6x6=False, chunk_views=False, denoise_p=0.0, sym_crop=False,
             l2_masked=False, mask_mode=None):
    """Phase 1. 온라인 인코더(state_dict, fc 제외)를 저장 — selfsup.finetune 이 그대로 읽음."""
    set_seed(args.seed)
    model = MaskedLatentModel(
        args.arch,
        mlp=True if mlp is None else mlp,
        use_projector=use_projector,
        size=size,
        dense_6x6=dense_6x6,
        l2_masked=l2_masked,
    ).to(device)
    params = list(model.encoder.parameters()) + list(model.predictor.parameters())
    if model.projector is not None:
        params += list(model.projector.parameters())
    if model.local_predictor is not None:
        params += list(model.local_predictor.parameters())
    opt = torch.optim.AdamW(params, lr=V3["ssl_lr"], weight_decay=1e-4)
    B = args.batch_size
    steps = len(sub) // B
    total = steps * args.ssl_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * k / total)))
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(args.seed)

    # 에폭마다 중간 저장 → 중간에 죽으면 다시 실행 시 이어서 (끝나면 삭제)
    ckpt_path, start = out_path + ".ckpt", 1
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        start = ck["ep"] + 1
        print(f"--- resume from {ckpt_path} (epoch {ck['ep']} done)", flush=True)

    ep_bar = pbar(range(start, args.ssl_epochs + 1), total=args.ssl_epochs, initial=start - 1, desc=f"SSL {args.method}", unit="ep", leave=True)
    for ep in ep_bar:
        model.encoder.train()
        model.predictor.train()
        if model.projector is not None:
            model.projector.train()
        if model.local_predictor is not None:
            model.local_predictor.train()
        t, tot, zstd = time.time(), 0.0, 0.0
        perm = rng.permutation(sub)
        step_bar = pbar(range(steps), total=steps, desc=f"  ep {ep}/{args.ssl_epochs}", unit="step", leave=False)
        for s in step_bar:
            with torch.no_grad():
                batch_ids = np.sort(perm[s * B:(s + 1) * B])
                if l2_masked:
                    x, xm, x_clean, masks = _views(
                        ds.fetch(batch_ids, device), cell, n_masks, ratio, dilate, crop, flip,
                        mask_val=mask_val, wafer_only_mask=wafer_only_mask, align_geo=dense_6x6, denoise_p=denoise_p,
                        sym_crop=sym_crop, l2_masked=True, mask_mode=mask_mode,
                    )
                else:
                    x, xm = _views(
                        ds.fetch(batch_ids, device), cell, n_masks, ratio, dilate, crop, flip,
                        mask_val=mask_val, wafer_only_mask=wafer_only_mask, align_geo=dense_6x6, denoise_p=denoise_p,
                        sym_crop=sym_crop, mask_mode=mask_mode,
                    )
                    x_clean, masks = None, None
                idx = torch.as_tensor(batch_ids, device=device) if size is not None else None
            opt.zero_grad(set_to_none=True)
            if chunk_views and not dense_6x6 and not l2_masked:
                loss, z = _step_chunked_views(model, x, xm, scaler, loss_mode=loss_mode, idx=idx)
            else:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss, z = consistency_loss(model, x, xm, loss_mode=loss_mode, idx=idx, x_clean=x_clean, masks=masks)
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            model.update_target(V61["ema"])
            tot += loss.item()
            # 붕괴 감시: 정규화 벡터의 차원별 표준편차 평균 (건강 ≈ 1/sqrt(D), 붕괴 → 0)
            zstd += F.normalize(z, dim=1).std(0).mean().item()
            if (s + 1) % 20 == 0:
                step_bar.set_postfix(loss=f"{tot / (s + 1):.4f}", refresh=False)

        ep_bar.set_postfix(loss=f"{tot / steps:.4f}", z_std=f"{zstd / steps:.4f}")
        log_line(f"ssl epoch={ep} loss={tot / steps:.4f} z_std={zstd / steps:.4f} sec={time.time() - t:.1f}")
        torch.save(dict(
            ep=ep, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
            rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
        ), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    torch.save(model.encoder.state_dict(), out_path)
    os.remove(ckpt_path)
