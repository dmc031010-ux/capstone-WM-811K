# `three_module_base` (`ver9.4B2` · `ver3_B2`) — 3모듈 통합 기본형

앞단(**`Line`: `OrientedLineBranchBase`**), 중단(**`Belief`: `IterativeSpatialBeliefAttentionBase`**), 말단(**`Pool`: `SpatialEvidencePoolingBase`**) 3가지 기본형 모듈을 하나의 ResNet-18에 동시에 결합한 구조입니다.  
파인튜닝 학습 트릭(`cosine`, `warmup`, `label smoothing`) 없이 **순수 3모듈 구조만 적용(`aux_belief_w=0.3`, `grad_clip=1.0`)**하여, 사전학습 인코더 종류(`ver7` vs `SimCLR`)에 따른 순수 구조 효과를 검증했습니다.

## 실측 성능 비교 (`ResNet-18`, 5% 라벨 6,919장)

| 버전 | 사전학습 인코더 | Seed | Val Macro F1 | Test Macro F1 | Scratch F1 (`TP/120`, `n→S`) | Loc | Edge-Loc | Near-full |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `ver9.4B2` | `ver7` (Checkerboard MaskLat) | `0` | `0.8272` | `0.8297` | `0.5900` (`59/120`, `17`) | `0.7443` | `0.8004` | `0.8571` |
| `ver9.4B2` | `ver7` (Checkerboard MaskLat) | `1` | `0.8302` | `0.8457` | `0.6696` | - | - | - |
| **`ver3_B2`** ⭐ | **`SimCLR` (`ver3`)** | **`0`** | `0.8251` | **`0.8640`** | `0.6204` (`67/120`, `24`) | **`0.7666`** | **`0.8047`** | **`0.9655`** |

> **핵심 의의**:
> 1. **3대 병목 동시 해소의 시너지**: 단독(`line_base` `0.8230` / `belief_base` `0.8288` / `pool_base` `0.8275`)으로 쓸 때보다 세 모듈을 동시에 결합할 때 비로소 얇은 선 보존 → 문맥 연결 → 증거 집중 풀링 파이프라인이 완성됩니다.
> 2. **사전학습 백본 독립적 범용성**: `SimCLR` 백본에 3모듈을 얹은 `ver3_B2`가 `SimCLR` 기준선(`0.8391`) 대비 **`+2.49%p`** 상승한 **`0.8640`**을 기록하며 아키텍처의 범용성을 입증했습니다.

## 포함된 파일
- [`three_module_resnet.py`](./three_module_resnet.py): `attach_three_modules_base(resnet_model, num_classes=9)` 통합 래퍼
- [`metrics_ver9.4B2_seed0.json`](./metrics_ver9.4B2_seed0.json): `ver9.4B2` (`seed=0`) 평가 로그
- [`metrics_ver3_B2_seed0.json`](./metrics_ver3_B2_seed0.json): `ver3_B2` (`seed=0`) 평가 로그
