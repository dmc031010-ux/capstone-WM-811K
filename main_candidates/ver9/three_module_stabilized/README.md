# `three_module_stabilized` (`ver9.4` · `ver9.4_simclr`) — 3모듈 + 안정화 레시피

[`three_module_base`](../three_module_base/README.md)(`Line` + `Belief` + `Pool` 기본형) 위에 **5가지 파인튜닝 안정화 레시피**를 더해 성능과 다중 seed 일관성을 동시에 끌어올린 버전입니다.

## 추가된 안정화 레시피 (`VER94_RECIPE`)
1. **`sample_pow = 0.35` (부분 균형 샘플링)**: 완전 `1:1` 균형(`pow=0.0`) 대신 클래스 장수 제곱근에 가깝게 완화해 `none → defect` 오탐을 절반 이하로 억제.
2. **`label_smoothing = 0.05`**: 5% 소량 라벨 환경에서의 과적합 및 과신(overconfidence) 완화 (`Ls`, `La` 모두 적용).
3. **`attn_wd = 0.02`**: 새로 붙인 `Line`/`Belief`/`Pool`/`fc` 모듈(2D 가중치)에만 별도 강한 Weight Decay 적용 (`bias`, `LayerNorm`, `rel_pos_bias`, `pos_emb` 제외).
4. **`warmup_epochs = 5` + `cosine` (`min_lr=0.05`)**: 초반 5 epoch 선형 워밍업(`0.1→1.0`)으로 사전학습 백본 충격을 줄이고, 이후 코사인 감쇠로 안정 수렴.
5. **`use_hflip = True`**: 파인튜닝 약증강에 회전 외에 좌우 반전(`hflip`) 추가. *(+ 기존 `aux_belief_w = 0.3`, `grad_clip = 1.0` 유지)*

## 실측 성능 비교 (`ResNet-18`, 5% 라벨 6,919장)

| 버전 | 사전학습 인코더 | Seed | Test Macro F1 | Scratch F1 | 핵심 의의 |
| --- | --- | --- | ---: | ---: | --- |
| `ver9.4B2` *(비교)* | `ver7` (MaskLat) | 2-seed | `0.8468 ± 0.0011` *(재실행 s0 `0.8297`)* | `0.6633` | 순정 FT 3모듈 기준선 (`Val 0.8272 / Val Scratch 0.5729`) |
| **`ver9.4`** ⭐ | **`ver7` (MaskLat)** | **2-seed** | **`0.8527 ± 0.0001`** *(재현 s0 `0.8504`)* | **`0.6777 ± 0.0000`** *(재현 s0 `0.6513`)* | **전 9개 클래스 상승** · 신규 s0 실측 `Val 0.8433 / Val Scratch 0.6024` (`TP 75/119, n->S 43`) |
| **`ver9.4_simclr`** ⭐ | **`SimCLR` (`ver3`)** | `seed 0` | **`0.8674`** *(재현 s0 `0.8611`)* | `0.6585` *(재현 s0 `0.6639`)* | **전체 Macro F1 1위** · 신규 s0 실측 `Val 0.8531 / Val Scratch 0.6349` (`TP 80/119, n->S 31`) |

## 포함된 파일
- [`recipe_config.py`](./recipe_config.py): `VER94_RECIPE`, `build_stabilized_optimizer()`, `build_warmup_cosine_scheduler()` 독립 참조 구현
