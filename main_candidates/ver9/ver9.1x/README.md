# `ver9.1x` — Spatial Self-Attention 최적 위치 탐색

## 도입 목적
- 기존 ResNet CNN은 `3×3` 국소 커널 위주라 웨이퍼를 가로지르는 긴 `Scratch`나 떨어진 결함 조각 간의 전역 문맥을 연결하기 어렵습니다.
- 따라서 ResNet 스테이지 사이에 2D 위치 임베딩이 포함된 Multi-Head Self-Attention(`SpatialSelfAttention`)을 삽입해 **가장 효과적인 삽입 위치**를 탐색했습니다.

## 실험 변형 & 결과 (`ResNet-18`, 5% 라벨, `seed=0`)

| 버전 | 삽입 위치 (격자 크기) | 게이트(`use_gate`) | Test Macro F1 | Scratch F1 | 판단 |
| --- | --- | --- | ---: | ---: | --- |
| `ver9.1A` | `layer4` 뒤 (`3×3`, 9토큰) | `False` | `0.8253` | `0.4715` | `Val 0.8032 / Val Scratch 0.3916` (해상도가 너무 거칠어 세밀한 선 연결에 한계) |
| **`ver9.1B`** | **`layer3` 뒤 (`6×6`, 36토큰)** | **`True` (0-init)** | **`0.8286`** *(신규 s0: `0.7960`)* | **`0.4956`** *(신규 s0: `0.3171`)* | **최적 위치 확정** · 신규 s0 실측 `Val 0.8071 / Val Scratch 0.3460` (`TP 41/119, n->S 68`) |
| `ver9.1C` | `layer2` 뒤 (`12×12`, 144토큰) | `True` (0-init) | `0.8178` *(신규 s0: `0.8024`)* | `0.4740` *(신규 s0: `0.3937`)* | 토큰 수(144개) 대비 5% 소량 라벨 과적합 · 신규 s0 실측 `Val 0.8041 / Val Scratch 0.4355` (`TP 54/119, n->S 68`) |

## 포함된 파일
- [`spatial_self_attention.py`](./spatial_self_attention.py): `PositionalEncoding2D`, `SpatialSelfAttention` 및 `layer4/layer3/layer2` 적용 예시
