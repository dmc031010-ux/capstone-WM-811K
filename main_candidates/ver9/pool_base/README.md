# `pool_base` (`ver9.90`) — 공간 증거 게이트 풀링 기본형

## 도입 목적
- 기존 ResNet 말단의 `AdaptiveAvgPool2d((1, 1))`는 `3×3` 9칸을 무조건 `1/9` 동일 가중치로 평균냅니다.
- **`Scratch`처럼 1~2칸에만 국소적으로 존재하는 결함은 나머지 7~8개 정상 칸과 평균 내어지며 신호가 희석**되므로, 결함 증거가 켜진 칸에 가중치를 집중하는 풀링(`SpatialEvidencePoolingBase`)을 도입했습니다.

## 동작 원리 (`SpatialEvidencePoolingBase`)
1. **증거 게이트 점수**: `3×3` 9칸 각각의 토큰에 `LayerNorm → Linear(hidden) → GELU → Linear(1)`을 통과시켜 중요도 점수 `scores`를 산출.
2. **0-초기화(Zero-init) 안전 출발**: 마지막 Linear의 weight/bias를 `0`으로 초기화해 학습 시작 시 `softmax(0) = 1/9` (기존 AvgPool과 동일)에서 안정적으로 출발하고, 학습되면서 결함이 있는 칸으로 가중치가 모임.

## 실측 성능 (`ver9.90`, `seed=0`, 단독 적용)
- Val Macro F1: `0.8147` (`Pool` 단독 탐색 중 Val 1위)
- Test Macro F1: `0.8275`
- Scratch F1: `0.4396` (`TP=60/120`, `none→Scratch=82`)
- Loc: `0.7171` / Edge-Loc: `0.7892` / Near-full: `0.9333`

## 포함된 파일
- [`pool_base.py`](./pool_base.py): `SpatialEvidencePoolingBase` 독립 모듈
- [`metrics.json`](./metrics.json): `ver9.90_ssl50_ft30` 원본 평가 로그
