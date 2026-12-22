# `line_base` (`ver9.70`) — 8방향 선형 리지 보조 스트림 기본형

## 도입 목적
- 표준 ResNet-18은 초반 `conv1(stride 2) + maxpool(stride 2)`를 거치며 `96×96 → 24×24`로 급격히 축소되면서 **1~2px 두께의 얇은 `Scratch` 선이 배경(`0`)에 평균 내어져 손실**됩니다.
- 본선(`layer1~3`)과 별도로 원본 `96×96` 입력에서 얇은 선형 신호를 직접 추출해 `layer3` 뒤(`6×6`)에 합류시키는 보조 스트림으로 도입했습니다.

## 동작 원리 (`OrientedLineBranchBase`)
1. **웨이퍼 평균 불량 밀도 제거 (`_anom`)**: `(defect - mean_d) * wafer`로 배경 노이즈 바닥과 웨이퍼 외곽 경계 반응을 먼저 덜어냄.
2. **8방향 zero-mean 리지 필터 (`k9`, `k15`)**: `9×9`·`15×15` 크기의 8각도(`0°~157.5°`) 직선 커널(중앙 `+`, 양옆 `-0.5` 억제 날개)을 적용해 뭉친 결함·등방성 노이즈를 상쇄.
3. **방향성 이방성 (`max - mean`)**: 특정 한 방향으로만 강하게 반응하는 얇은 선(Scratch)을 분리.
4. **피크 보존 축소**: 6채널(`defect, anom, max9, aniso9, max15, aniso15`)을 경량 Conv + `MaxPool2d(2)` 4단계(`96→48→24→12→6`)로 줄여 `6×6` 본선에 전달.

## 실측 성능 (`ver9.70`, `seed=0`, 단독 적용)
- Test Macro F1: `0.8230`
- Scratch F1: `0.5024` (`TP=52/120`, `none→Scratch=30`)
- Loc: `0.7139` / Edge-Loc: `0.7367` / Near-full: `0.8966`

## 포함된 파일
- [`line_base.py`](./line_base.py): `OrientedLineBranchBase` 독립 모듈
- [`metrics.json`](./metrics.json): `ver9.70_ssl50_ft30` 원본 평가 로그
