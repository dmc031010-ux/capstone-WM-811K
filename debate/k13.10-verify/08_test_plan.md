# 08 test 1회 공개 계획 (test 를 읽기 전에 고정)

## 보고 대상 (val 로 확정, 이후 변경 없음)
- 주 후보: **K4 = k13.4, SSL 배치 128 · FT 배치 256, 5% 라벨 `labeled_subset(0.05, 0)`**
- seed 0 / 1 / 2 의 val 최고 체크포인트 `best.pt` (best epoch **86 / 53 / 84**)
  - `runs/resnet18/p0.05/seedN/k13.4_ssl50_ft30_lab0/`
- 대조 (보조): S (ver3 SimCLR) 5% seed 0/1/2, WaFixMatch 재현 seed 0.
- 1% (보조): K4 와 S 의 1% seed 0/1/2 `best.pt`.

## 읽는 값
- 각 실행의 `metrics.json` 의 `test` 필드 (best.pt 기준 test macro F1, 클래스별 F1). 학습 중 기록된 `history[*].test_macro_f1` 은 쓰지 않음.
- 새로 학습하거나 추론 설정 (임계값 조정 등) 을 바꾸지 않음. argmax 그대로.

## 목표 판정 (프로젝트 기준, 5% 주 후보)
1. test macro F1 **3 seed 평균 > 0.79497** (WaFixMatch 재현)
2. 다섯 소수 클래스 test F1 **3 seed 평균 ≥ 하한**: Near-full 0.8367, Donut 0.8019, Random 0.7174, Scratch 0.4346, Loc 0.6309
3. 보조로 seed 별 통과 여부도 함께 보고 (판정은 1·2 의 평균 기준)
- 둘 다 만족 → "목표 달성", 하나라도 미달 → "목표 미달" 로 그대로 보고. test 결과를 보고 후보·체크포인트·설정을 바꾸지 않음.

## 보고 시 명시할 것
- 판정에는 val 만 사용했으나, 실행 중 test 가 계산·로그에 기록되었음 (07 R6).
- SSL 배치·step 이 S 와 다름 (07 R1), K4 seed 0 은 SSL 재개 실행 (07 R2).
