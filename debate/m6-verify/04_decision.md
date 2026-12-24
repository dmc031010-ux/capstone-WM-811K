# 04 결정 (사용자, 2026-12-24)

- 03 의 수정 계획대로 진행.
- **C4 승인**: Q2 에 "Scratch·Near-full·Donut·Random·Loc 각각 K4_e 대비 seed 대응 평균 차 ≥ −0.03" 추가.
- **C3 유지**: test 는 스크립트가 계산하더라도 읽지 않음. 로그는 test 부분을 걸러 보고, 집계 스크립트는 val 만 읽음. `--val_only` 는 추가하지 않음.
- C1·C2·C5·빠진 검증은 03 대로 반영.

## 확정 판정 기준 (실행 전 고정, val 만)
- **Q1. M6 − S_e**: best val macro 평균 차 ≥ +0.02 / 61–90 평균 차 3 seed 모두 > 0 / Scratch 평균 차 ≥ +0.05 / Near-full·Donut·Random·Loc 평균 차 각각 ≥ −0.03 이고 seed 별 값 ≥ 0.8589 / 0.7867 / 0.7987 / 0.6319
- **Q2. M6 − K4_e** (Q1 통과 시, 모두 만족하면 채택): 61–90 평균 차 ≥ +0.005 / best val macro 평균 차 ≥ 0 / Scratch·Near-full·Donut·Random·Loc 평균 차 각각 ≥ −0.03
- **Q3. M6 − M6-noTwin**: Scratch 차 3 seed 모두 > 0, 평균 ≥ +0.05
- **Q4. M6 − M6-noHN (`--hn_prob 0 --hn_view_fixed`)**: 61–90 평균 차 3 seed 모두 ≥ 0, 평균 ≥ +0.005
- 기존 경로 S·K4 값은 참고 표로만. 단계 4 nested 는 참고만.

## 진행 범위 (이번 승인)
1. 코드 수정 (`umm_m6` worktree 만) + 짧은 검사
2. S_e·K4_e FT × seed 0/1/2
3. M6 단계 1 × seed 0/1/2 → 멈추고 Q1·Q2 보고 (단계 2·3 은 별도 승인)

## 추가 결정 (사용자, 2026-12-24, 단계 1 결과 확인 후)
- 단계 1 결과: Q1·Q2 사전 기준 미충족 (M6 채택 안 함).
- **단계 2 (M6-noTwin, `--lam_twin 0`, tag `m6_notwin_lab0`) × seed 0/1/2 진행 → Q3 판정.** 기준은 위 그대로 (Scratch 차 3 seed 모두 > 0, 평균 ≥ +0.05). 결론은 "M6 설정에서 Twin 항을 켰을 때의 Scratch 차이" 로 한정.
- 단계 3 (noHN) 은 이번에 돌리지 않음.
