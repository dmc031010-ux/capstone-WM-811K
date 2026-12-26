# 04 결정: y18

- 사용자 지시문 (y18 작업 지시) 이 승인이다. 커밋·푸시·삭제·기존 worktree 수정 없음. test 행은 학습·추론·평가·숫자 계산에 쓰지 않는다. 고정값과 판정 기준은 바꾸지 않는다.
- 02 Codex 판정 "수정 후 진행", 치명 지적 없음. C1–C5 를 03 대로 반영했다 (B 는 7입력 + 0 고정, 보고 항목 추가, 큐·판정 시험).
- 학습 전 검사 `y18_precheck.json` all_ok true, 실제 CLI 점검 통과, 판정 selftest 통과.
- 실행: `y18_queue.sh` — A (숫자 7개) s0, s1, s2 → `--gate` → 통과면 B (불량률·칩 수, 나머지 0) s0, s1, s2. warmcos, 90 epoch, `--no_test --save_extra`, label_seed 0, K4 인코더.
- 판정 (같은 seed 의 `runs/y16/K4_wc_lab0_s*` 대비, 반올림 전 값):
  1. 61–90 평균 macro 차 세 seed 모두 > 0, 평균 ≥ +0.005
  2. best macro 평균 차 ≥ 0
  3. Scratch, Edge-Loc 61–90 F1 평균 차 각각 ≥ 0
  4. Near-full, Donut, Random, Loc 61–90 F1 평균 차 각각 ≥ −0.01
  - 모두 만족: "2단계 설계 가치 있음" (이 val 에서 후속 검증할 후보). 아니면 "미달, K4 warmcos 유지".
  - 세 seed 모두 A > B (61–90 macro) 일 때만 "덩어리와 뚜렷함 정보의 효과가 보인다".
- 끝나면 05 → Codex 06 → 07 후 멈춘다.
