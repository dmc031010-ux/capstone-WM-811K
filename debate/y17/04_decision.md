# 04 결정: y17

- 사용자 지시문 (y17 작업 지시) 이 승인이다: y14 (`--die_sep`) 를 seed 1, 2 로 확인, 5%, val 만. 커밋·푸시·삭제·기존 worktree 수정 없음, test 계산·읽기 없음.
- 02 Codex 판정 "수정 후 진행", 치명 지적 없음. C1–C5 를 03 대로 반영해 진행한다.
- 실행: z 파일 seed 1, 2 생성 (`umm_cleanbg/scripts/clean_bg.py` 그대로) → seed 1 SSL (`umm_y14`, `--ssl_only --dies ""`) → seed 1 FT (`umm_y16`, warmcos, `--no_test --save_extra`) → seed 2 SSL → seed 2 FT.
- 판정 (고정, 같은 seed 의 `runs/y16/K4_wc_lab0_s{1,2}_eval.json` 대비, seed 0 제외):
  1. 61–90 평균 macro 차: seed 1, 2 모두 > 0, 두 seed 평균 ≥ +0.005
  2. best macro 차 두 seed 평균 ≥ 0
  3. history 4자리 Scratch F1 의 61–90 평균 차, 두 seed 평균 ≥ 0
  - 모두 만족: "다른 라벨 묶음으로 확인할 가치 있음". 아니면 "y14 종료, K4 유지".
- 학습 전 검사 (`y17_precheck.py`) 가 all_ok 가 아니면 학습하지 않는다. SSL 재개가 생기면 그 seed 는 판정하지 않고 멈춘다.
- 끝나면 05 → Codex 06 → 07 후 멈춘다.
