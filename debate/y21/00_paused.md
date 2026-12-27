# y21 보류 (학습 시작 전)

- 멈춘 시각: 2026-12-27 04:48 확인 (Codex 02 검토를 04:44 에 시작한 뒤 중단).
- 이유: 사용자가 순서를 바꿈 (y22 를 먼저 한다). **y21 결과는 하나도 나오지 않음.** 본 학습 0/18회, `runs/y21/` 과 `runs/y21_queue.log` 없음. 학습 전 검사의 2 epoch 시험만 했고, 그 값은 결과가 아니다.

## 끝난 단계
- worktree `C:/Users/annan/umm_y21` (브랜치 `y21samp` @ `cf81fb0`): `--sample_pow`, `--shrink`, `scripts/shrink_aug.py`. diff 는 `y21_code_vs_y16.patch`. 커밋하지 않음.
- `01_proposal.md`
- 학습 전 검사 통과: `y21_precheck.json` all_ok true (`y21_precheck.py`, `.log`). 첫 실행은 검사 스크립트의 인자 이름 충돌로 멈춰 고친 뒤 다시 돌렸다.
- 그림 `shrink_examples.png` 를 봄 (03 에 적을 것):
  - 대부분 모양이 유지된다.
  - lab0 Edge-Loc 1장 (가장 큰 덩어리 1799칩) 은 원래 웨이퍼 대부분이 불량인 큰 무늬라, 줄인 뒤 큰 덩어리의 위아래가 잘린 모양이 된다.
  - 덩어리가 작아진 Scratch·Edge-Loc 일부 (예: 8칩) 는 눈으로 none 과 구분하기 어렵다.
- 큐 `y21_queue.sh` (문법 확인만, 실행한 적 없음), 판정 `y21_verdict.py` (selftest 통과).

## 끝나지 않은 단계
- Codex 02: 검토가 중간에 끊겼다. `02_codex_critique.md` 와 `ask_plan.log` 는 **0바이트 빈 파일**이다 (지우지 않고 둠). 검토 내용으로 보지 않는다.

## 재개할 때 할 일
1. `python -X utf8 debate/ask_codex.py y21 plan` 으로 02 를 다시 받는다.
2. 03 답변 ("치명" 은 고친 뒤 진행, 못 고치면 학습하지 않음), 04 결정. 코드를 고치면 `y21_precheck.py` 와 `y21_queue.sh` 의 해시를 바꾸고 전체 사전 검사를 다시 돌린다.
3. `bash debate/y21/y21_queue.sh` (18회) → `y21_verdict.py` → 05 → Codex 06 → 07.
- 고정값과 판정 기준은 지시문과 `01_proposal.md` 그대로다.

## 자동 시작 확인
y21 관련 실행 중 프로세스 없음, GPU 사용 없음, Windows 예약 작업 없음, 이 세션의 예약 작업 없음. 큐는 직접 실행해야만 시작된다.
