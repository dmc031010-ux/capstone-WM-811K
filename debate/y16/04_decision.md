# 04 결정: y16 (공통 FT warmup + cosine), 5%, val 만

사용자 지시 (2026-12-26, Orca 의 Claude 세션이 전달): "사용자가 이 지시문의 실행을 요청했다. 아래 계획 범위 안에서는 단계마다 다시 묻지 않고 진행한다." 치명 지적은 고친 뒤 진행, 판정 기준은 바꾸지 않는다.

## 결정
- 02 에 치명 지적 없음. C1–C5 는 03 대로 (C5 코드 수정, C1 큐 강화, C2–C4 보고 추가). 판정 기준·실행 목록 그대로.
- 사전 검사 `y16_precheck.json` all_ok true.
- test: `--no_test` 로 계산하지 않는다. 기존 const JSON 은 `ft.history`·`ft.val.*` 만 읽는다. 로그 `test`/`tst` 줄 제거.
- 커밋·푸시·삭제·기존 worktree 수정 없음.

## 판정 (고정, 같은 seed 의 기존 const 결과 대비, 반올림 전 값)
- A (K4, 모두 만족 → warmcos 를 공통 FT 로 채택): 1) 61–90 평균 macro 차 세 seed 모두 > 0, 평균 ≥ +0.015  2) best macro 평균 차 ≥ 0  3) best Scratch F1 (혼동행렬로 재계산) 평균 차 ≥ −0.01
- B (warmcos 에서 K4 > S): 61–90 평균 차 세 seed 모두 > 0
- y14 s0: K4 s0 warmcos 와의 차이만, 판정 없음.

## 실행
- `bash debate/y16/y16_queue.sh` → `debate/y16/y16_verdict.py` → 05 → 06 Codex → 07, 멈춤.
