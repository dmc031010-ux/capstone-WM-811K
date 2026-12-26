# 07 최종: y18 = K4 + 웨이퍼 숫자 7개 MLP, warmcos 공통 FT (5%, val 만, SSL 없음)

## 결론
- **미달, K4 warmcos 유지.** 판정 1 미달: 61–90 macro 차 +0.007933 / +0.005006 / −0.001952, 평균 +0.003662 (요구: 세 seed 모두 > 0, 평균 ≥ +0.005). 판정 2 (best 평균 +0.002166), 3 (Scratch +0.020448, Edge-Loc +0.009738), 4 (Near-full −0.008230, Donut −0.001730, Random −0.000038, Loc +0.000957) 는 만족.
- B (불량률·칩 수만) 는 A 미달이라 실행하지 않았다. 덩어리·뚜렷함 정보의 효과는 말하지 않는다.
- 2단계 (사전학습에 뚜렷함을 넣기) 로 갈 근거는 이 사전 기준으로는 부족하다.
- Codex 결과 검토 (06): "해석 타당". R1–R3 를 확인 뒤 05 에 반영했다 (판정 영향 없음).

## 관측
- seed 0, 1: macro·Scratch·Edge-Loc 상승. 두 체크포인트 (best, 마지막 epoch) 에서 none→Scratch, none→Edge-Loc 감소. 웨이퍼 단위로는 바로잡은 것과 새로 틀린 것이 섞여 있다.
- seed 2: macro −0.0020, Scratch 61–90 −0.0068 (best −0.0352, 재현율 0.765 → 0.723), Near-full 61–90 −0.0338 (best −0.0423, val 15장 중 TP 12 → 11).
- Edge-Loc F1 은 61–90·best 모두 세 seed 상승 (seed 0·1 은 정밀도, seed 2 는 재현율 쪽).
- 경보 (val, K4 대비 −0.03 이하, 판정과 별개): Near-full s2, Scratch s2 best.

## 말할 수 없는 것
- 이득이 어느 숫자 열에서 왔는지 (B 미실행). 61–90 전체의 오탐 감소 (체크포인트 두 개만 봄).
- 새 웨이퍼에서의 일반화. 특징을 같은 val 라벨로 골랐다.
- test 목표 달성 여부.

## 실행 기록
- 00:18 A s1 시작 직후 시스템 메모리 부족으로 Claude Code 가 백그라운드 작업을 정리해 멈춤. 사용자 승인 뒤 00:20 A s1 부터 새로 재개 (끊긴 로그는 지우지 않고 새 로그 `_r2`). 그 밖의 중단 없음, 3회 모두 exit 0, 사후 확인 통과.
- 이번 세션에서 PATH 의 `python` 이 바뀌어, Python311 (torch 2.5.1+cu121) 을 명시해 썼다.

## test
- 숫자는 라벨 5%·val 만 계산. FT 는 `--no_test`. test 행을 인덱싱·추론·평가·숫자 계산에 쓰지 않았다 (공용 캐시 로드는 y14–y17 과 같음). 집계는 `ft.history`·`ft.val.all`·`ft.last_val` 만.

## 산출물 (커밋 안 함)
- `debate/y18/`: 01–07, `y18_sig.py`, `y18_precheck.py`/`.json`/`.log`, `y18_cli_smoke.log`, `y18_queue.sh`, `y18_verdict.py`/`.txt`, `y18_verdict_selftest.log`, `y18_code_vs_cf81fb0.patch`.
- `runs/y18/`: 숫자 파일, A JSON 3개, `.pt`·`.npz`. 로그 `runs/y18_queue.log`, `runs/y18_A_s{0,1,2}.log`, `runs/y18_A_s1_r2.log`.
- worktree `C:/Users/annan/umm_y18` (브랜치 `y18sig`, 커밋 안 된 수정).

## 결정
- K4 warmcos 를 유지한다. 추가 실험 없이 멈춘다.
