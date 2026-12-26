# 07 최종: y16 공통 FT warmup + cosine (warmcos), 5%, val 만

## 결론
- **판정 A: 채택.** 앞으로의 공통 FT 는 warmcos (5 epoch warmup 0.1→1, cosine 으로 0.05 까지, step 단위) 로 한다.
  - A1 K4 61–90 평균 차 +0.025205 / +0.022177 / +0.027833 (평균 +0.025072)
  - A2 K4 best 평균 차 +0.007325
  - A3 K4 best Scratch F1 평균 차 +0.024915 (seed 1 은 −0.046886)
- **판정 B: 만족.** warmcos 에서 K4 − S 61–90 평균 +0.017613 / +0.013304 / +0.017343.
- Codex 결과 검토 (06): "해석 타당". R1 (K4−S 격차 축소는 61–90 평균에 한정, 강건성 해석은 추측), R2 (K4 s1 Scratch 하락은 선택된 체크포인트의 오탐 증가), R3 (const 90 epoch 재실행 없음 → 효과 크기는 이 비교의 관찰값), R4 (test 미계산 근거) 를 05 에 반영했다.

## 관측
- 7개 짝 모두 61–90 평균·ep 90 상승, 후반 SD 감소 (K4 평균 −0.0130, S −0.0178, y14 0.032 → 0.004).
- best 이득은 후반보다 작다 (K4 +0.0073, seed 0·1 은 +0.002 / +0.004).
- S 가 K4 보다 더 많이 올라 61–90 의 K4 − S 격차가 약 0.029 → 0.016. ep 90 격차는 seed 0·1 에서 오히려 벌어짐.
- y14 s0 (참고): warmcos 끼리 K4 s0 대비 61–90 +0.0078, best +0.0073.

## 말할 수 없는 것
- warmup 과 cosine 각각의 기여, 다른 라벨 부분집합에서의 효과 크기, test 목표 달성 여부.
- 기존 const 기준 판정 (y12–y15) 수치와 warmcos 수치를 직접 섞어 비교하는 것.

## 앞으로
- 후속 팔은 같은 warmcos 설정의 K4 와 seed 별로 짝지어 val 에서 판단한다. 선택 모델은 macro 와 함께 Scratch 정밀도·재현율을 보고한다.

## test
- `--no_test` 로 test 추론·집계를 하지 않았다. 기존 const JSON 은 `ft.history`·`ft.val.*` 만 읽었다.

## 산출물 (커밋 안 함)
- `debate/y16/`: 01–07, `y16_precheck.py`/`.json`/`.log`, `y16_queue.sh`, `y16_verdict.py`/`.txt`, `y16_code_vs_cf81fb0.patch`.
- `runs/y16/`: JSON 7개, `ver3ft_*_best.pt`·`_last.pt`·`_valprobs.npz` 각 7개. 로그 `runs/y16_queue.log`, `runs/y16_<arm>_s<seed>.log` 7개.
- worktree `C:/Users/annan/umm_y16` (브랜치 `y16sched`, 커밋 안 된 수정: `eval_ver3_ft.py`, 새 파일 `m6v_ft_only.py`).
