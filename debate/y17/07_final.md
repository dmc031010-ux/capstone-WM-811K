# 07 최종: y17 = y14 (`--die_sep`) seed 1, 2 확인, warmcos 공통 FT (5%, val 만)

## 결론
- **y14 종료, K4 유지.** 사전 기준 1·2·3 이 모두 미달했다 (seed 1·2 만, 같은 seed 의 K4 warmcos 대비):
  1. 61–90 평균 macro 차 −0.013445 / −0.004423, 평균 −0.008934 (요구: 둘 다 > 0, 평균 ≥ +0.005)
  2. best macro 차 평균 −0.013523 (요구 ≥ 0)
  3. history 4자리 Scratch 61–90 차 평균 −0.008415 (요구 ≥ 0)
- seed 0 (탐색, 판정 제외) 의 +0.0078 은 재현되지 않았다. 결론은 "같은 라벨 묶음에서 두 확인 seed 가 사전 기준에 미달" 이다.
- Codex 결과 검토 (06): 판정 "과장". 결론은 타당하다는 평가이고, R1–R4 의 문구 범위를 수치 확인 뒤 05 에 반영했다.

## 관측
- 두 확인 seed 모두 61–90·best·ep 90 이 K4 보다 낮고, 소수 5개 평균 F1 도 낮다 (best s1 0.8166 → 0.7870, s2 0.8128 → 0.7973).
- 큰 하락: seed 1 Near-full best −0.0889 (val 양성 15장 중 TP 12 → 10), seed 2 Scratch best −0.0519 (FP 56 → 80, none→Scratch 41 → 64), seed 2 Donut 61–90 −0.0310.
- none→Edge-Loc 은 best 체크포인트에서 y14 가 많고 (116 → 128, 87 → 99), ep 90 에서는 적다 (140 → 135, 104 → 101). 체크포인트 하나에 한정된 관찰이다.
- SSL: die_sep 손실이 훈련 중 줄었다 (s1 0.2077 → 0.1163, s2 0.2100 → 0.1146, seed 0 마지막 0.1151). z 제외 약 22% 로 세 seed 가 비슷하다.

## 말할 수 없는 것
- 보조 과제가 별도 웨이퍼에서 일반화되는지, 인코더에 그 정보가 남았는지 (훈련 손실만 봄).
- seed 0 과 seed 1·2 가 갈린 원인 (선택 편향, SSL 부분집합, 초기화, 증강).
- 다른 라벨 묶음에서의 효과, test 목표 달성 여부.

## test
- test 행을 따로 인덱싱하거나 추론·평가에 쓰지 않았다. SSL 은 `--ssl_only --dies ""`, FT 는 `--no_test`. 공용 `WM811K` 초기화는 test 행이 포함된 전체 입력 캐시를 메모리에 올리고, FT·z 생성은 전체 die·shape 배열을 읽는다 (06 R1). 집계는 `ft.history`·`ft.val.all`·`last_val` 만.

## 산출물 (커밋 안 함)
- `debate/y17/`: 01–07, `y17_precheck.py`/`.json`/`.log`, `y17_queue.sh`, `y17_verdict.py`/`.txt`.
- `runs/y17/`: SSL JSON 2개, FT JSON 2개, `.pt`·`.npz`. 로그 `runs/y17_queue.log`, `runs/y17_{z,ssl,ft}_s{1,2}.log`.
- 캐시: `z_seed{1,2}_subset.npz`, 인코더 `seed{1,2}/y14_diesep_lab0_e50.pt`.
- 코드 수정 없음 (`umm_y14`, `umm_y16`, `umm_cleanbg` 그대로).

## 결정
- y14 (die_sep) 계열은 여기서 끝낸다. 기준 모델은 K4 + warmcos 공통 FT 다. 추가 실험 없이 멈춘다.
