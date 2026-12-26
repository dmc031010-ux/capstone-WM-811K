## 판정: 수정 후 진행

같은 인코더와 seed로 스케줄을 비교하는 설계에 동의한다. 실행 큐와 실제 실행 조건의 대조군을 확인하고, 안정화와 공통 FT 채택 기준을 구체화한 뒤 진행하는 편이 타당하다.

## 지적

**C1. [심각도: 중요] 사전 검사가 실제 90 epoch 실행 경로를 검증하지 않는다.**

- 문제 — `all_ok`는 결정적 설정에서 함수 단위로 확인한 결과다. 실제 CLI와 과거 const 결과의 재현성까지 보장하지는 않는다.
- 근거 — 저장된 검사 결과에서 56 step 손실과 best 가중치의 최대 차가 모두 0임을 확인했다. 다만 검사 코드는 `benchmark=False`로 함수를 직접 호출하고, 실제 runner는 TF32와 `benchmark=True`를 켠다. 2 epoch warmcos 검사는 5 epoch warmup 안에서 끝난다. 별도의 90 epoch LR 검사는 단순 모델의 optimizer로 식을 확인한다. 원본 스크립트 해시 두 개, 양쪽 HEAD `cf81fb0`, `y16sched` 브랜치, const JSON 7개의 체크포인트 경로 존재는 확인했다. 검토 시점에 `y16_queue.sh`는 찾지 못해 실제 인자와 중단 조건은 확인하지 못했다. [사전 검사 코드](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_precheck.py:48>) · [검사 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_precheck.json:2>) · [실행 CLI](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:46)
- 제안 — 큐에 7개 호출의 작업 디렉터리, `--cache`, `--dies`, 체크포인트, seed, `--no_test --save_extra`와 수정 후 코드 해시를 명시한다. K4 s0 const를 같은 CLI와 환경에서 90 epoch 한 번 재실행해 과거 val 이력과 비교한다. 첫 warmcos 실행은 90 epoch 설정으로 시작해 epoch 5→6의 LR 전환과 GradScaler의 갱신 건너뜀을 확인한다. 현재 스케줄러는 GradScaler가 실제 가중치 갱신을 생략해도 전진하므로, 의도한 단위가 배치 시도인지 실제 갱신인지 기록한다. [FT 루프](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:117)

**C2. [심각도: 중요] 판정 A에 안정화의 직접 지표가 빠져 있다.**

- 문제 — A는 후반 평균, best macro, best Scratch만으로 통과할 수 있다. 후반 SD나 낮은 점수의 빈도가 악화돼도 채택 조건은 충족될 수 있다.
- 근거 — 기존 JSON에서 K4 seed 0/1/2의 61–90 macro SD를 재계산하면 `0.02169 / 0.01911 / 0.01503`이다. seed 0의 epoch 75는 `0.745746`이다. y11b의 후반 평균 `+0.0382`와 평균 SD `0.0290 → 0.0064`도 원본 이력에서 재현된다. y15는 K4와의 차이가 61–70, 71–80, 81–90에서 각각 `−0.01525 / +0.00117 / +0.00167`로, 전체 평균에 기여한 구간이 뚜렷하다. [K4 seed 0 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:1466>) · [y11 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y11/05_result.md:16>) · [y15 결과 검토](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/06_codex_result_review.md:15>)
- 제안 — 안정화 조건으로 같은 seed의 후반 SD 감소를 사전에 명시한다. 10 epoch씩 나눈 평균, 후반 중앙값, epoch 90 점수도 함께 보고한다. 기존 `+0.015` 기준을 유지한다면 후반 평균 개선을 요구하는 별도 채택 조건으로 명시한다.

**C3. [심각도: 중요] K4만으로 채택하면 공통 FT에서 팔별 반응 차이를 놓친다.**

- 문제 — A는 S의 성능 저하를 허용하고, B는 warmcos에서 K4가 근소하게 앞서도 통과한다. 두 조건만으로는 스케줄 변경이 K4와 S의 격차를 얼마나 바꿨는지 알기 어렵다.
- 근거 — const에서 K4−S의 61–90 평균 차는 seed 순서대로 `+0.02553 / +0.03184 / +0.02909`다. B는 이 격차가 거의 사라져도 통과한다. 기존 y11도 세 seed의 짝 비교이므로 관찰 범위는 고정된 라벨 집합과 val에 한정된다. [M6 공통 FT 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/05_result.md:30>) · [y16 판정안](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/01_proposal.md:27>)
- 제안 — seed별 `K4(warmcos−const)`, `S(warmcos−const)`, 두 효과의 차이를 보고한다. B는 세 seed에서 순위가 유지됐는지를 답하는 데 쓰고, 공통 채택에는 S에도 허용 가능한 하락 폭을 정한다.

**C4. [심각도: 중요] Scratch 평균만으로는 소수 클래스 하락을 가릴 수 있다.**

- 문제 — 한 seed의 큰 Scratch 하락이나 다른 소수 클래스의 하락이 있어도 A를 통과할 수 있다. 또 JSON의 클래스별 F1을 그대로 쓰면 계획의 ‘반올림 전’ 판정을 구현할 수 없다.
- 근거 — y11b의 best Scratch 변화는 평균 `+0.0011`이지만 seed 2에서 `−0.013`이었다. 공통 FT의 `compute_metrics`는 클래스별 F1을 소수 넷째 자리로 저장하고 혼동행렬도 함께 저장한다. [y11 seed별 차이](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y11/05_result.md:16>) · [지표 계산](C:/Users/annan/umm_y16/run_spwnet_bench.py:61)
- 제안 — A의 Scratch F1은 양쪽 `ft.val.all.confusion`의 TP·FP·FN으로 다시 계산한다. seed별 Scratch 하락과 소수 5개 클래스의 최악 하락을 보고하고, 공통 채택에 적용할 val 하락 한계를 사전에 정한다. WaFixMatch 대비 `−0.03`은 최종 test 목표이므로 여기서는 const 대비 val 기준을 따로 명시한다.

**C5. [심각도: 경미] `--no_test`의 추론 차단은 확인했고, CLI에는 test 인덱스 접근이 남아 있다.**

- 문제 — `--no_test`가 켜져도 die 메타데이터가 있으면 runner가 `dies_all[ds.test]`를 계산한다.
- 근거 — `no_test` 분기는 test `predict_probs` 호출 전에 반환한다. 반면 CLI는 그보다 앞에서 test die 배열을 만든다. 확인된 접근은 die 메타데이터 인덱싱이며, test 예측이나 성능 집계로 이어지지 않는다. [CLI 메타데이터 준비](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:52) · [FT 반환 분기](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)
- 제안 — 계획의 ‘test를 읽지도 않는다’에 맞춰 `--no_test`일 때 `dies_test=None`으로 둔다. 실제 큐에도 플래그가 포함되는지 확인한다.

## 빠진 대조군·검증

- K4 s0 const 90 epoch 재실행 한 번으로 현재 CLI와 과거 이력의 일치 수준을 확인한다. 실행 기록에 체크포인트와 라벨·val 인덱스의 해시를 남긴다.
- 보고서에서 best는 `ft.val.all`, 마지막 epoch는 `ft.history`의 epoch 90으로 고정한다. 혼동행렬 비교는 양쪽에 자료가 있는 best 기준으로 하고, `none→Scratch`, `none→Edge-Loc`과 함께 `Scratch→none`, `Scratch→Loc`도 집계한다.

## 더 싸거나 더 나은 대안

7회 예산이 고정이라면 판정에 쓰이지 않는 y14 s0 warmcos 한 회를 K4 s0 const 재실행으로 바꾸는 편이 우선이다. K4·S 각 3 seed의 warmcos 비교를 유지하면서 과거 대조군을 재사용할 근거를 얻을 수 있다.