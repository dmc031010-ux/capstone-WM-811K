## 판정: 수정 후 진행 — 실행 경로를 먼저 고정하고, 숨김 입력의 효과와 보조 손실의 효과를 구분할 대조군을 사전에 정하면 seed 0 탐색으로 진행할 수 있다.

`umm_y15`의 `y15hidesynth` 브랜치가 `b5fe8ef`를 가리키는 것을 확인했다. 두 worktree의 `hidden_fail.py` SHA-256도 일치한다. 기존 사전 검사 기록은 `all_ok=true`이며, 옵션을 끈 5개 배치와 3-step 인코더 비교에서 차이가 0이었다. 아래 검토는 소스와 기존 기록을 읽어 확인했다. 사전 검사를 재실행하거나 파일을 수정하지 않았고, 결과 수치는 val 항목에서만 읽었다. [사전 검사 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_precheck.json:2>)

## 지적

**C1. [심각도: 치명] 제안에 적힌 실행 인자만으로는 y15 산출물을 보장할 수 있다 보기 어렵다.**

- 문제와 근거 — `--hide_fail`을 켜도 기본 인코더와 요약 JSON 이름은 `synth_hn`의 slug를 쓴다. 인코더가 있으면 그대로 재사용하고, 최종 `.pt`가 없어도 `.pt.ckpt`가 있으면 기본적으로 재개한다. SSL 인덱스도 `--ssl_subset`을 생략하면 다른 경로를 찾고, 파일이 없으면 새로 생성한다. 현재 seed 0의 지정 파일은 100,000개 고유 인덱스이고 라벨이 있는 샘플과 겹치는 수는 0이었다. 기본 경로에는 해당 파일이 없었다. [SSL 진입점](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:1474) · [재개 분기](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:901)
- 제안 — y15 큐에 `--cache`, `--dies`, `--ssl_subset`, `--enc_path`, `--out`을 명시하고, 시작 전 인덱스 파일 존재 및 최종 `.pt`·`.pt.ckpt`·출력 JSON 부재를 검사하라. 종료 시 `ssl_stats.epoch == 50`, `hide_fail == true`, `hf_used > 0`과 FT가 실제 읽은 인코더 경로를 확인하라. y14 큐의 산출물 검증과 해시 검사를 재사용할 수 있다. 현재 m6 FT 파일 두 개의 해시는 y14 큐 기록과 일치했다. [y14 큐](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_queue.sh:12>)

**C2. [심각도: 중요] y15와 K4의 차이에는 합성 과제 자체의 변화가 들어간다.**

- 문제와 근거 — 숨긴 픽셀을 1로 바꾼 뒤 실제 불량의 밀도와 형태로 die grain을 다시 추정한다. 그 뒤 늘어난 정상 픽셀 후보를 기준으로 합성 위치 마스크를 만들고, 실제로 뒤집힌 픽셀이 8개 미만이면 분류 정답도 Clean으로 바뀐다. 따라서 y15가 통과해도 효과가 숨김 위치 손실에서 왔는지, 합성 과제의 배경과 정답이 바뀐 데서 왔는지 이 비교로는 식별할 수 없다. [grain 추정](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:105) · [숨김 적용](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:209) · [합성 정답 생성](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:388)
- 제안 — `hide_fail` 입력과 디코더 초기화, 배치·증강 순서를 유지하고 숨김 손실 가중치만 0인 대조군을 사전 지정하라. 계산 예산상 y15 통과 시에만 실행해도 된다. 이 대조군과 비교하기 전에는 결과를 y15 구성 전체의 효과로 해석하라.

**C3. [심각도: 중요] 기존 K4 seed 0과의 비교는 탐색 기준으로 쓸 수 있지만, +0.005가 새 SSL의 효과를 입증하지는 못한다.**

- 문제와 근거 — K4 로그는 epoch 24부터의 재개를 확인해 준다. 로더는 모델·옵티마이저·스케줄러·스케일러를 복원하고 NumPy 배치 순서를 맞추지만, Torch 증강 RNG 상태는 복원하지 않는다. 기존 K4의 61–90 val macro는 seed 0/1/2에서 각각 0.814389 / 0.823722 / 0.817645였다. 또 y14의 K4 대비 차이는 고정 구간에서 +0.003535였고, 양쪽에서 epoch 75만 제외한 민감도 계산에서는 +0.005873이었다. y14의 사전 판정은 그대로 미달이다. [K4 재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>) · [K4 seed 0 val 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:1466>) · [seed 1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:1466>) · [seed 2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json:1466>) · [y14 val 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_e_lab0_s0_eval.json:1676>)
- 제안 — 고정 61–90 판정은 유지하고, 보고에 후반 epoch 곡선과 중앙값을 붙여 소수 epoch의 영향이 보이게 하라. 통과하면 동일한 SSL 시작·재개 조건의 K4와 y15를 seed별로 짝지어 확인하라. 30개 epoch를 독립 반복으로 세지 마라.

**C4. [심각도: 중요] 사전 검사로는 숨김 과제가 일반화되는지, 공유 인코더에서 어느 손실이 우세한지 알 수 없다.**

- 문제와 근거 — 64장 검사는 숨김 손실에 들어가는 고정 샘플을 우선 골라 반복한다. 실제 200배치에서는 전체의 40.58%가 숨김 손실에 들어갔고 숨김 픽셀의 7.84%가 합성·노이즈 이후 값 2가 됐다. 초기 `0.2 × 8.6452`는 손실값의 크기이며, 공유 인코더에 전달되는 기울기의 크기를 알려주지 않는다. 위치 검사도 `tgt = hid & cand` 직후 `tgt ⊆ cand`를 확인하므로 그 항목은 정의상 성립한다. 회전 정합 검사와 옵션 OFF 검사는 별도로 의미가 있다. [검사 구현](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_precheck.py:112>) · [64장 검사](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_precheck.py:180>) · [사전 검사 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_precheck.json:51>) · [실제 손실 계산](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:1016)
- 제안 — 소량의 SSL 미사용 비라벨 데이터에서 숨김 NLL을 균등 후보 및 관측 불량까지의 거리·반경 기준과 비교하라. 공유 인코더의 초·중·후반 배치에서 `∥∇L_synth∥`, `∥0.2∇L_hf∥`와 두 기울기의 코사인도 기록하라. 이번 탐색 중에는 가중치나 통과선을 바꾸지 마라.

**C5. [심각도: 중요] `val 만`이 적용되는 범위를 실행 계획에 명시해야 한다.**

- 문제와 근거 — FT는 val macro로 best 체크포인트를 고른다. 이후 같은 함수가 test 추론과 집계를 수행하고 JSON에 기록한다. 로그 필터는 출력 줄을 제거한다. 확인한 코드에서 test 결과가 체크포인트 선택에 들어가는 경로는 발견하지 않았다. [체크포인트 선택 및 최종 추론](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122) · [반환 필드](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:160) · [JSON 저장](C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:76)
- 제안 — 의도가 **선택·판정·열람을 val로 제한**하는 것이라면 FT가 종료 후 test를 자동 생성한다는 사실을 적어라. **test 추론도 생략**해야 한다면 최종 평가에 val 전용 분기를 두고, 동일 인코더로 기존 FT와 val 이력 및 best epoch가 일치하는지 확인한 뒤 실행하라.

**C6. [심각도: 중요] 현재 통과선은 Scratch 외 소수 클래스의 큰 하락을 허용한다.**

- 문제와 근거 — 프로젝트 목표는 소수 다섯 클래스 각각을 보호한다. y15의 세 기준에는 이 중 Scratch만 들어 있다. 가까운 사례인 y14에서는 best 체크포인트의 Loc F1이 K4 대비 0.0430 하락했고, 61–90 평균 Loc 하락은 0.00455였다. best의 클래스별 악화가 후반 평균에서 작게 보일 수 있다. [y14 클래스별 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/05_result.md:57>)
- 제안 — 세 통과선은 탐색 기준으로 유지하되, 3-seed 진입 판단 전에 다섯 클래스 각각의 best 및 61–90 차이를 검토한다고 정하라. 프로젝트의 WaFixMatch 대비 test 허용폭과 이번 K4 대비 val 차이는 각자의 기준으로 해석하라.

## 빠진 대조군·검증

- **효과 분리** — y15와 숨김 입력 유지·손실 가중치 0을 비교하면 보조 손실의 기여를, 가중치 0과 새로 시작한 K4를 비교하면 바뀐 입력의 기여를 평가할 수 있다.
- **정답 집계** — `MIN_HID=2`는 회전·합성 전의 숨긴 칩 수에 적용된다. 최종 조건은 정답 픽셀 1개 이상이므로, 최종 정답이 원래 칩 하나에만 남은 웨이퍼도 포함될 수 있다. 이 조건을 문서에 명시하고, 살아남은 칩 수와 Scratch TP/FP/FN을 die 수 구간별로 보고하라. [숨긴 칩 집계](C:/Users/annan/umm_y15/scripts/hidden_fail.py:85) · [최종 포함 조건](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:1022)
- **판정값 검산** — K4 JSON의 val 이력에서 계산한 y15 통과 하한은 61–90 macro `0.8193887057979647`, best macro `0.8400002043995914`, 61–90 Scratch `0.5766533333333334`다. 같은 이력으로 y13의 `0.826265 / 0.790782 / 0.4837`과 y14의 기준 1 미달도 확인했다. [K4 val 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:564>) · [y13 val 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_HF_e_lab0_s0_eval.json:564>) · [y14 val 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_e_lab0_s0_eval.json:564>)

## 더 싸거나 더 나은 대안

앙상블은 탐색 동기로 두는 데 동의한다. 같은 val에서 앙상블 `0.857463`과 K4 클래스별 보정 `0.857069`의 차이는 `0.000394`다. 약 117분의 50-epoch SSL을 예약하기 전에 기존 200배치 검사에 **숨기기 전후 grain 변경률, 최종 합성 클래스 변경률, 위치 마스크 변화량**을 추가하면 합성 과제가 얼마나 달라지는지 싼 비용으로 확인할 수 있다. [앙상블 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_ensemble_val.json:32>) · [K4 val 보정](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:154>) · [사전 검사 시간 추정](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_precheck.json:123>)