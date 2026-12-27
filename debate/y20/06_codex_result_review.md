## 판정: 해석 타당

사전 기준 3개를 모두 충족했다. 같은 검증셋에서 라벨 묶음 1·2로 바꿔도, 비교한 세 seed의 warmcos 공통 FT에서 K4의 평균 우위가 유지됐다.

y20·y16의 원본 평가 JSON 18개를 다시 집계했다. 61–90 epoch macro F1 차이(K4−S)는 묶음 1 **+0.019236**, 묶음 2 **+0.018046**, 6쌍 평균 **+0.018641**로 기준 +0.008을 넘었다. Scratch 차이도 각각 **+0.053193**, **+0.098691**이었다. 새 6쌍 모두에서 후반 평균·best·마지막 epoch macro와 Scratch F1이 높았다. 어느 seed를 두 묶음에서 함께 빼도 후반 macro 평균 차이는 +0.018052 이상이었다. [판정표](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:49>), [y20 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y20>), [y16 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16>)

큐 로그와 `.done` 12개에서 정상 종료와 사후 검사 통과를 확인했다. 두 중단 로그에는 첫 epoch 지표가 없었고, 해당 회차는 각각 `_r2`에서 완료됐다. y20의 `lr_end` 90개는 대응하는 y16 실행과 일치했고, 저장된 `val_idx`는 18회에서 모두 같았다. `--no_test` 분기는 test 추론 전에 반환한다. [큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y20_queue.log:8>), [평가 코드](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)

## 지적

R1. **[중요] Random 하락은 사전학습 체크포인트와 FT seed가 묶인 조건에서 반복됐다.** 세 묶음의 seed 0에서 후반 Random 차이 −0.0317, −0.0391, −0.0339를 확인했다. 큐는 동일한 `s`로 사전학습 체크포인트를 고르고 FT seed도 지정한다. FT 코드는 이 seed를 모델 초기화와 샘플러에 사용한다. 따라서 “인코더 seed 0에서 하락했다”는 문구를 “체크포인트와 FT seed를 함께 고정한 seed 0 조건에서 하락이 반복됐다”로 좁히는 편이 정확하다. [결과 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:135>), [큐 실행 인자](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_queue.sh:41>), [FT seed 사용](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:76), [샘플러](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:103)

R2. **[중요] 소수 클래스는 선택한 체크포인트 기준으로도 하락 폭을 읽어야 한다.** 사전 정의한 6쌍 평균 경보가 없다는 판정은 맞다. 다만 best Near-full은 묶음 2 평균 **−0.0370**, 묶음 2·seed 0에서 **−0.0714**였고, best Random은 묶음 1·seed 0에서 **−0.0520**이었다. Near-full 검증 표본은 15장이다. 저장된 예측을 대조하니 묶음 2 best에서 Near-full 판정이 달라진 웨이퍼는 seed별 **2·1·2장**이었다. 본문의 “0~2장” 대신 이 수치를 쓰고, 논문용 요약에도 묶음 2의 best Near-full 하락을 함께 제시하는 편이 정확하다. [경보표와 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:121>), [묶음 2·seed 0 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y20/K4_wc_lab2_s0_eval.json>)

R3. **[경미] Edge-Loc 오탐과 F1을 같은 시점에서 비교하면 해석이 더 명확하다.** none→Edge-Loc 오탐 증가는 epoch 90의 6쌍 모두에서 확인됐다. 본문이 인용한 Edge-Loc F1 차이 −0.0188·−0.0101은 61–90 평균이다. epoch 90 혼동행렬에서 직접 계산하면 묶음 1 **−0.0273**, 묶음 2 **−0.0045**였고, 묶음 2·seed 0은 오탐이 67→105로 늘면서도 F1이 0.8004→0.8014로 소폭 올랐다. 오탐 증가와 F1 하락은 묶음 평균에서 함께 관찰됐다고 쓰면 충분하다. [Edge-Loc 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:149>), [S 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y20/S_wc_lab2_s0_eval.json>), [K4 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y20/K4_wc_lab2_s0_eval.json>)

## 이 결과로 말할 수 있는 것과 없는 것

- **말할 수 있는 것** — seed를 짝지은 두 사전학습 조건에 동일한 warmcos FT를 적용했을 때, 두 라벨 묶음 모두에서 K4의 평균 val macro F1이 높았다. 후반 macro 이득은 주로 Donut과 Scratch에서 왔고 Loc도 기여했다. Scratch 재현율은 best와 마지막 epoch의 6쌍 모두에서 높았다. [클래스별 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:105>), [Scratch 혼동행렬 요약](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:137>)
- **판단이 보류되는 것** — 새 웨이퍼에서의 성능, WaFixMatch 대비 test 목표 충족 여부, 합성 Scratch hard negative의 단독 효과다. 검증셋과 인코더를 재사용했고, 라벨 인덱스를 재계산한 결과 묶음 1·2도 6,919장 중 340장을 공유했다. S와 K4의 사전학습 배치 크기와 업데이트 횟수도 다르다. 고정 lr 결과와의 차이는 기술 비교로 해석하는 것이 타당하다. [라벨 추출 코드](C:/Users/annan/umm_y16/wafer/data.py:109), [실험 한계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/05_result.md:155>)

## 다음에 꼭 확인할 것

이번 판정을 확정하는 데 추가 학습은 필요 없다. Random 하락을 인코더에 귀속할 필요가 생기면, 동일 라벨 묶음에서 체크포인트 seed와 FT seed를 교차한 비교가 필요하다. 프로젝트 목표를 판정하는 별도 단계에서는 val로 모델과 평가 규칙을 먼저 고정한 뒤, 같은 test 분할에서 WaFixMatch 재현값 대비 macro F1과 소수 5개 클래스의 F1을 확인해야 한다.

검토는 읽기 전용으로 수행했다.