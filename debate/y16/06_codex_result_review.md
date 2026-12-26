## 판정: 해석 타당

사전 기준 A·B를 원본 결과에서 재현했다. 이번 실험은 고정된 라벨 집합에서 warmcos를 공통 FT로 채택할 근거를 제공한다. 가장 일관된 변화는 후반 val 평균 상승과 epoch 간 변동 감소다.

const 7개와 warmcos 7개의 결과 JSON에서 epoch 이력과 best 혼동행렬을 다시 집계했다. 큐 로그의 7회 `exit=0`, 실행 로그의 epoch 90 기록, warmcos 7개의 동일한 val 인덱스 17,295개도 확인했다. [실행 큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16_queue.log:3>) · [K4 s1 실행 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16_K4_s1.log:8>)

| 기준 | seed 0 / 1 / 2 재계산 | 평균 | 판정 |
|---|---|---:|---|
| A1 · K4 후반 macro F1 변화 | +0.025205 / +0.022177 / +0.027833 | +0.025072 | 충족 |
| A2 · K4 best macro F1 변화 | +0.002156 / +0.004306 / +0.015512 | +0.007325 | 충족 |
| A3 · K4 best Scratch F1 변화 | +0.041195 / −0.046886 / +0.080437 | +0.024915 | 충족 |
| B · warmcos 후반 K4−S | +0.017613 / +0.013304 / +0.017343 | +0.016087 | 충족 |

## 지적

**R1. [심각도: 중요] K4−S 격차 축소는 61–90 평균에서 가장 뚜렷하다.** 후반 평균 격차는 세 seed 모두 줄었다. Epoch 90에서는 seed 0이 `+0.0103 → +0.0196`, seed 1이 `+0.0134 → +0.0178`로 오히려 벌어졌고, seed 2는 `+0.0482 → +0.0228`로 줄었다. 따라서 B의 순위 유지 해석에는 동의한다. 05의 ‘고정 lr 흔들림에 대한 강건성 차이’는 **추측**으로 남기고, 격차 축소를 후반 평균에 한정해 쓰는 편이 정확하다. [05 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/05_result.md:86>) · [K4 s0 const 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:564>) · [S s0 warmcos 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/S_wc_lab0_s0_eval.json:302>)

**R2. [심각도: 중요] Scratch 하락은 실제 선택된 체크포인트에서 발생했다.** K4 seed 1의 best 혼동행렬에서 Scratch TP는 `95 → 96`, FN은 `24 → 23`, FP는 `54 → 75`였다. `none→Scratch`가 `38 → 60`으로 늘어 정밀도가 `0.638 → 0.561`로 내려갔다. 반면 같은 seed의 후반 평균 Scratch F1은 `0.6027 → 0.6428`, epoch 90은 `0.6200 → 0.6441`이었다. 05가 A3의 평균 통과와 seed 1 하락을 함께 보고한 것은 적절하다. 선택된 모델을 평가할 때는 macro F1과 함께 Scratch 정밀도·재현율을 유지해 보고할 가치가 있다. [const 혼동행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:37>) · [warmcos 혼동행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s1_eval.json:41>)

**R3. [심각도: 중요] 과거 const 대조군의 재현성은 90 epoch에서 미확인이다.** 각 짝의 인코더 경로, FT seed, label seed, 라벨 수, epoch 수가 일치했다. 사전 검사는 결정적 설정의 56 step에서 손실과 best 가중치가 일치했음을 보여준다. 실제 CLI는 `cudnn.benchmark=True`를 사용하며, 동일 환경의 90 epoch const 재실행 자료는 없다. 일곱 짝 모두에서 후반 평균 상승과 SD 감소가 관찰돼 채택 판단은 타당하다. `+0.0251`은 이 비교에서 관찰한 효과 크기로 보고하는 게 맞다. [사전 검사 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_precheck.json:2>) · [검사 설정](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_precheck.py:62>) · [실행 CLI](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:46)

**R4. [심각도: 경미] 로그의 `test` 줄 0개는 필터링 결과다.** 큐가 저장 전에 `test|tst` 줄을 제거한다. `--no_test`는 실제 큐 명령에 들어 있고, 코드가 test 추론 전에 반환하며, warmcos JSON 7개에 test 지표 필드가 없음을 확인했다. 05의 실행 근거는 이 세 가지로 충분하다. [큐 명령](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_queue.sh:24>) · [추론 전 반환](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)

## 이 결과로 말할 수 있는 것과 없는 것

- **확인된 범위** — label seed 0에서 평가한 일곱 짝 모두 후반 macro F1 평균과 epoch 90 점수가 올랐고, 후반 SD가 감소했다. K4의 평균 이득은 best `+0.0073`, 후반 평균 `+0.0251`이었다. warmcos에서 K4는 세 seed 모두 S보다 후반 평균이 높았다.
- **판단 유보** — warmup과 cosine 각각의 기여, 다른 라벨 부분집합에서의 효과 크기, WaFixMatch 대비 test macro F1 및 소수 클래스 목표 충족 여부는 이 실험에서 확인할 수 없다. y14의 `+0.00782`는 warmcos에서 K4 s0와 비교한 단일 seed 참고값이다.

## 다음에 꼭 확인할 것

후속 팔의 채택 여부는 같은 warmcos 설정의 K4와 seed별로 짝지어 val에서 판단한다. 과거 const 대비 효과 크기 자체가 후속 결정에 중요해지면 동일 CLI·환경의 K4 s0 const 90 epoch 재실행이 우선이다. 이번 A·B 판정은 그대로 유지한다.