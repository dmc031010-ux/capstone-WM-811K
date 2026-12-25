## 판정: 해석 타당

61–90 epoch 평균 val macro F1이 **+0.003535**로 사전 기준 **+0.005**에 미달했습니다. 나머지 두 기준은 충족했습니다. 3-seed 확인을 시작하지 않고 K4를 유지한다는 결정은 04와 일치합니다.

| 사전 판정 지표 | K4 s0 | y14 s0 | 차이 | 결과 |
|---|---:|---:|---:|---|
| 61–90 평균 val macro F1 | 0.814389 | 0.817924 | +0.003535 | 미달 |
| best val macro F1 | 0.845000 (ep 67) | 0.852167 (ep 89) | +0.007166 | 충족 |
| 61–90 평균 Scratch F1 | 0.576653 | 0.577763 | +0.001110 | 충족 |

두 FT JSON에서 epoch 1–90, `label_seed=0`, 라벨 6,919장, 지정 인코더 경로를 확인했습니다. history의 최고값과 best 평가값도 일치했습니다. SSL 로그에서 `--ssl_only`, 50 epoch 완료, die_sep 손실 0.2083 → 0.1316 → 0.1151을 확인했습니다. [K4 FT JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:1466>), [y14 FT JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_e_lab0_s0_eval.json:1466>), [SSL 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14_ssl_s0.log:2>), [사전 판정 기준](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/04_decision.md:11>)

## 지적

**R1. [심각도: 중요] 고불량률 val 구간의 개선은 배경 강건성과 구분해야 합니다.** 구간을 나눈 96×96 맵 불량률에는 Scratch 자체의 픽셀도 들어갑니다. `≥8%` 구간에서 Scratch TP는 49/73 → 58/73, `none→Scratch`는 28 → 42였습니다. 같은 구간에서 재현율 상승과 오탐 증가가 함께 관찰됐습니다. 또 칩 수와 불량률을 교차 집계하지 않아, 작은 웨이퍼에서 순증한 TP 11개와 고불량률 구간에서 순증한 9개가 얼마나 겹치는지 알 수 없습니다. 구간별 해석은 두 best 체크포인트에서 관찰한 변화로 한정하세요. [구간 정의](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_val_breakdown.py:19>), [구간 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_val_breakdown.json:31>)

**R2. [심각도: 중요] 소수 클래스의 0.05 기준에는 해석상 근거가 없습니다.** Loc의 best val F1은 **0.7599 → 0.7169(−0.0430)**이고, 61–90 평균 차이는 **−0.00455**입니다. 보고서의 “0.05 넘는 하락 없음”에 쓰인 0.05는 04의 판정 기준에 없습니다. 프로젝트의 −0.03 허용 한계는 WaFixMatch 재현값 대비 test 기준이므로 이번 K4 대비 val 결과로 충족 여부를 판단할 수 없습니다. 해당 문장에서는 Loc의 두 차이와 비교 기준을 직접 적는 편이 정확합니다. [클래스별 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_verdict.txt:13>), [보고서](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/05_result.md:69>), [사전 판정 기준](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/04_decision.md:11>)

**R3. [심각도: 중요] bg2의 결론은 시험에 포함된 결함과 배경 범위에서 타당합니다.** Scratch의 noisy 정분류율 0.41 → 0.42와 예측 변화 비율 0.71 → 0.71은 해당 시험에서 배경 의존이 줄었다는 주장을 뒷받침하지 않습니다. 다만 같은 크기의 `none` 배경이 최소 40장 있고 최대 연결 성분이 8픽셀 이상인 원본만 포함하며, 결함마다 각 배경 구간에 두 장씩 씁니다. 코사인 0.74 → 0.76도 각 FT 모델의 특징을 따로 중심화한 뒤 계산한 기술통계입니다. 결론의 범위를 이 표본 및 두 best 체크포인트로 유지하세요. [bg2 표본 구성](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/bg2_y14.py:18>), [특징 지표 계산](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/bg2_y14.py:49>), [bg2 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14_bg2.log:2>)

**R4. [심각도: 경미] ep 75의 동반 하락 원인은 확인되지 않았습니다.** 두 팔 모두 ep 75가 최저였고, y14는 ep 74–76에 0.8087 → 0.6815 → 0.8403으로 움직였습니다. FT 코드는 고정 학습률 AdamW를 쓰며 ep 75에 별도 학습 일정 변경은 없습니다. 공통 배치·증강 순서의 영향은 추측입니다. 보고서에는 동반 하락과 y14의 `none→Scratch` 326건을 확인된 사실로 남기면 됩니다. [FT 루프](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:78), [ep 75 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14_e_s0.log:7>)

## 이 결과로 말할 수 있는 것과 없는 것

- **말할 수 있는 것.** seed 0에서 y14는 사전 진입 기준에 미달했습니다. 선택된 best 체크포인트에서는 작은 웨이퍼의 Scratch 재현율이 38/61 → 49/61로 올랐고, 전체 Scratch의 후반 평균 F1 차이는 +0.001110이었습니다. [val 구간 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_val_breakdown.json:37>), [FT 판정 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_verdict.txt:4>)
- **판단을 보류할 것.** `die_sep` 자체의 효과와 seed 간 재현성은 확인되지 않았습니다. K4는 SSL ep 24에서 재개했고 y14는 처음부터 실행했습니다. 또한 사전 검사에서 원래 불량률 `≥8%`인 SSL 웨이퍼의 직접 BCE 제외율은 칩 1,200개 미만에서 15.4%, 이상에서 51.0%였습니다. 이번 결과가 평가한 것은 이 필터를 포함한 y14 설정입니다. [K4 재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>), [사전 검사 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_precheck.json:135>)

## 다음에 꼭 확인할 것

현 판정에 추가 학습은 필요 없습니다. 보고서에서 Loc의 비교 기준을 명시하고, ep 75의 원인 추정과 확인된 관찰을 구분하면 됩니다. K4 구간 분석의 재계산 macro가 FT JSON과 **0.000123** 차이 나므로, 전체 혼동 행렬은 FT JSON, 구간별 집계는 재추론 결과라는 출처도 표에 남겨두세요. [K4 재추론 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y14/y14_val_breakdown.json:16>)

파일은 수정하지 않았고 test 성능값은 확인하지 않았습니다. FT 코드가 val로 best를 선택한 뒤 test를 계산하는 경로는 확인했습니다. 저장 로그의 `test`·`tst` 0줄은 큐의 필터 적용 후 상태입니다. [FT 평가 코드](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:126), [큐 로그 필터](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_queue.sh:34>)