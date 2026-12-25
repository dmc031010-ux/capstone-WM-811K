## 판정: 해석 타당 — 사전에 고정한 기준 1·3 미달을 재현했다. K4를 유지하는 결정에 동의하며, 이 결과의 범위는 seed 0 탐색까지다.

S·K4·y13·y14·y15의 평가 JSON에서 1–90 epoch val 이력을 다시 집계했다. 05의 비교표, 클래스별 F1, 소수 5개 평균, best 혼동 집계가 원본과 일치했다. [K4 평가 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:564>) · [y15 평가 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15/y15_e_lab0_s0_eval.json:564>)

| 사전 기준 | K4 | y15 | 차이 | 판정 |
|---|---:|---:|---:|---|
| 61–90 평균 val macro F1, 차이 ≥ +0.005 | 0.814389 | 0.810249 | −0.004140 | 미달 |
| best val macro F1, 차이 ≥ −0.005 | 0.845000 | 0.846491 | +0.001491 | 만족 |
| 61–90 평균 Scratch F1, 차이 ≥ 0 | 0.576653 | 0.556307 | −0.020347 | 미달 |

SSL 요약과 로그에서 `hide_fail` 활성화, 50 epoch 완료, 마지막 epoch의 `hf_used=40,603`을 확인했다. FT는 지정된 y15 인코더를 읽었고, 평가 JSON에 `label_seed=0`, 라벨 6,919장, 1–90 epoch가 기록돼 있다. 현재 코드 4개 해시도 큐에 고정된 값과 일치했다. 성능 검산에는 val 값만 사용했다. FT 코드는 val로 best를 고른 뒤 test를 자동 집계한다. 파일은 수정하지 않았다. [SSL 요약](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15/y15_hidesynth_lab0_s0_full_eval.json:14>) · [FT 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15_e_s0.log:1>) · [실행 큐](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_queue.sh:14>) · [FT 선택 코드](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122)

## 지적

**R1. [중요] 후반 평균 열세는 61–70 epoch에 집중됐다.** 기존 val 이력을 10 epoch씩 나눠 계산하면 y15−K4의 macro 차이는 **−0.01525 / +0.00117 / +0.00167**, Scratch 차이는 **−0.07892 / +0.01619 / +0.00169**다. 후반 macro 중앙값도 y15 `0.81956`, K4 `0.81868`이다. ep 45·75·90의 `none→Scratch` 265·222·196건은 해당 시점의 오탐을 보여준다. ep 45는 판정 구간 밖이고, 이 로그 표본만으로 61–70 열세의 원인은 확인할 수 없다. 07에는 고정 구간 판정을 유지하면서 어느 구간이 평균 차이를 만들었는지 적으면 된다. [K4 후반 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:1466>) · [y15 후반 이력](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15/y15_e_lab0_s0_eval.json:1466>) · [FT 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15_e_s0.log:4>)

**R2. [중요] 미달 판정은 확정할 수 있지만, y15 구성의 평균 효과는 추정하기 어렵다.** K4 seed 0은 SSL을 ep 24부터 재개했고 y15는 처음부터 학습했다. 기존 K4 seed 0/1/2의 61–90 macro는 `0.81439 / 0.82372 / 0.81765`로, 관측 범위 `0.00933`이 이번 차이의 절댓값 `0.00414`보다 크다. 이 범위는 y15 효과의 불확실성을 직접 추정한 값도 아니다. 결론은 **“seed 0에서 이 설정이 사전 진입 기준을 충족하지 못했다”**까지가 적절하다. [K4 재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>) · [K4 seed 1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:1466>) · [K4 seed 2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json:1466>)

**R3. [중요] 적은 칩 구간의 Scratch 개선은 두 best 체크포인트에서 관측된 결과다.** 1,200칩 미만에서 TP는 `38→45`, FP는 `40→46`, F1은 `0.547→0.592`였다. 1,200칩 이상에서는 TP가 `48→45`, F1이 `0.701→0.672`였다. 전체 Scratch도 best에서는 `+0.0062`, 61–90에서는 `−0.0203`으로 방향이 달랐다. 칩 수별 결과는 ep 67 대 ep 30의 묘사로 남기는 게 맞다. 구간별 집계로는 같은 Scratch 샘플 중 어떤 사례를 새로 맞혔고 어떤 사례를 놓쳤는지 알 수 없어, 저칩 표현이 개선됐다는 해석은 보류한다. [val 구간 분석](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15/y15_val_breakdown.json:37>)

**R4. [중요] 숨김 손실 진단은 측정 조건을 붙여 해석해야 한다.** 가중 숨김 기울기와 합성 기울기의 비율은 step 0·200·400에서 각각 `4.06% / 0.89% / 0.72%`다. ‘1% 안팎’은 뒤 두 측정에 해당하며, 세 값 모두 짧은 진단에서 fp16 autocast 아래 스케일링 없이 측정됐다. grain 변화율 `13.9%` 역시 실제로 칩이 숨겨진 웨이퍼 5,473장의 **회전 전** 측정값이다. 본 학습은 회전·뒤집기 뒤 grain을 추정한다. SSL 상대 NLL `−0.2087→−0.2596`은 학습 중 얻은 값이며, y15 후보와 정답은 합성 주입 뒤 정해진다. y13과의 수치 차이, 기울기 비율, grain 변화율만으로 FT 차이가 어디서 왔는지 판단할 수 없다. 05가 원인을 유보한 데 동의한다. [진단 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y15/y15_diag.json:2>) · [grain 계산](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:209) · [후보·정답 계산](C:/Users/annan/umm_y15/scripts/run_k13_ssl.py:1025) · [SSL 최종 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y15_ssl_s0.log:101>)

## 이 결과로 말할 수 있는 것과 없는 것

- **말할 수 있는 것** — y15는 seed 0에서 best 허용선을 만족했지만, 고정된 후반 macro와 Scratch 기준을 모두 놓쳤다. 승인된 계획에 따라 K4를 유지하고 추가 실험 없이 멈추는 결정이 타당하다.
- **말할 수 없는 것** — 숨김 입력이나 보조 손실 각각의 효과, seed 전반의 성능 저하, 적은 칩 구간의 지속적인 개선, WaFixMatch 대비 test 목표 달성 여부는 이 결과에서 확정할 수 없다. K4+y13 앙상블이 제시한 탐색 동기도 이번 공유 인코더 설정에서만 평가됐다.

## 다음에 꼭 확인할 것

07에는 **고정 판정은 미달**, **후반 열세는 61–70에 집중**, **칩 수별 차이는 서로 다른 best epoch에서 관측**됐다는 점을 함께 남기면 된다. 추후 같은 가설을 다시 검토한다면, SSL 시작·재개 조건을 맞춘 K4와 숨김 입력을 유지한 가중치 0 대조군이 있어야 재현성과 원인을 각각 평가할 수 있다.