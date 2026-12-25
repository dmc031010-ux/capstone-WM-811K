## 판정: 해석 타당 — y12는 seed 0에서 사전 진행 기준에 미달했다. 다만 검증 혼동 행렬만으로 인코더 표현이 none 쪽으로 이동했다고 판단하기는 어렵다.

판정용 JSON 두 개의 `ft.history` 1–90과 `ft.val.all`을 직접 재집계했다. 두 실행 모두 epoch 67이 최고였고, 로그에서 동일한 공통 FT 설정과 각 인코더 경로를 확인했다. 두 JSON의 `n_labeled`는 6,919, `label_seed`는 0이다. [K4 판정용 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:20>) · [y12 판정용 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg/KB_e_lab0_s0_eval.json:20>) · [K4 FT 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_K4_e_s0.log:2>) · [y12 FT 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg_KB_e_s0.log:2>)

| 사전 기준 | K4 | y12 | 차이 | 판정 |
|---|---:|---:|---:|---|
| 61–90 평균 val macro ≥ +0.005 | 0.814389 | 0.807777 | −0.006611 | 미달 |
| 최고 val macro ≥ −0.005 | 0.845000 | 0.841575 | −0.003425 | 통과 |
| 61–90 평균 Scratch F1 ≥ −0.02 | 0.576653 | 0.569630 | −0.007023 | 통과 |

후반 macro 차이가 음수라 `[0, +0.005)` 재실행 문의 조건에도 해당하지 않는다. **K4를 유지하고 y12를 3 seed 확인으로 넘기지 않는 결정에 동의한다.** 다섯 소수 클래스 중 보고 기준인 0.05 초과 하락은 없었고, 가장 큰 하락은 Loc의 후반 평균 −0.03168이었다. [사전 결정](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/04_decision.md:11>)

## 지적

**R1. [중요] 혼동 행렬은 예측 변화까지 뒷받침한다.** 최고 체크포인트에서 Edge-Loc 예측은 615→471건, none 예측은 14,602→14,790건이었다. Edge-Loc 정밀도는 72.7→83.2%, 재현율은 86.1→75.5%였다. 보고된 `none→Edge-Loc` 116→42와 `Edge-Loc→none` 44→81도 맞다. 본문은 “epoch 67에서 Edge-Loc 예측이 줄고 정밀도는 오르며 재현율은 떨어졌다”까지 쓰는 편이 정확하다. Scratch도 최고점에서 재현율은 72.3→73.9%로 올랐고 정밀도는 54.8→51.5%로 내렸다. Loc·Center의 F1 하락을 포함해 인코더 표현의 변화는 별도 가설로 남겨라. [K4 혼동 행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:37>) · [y12 혼동 행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg/KB_e_lab0_s0_eval.json:37>)

**R2. [중요] 라벨 train의 적격률은 SSL 배경의 실제 오염률을 추정해 주지 않는다.** 라벨 train의 적격 27,477장 중 결함 라벨은 16,907장(61.5%)이고, Edge-Loc 적격률 89.7%도 재현된다. 이 수치는 라벨 train에서 적격 규칙이 결함 클래스에 많이 반응한다는 근거다. 실제 미라벨 SSL 배경의 결함 비율과 군집 제거의 효과는 확인되지 않았다. 또 사전검사에서 입력을 섞은 뒤 합성 RNG가 어긋났고, 적격 웨이퍼의 최종 `Clean` 비율은 25.66→25.59%였다. 05에는 합성 과정도 바뀌었다는 점을 기전 해석에 함께 명시하라. [사전검사 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/cb_check2.json:2>)

**R3. [중요] 사전 문턱 미달의 크기와 효과 추정의 불확실성을 구분해야 한다.** 관측값은 진행 문턱에 0.01161 못 미쳤다. 그러나 K4 seed 0은 epoch 24에서 재개했고, 체크포인트에는 Torch RNG 상태가 저장되지 않는다. K4 세 seed의 후반 평균 범위 0.814389–0.823722는 참고값으로, y12 효과나 K4 재개의 영향을 추정할 수 있는 오차 범위는 아니다. “문턱 근처 실패가 아니다”는 문장을 사전 진행 기준에 한정하라. [K4 재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>) · [체크포인트 저장 코드](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:1029) · [K4 seed 1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:1466>) · [K4 seed 2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json:1466>)

**R4. [경미] 기존 경로 FT는 총 90 epoch였다.** `--ft_epochs 30`은 라운드당 설정이다. 기존 경로 `metrics.json`과 SSL 실행 로그 모두 세 번째 라운드의 epoch 90까지 기록한다. 재현을 위해 05의 “30 epoch 기존 경로 FT”를 “30 epoch × 3라운드”로 고치면 된다. 판정용 수치는 별도 공통 FT에서 가져왔으므로 판정은 그대로다. [기존 FT 코드](C:/Users/annan/umm_cleanbg/wafer/selfsup.py:419) · [기존 FT metrics.json](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_cleanbg_lab0/metrics.json:1246>) · [실행 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg_KB_ssl_s0.log:136>)

## 이 결과로 말할 수 있는 것과 없는 것

- y12는 적격 22,024장을 대상으로 SSL 50 epoch를 완료했다. 누적 처리 4,998,400건 중 1,100,855건(22.02%)이 섞였고, 지정된 K4와의 seed 0 검증 비교에서 사전 진행 기준에 미달했다. [SSL 실행 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg_KB_ssl_s0.log:2>) · [SSL 결과 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg/k13_4_cleanbg_lab0_s0_full_eval.json:20>)
- y12의 평균적인 유해성, Clean 배경 오염 가설의 기각, 인코더의 군집 표현 약화는 이 비교에서 판단할 수 없다. 프로젝트의 test 목표와 소수 클래스 보호 기준도 평가 범위 밖이다. test 수치는 집계에 사용하지 않았으며 파일은 읽기 전용으로 검토했다.

## 다음에 꼭 확인할 것

이번 판정에 추가 실행은 필요 없다. y12를 다시 검토할 경우에는 재개 조건을 맞춘 KB OFF/ON 대조가 우선이다. 인코더 표현 가설까지 검증하려면 동일한 val 표본에서 두 frozen 인코더의 클래스 구분력을 비교하고, 합성 과정의 영향은 grain과 합성 타깃을 통제한 대조로 확인하라.