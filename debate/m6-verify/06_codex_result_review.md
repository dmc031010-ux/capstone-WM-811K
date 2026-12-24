## 판정: 해석 타당

**M6 미채택과 Q3 통과는 재계산으로 확인했다.** 결론의 “Twin은 필수”와 Near-full·Random 손실 표현은 관측한 설정과 체크포인트 범위로 좁혀야 한다.

| 기준 | val 재계산 | 판정 |
|---|---|---|
| Q1 · M6 − S_e | best macro **+0.00839**, Scratch **+0.1037**. Near-full seed 0·1은 **0.8000·0.8462**, Random 평균 차이는 **−0.03137** | 미충족. best macro, Near-full 하한, Random 평균 기준 탈락 |
| Q2 · M6 − K4_e | best macro **−0.01298**, 61–90 epoch macro **−0.02158**로 두 지표 모두 3 seed에서 열세. Loc **−0.03757** | Q1 탈락으로 채택 판정 대상에서 제외. 참고 계산에서도 세 기준 미충족 |
| Q3 · M6 − M6-noTwin | Scratch **+0.3829 / +0.2273 / +0.3061**, 평균 **+0.30543** | 충족 |
| Q4 · HN 효과 | 승인 범위에 따라 미실행 | 미판정 |

12개 결과 JSON에서 라벨 6,919장, `label_seed=0`, FT history 1–90, best epoch와 val 지표의 일치를 확인했다. 기존 S·K4의 `metrics.json` 6개에서도 참고 macro 값을 확인했다. M6 계열 6개 로그는 SSL epoch 1–50을 모두 기록했고, 기존 K4 seed 0 로그는 epoch 24 재개를 확인했다. [결과 JSON](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify>) · [큐 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_queue.log:20>) · [K4 재개 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>)

## 지적

**R1. [심각도: 중요] “Twin은 필수”는 Q3가 검증한 범위를 넘는다.** 코드와 로그에서 M6와 noTwin의 view 생성 설정은 같고, 조작은 `lam_twin=1 → 0`이다. Scratch 이득은 best 체크포인트에서 평균 **+0.3054**, 61–90 epoch 평균에서도 **+0.2786**이었다. “현재 M6 설정에서 Twin을 켰을 때 val Scratch F1이 3 seed 모두 크게 올랐다”로 결론을 고치면 관측 결과를 정확히 전달한다. HN 의존성과 개선을 일으킨 특징은 이번 비교로 판정할 수 없다. [손실 구현](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:1115) · [M6 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_M6_s0.log:1>) · [noTwin 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_noTwin_s0.log:1>)

**R2. [심각도: 중요] Near-full·Random의 손실은 best 체크포인트에서 관측한 값이다.** Near-full 차이는 **−0.1286 / 0 / +0.0143**으로 평균 손실이 seed 0에 집중된다. Random은 best에서 평균 **−0.0243**이지만 61–90 epoch 평균 차이는 **−0.00007**이다. 또 K4_e 대비 Scratch는 best에서 **+0.0089**지만 61–90 epoch 평균에서는 **−0.0306**이고 세 seed 모두 열세다. 사전 판정은 그대로 두고, 해석에서 best와 후반 평균을 함께 제시하라. [보고서 해석](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/05_result.md:96>) · [M6 history](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/m6_lab0_s0_eval.json:793>) · [noTwin history](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/m6_notwin_lab0_s0_eval.json:793>) · [K4_e history](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:564>)

**R3. [심각도: 중요] 계획에 있던 Scratch 혼동 방향이 결과 표에서 빠졌다.** noTwin에서 M6로 바꾸면 seed 0/1/2에서 `Scratch→none`은 **54/35/43 → 13/5/8**, `Scratch→Loc`은 **31/27/31 → 9/14/8**로 줄었다. `none→Scratch`는 **42/71/58 → 38/82/69**로 seed 1·2에서 늘었다. 이 수치를 추가하면 놓친 Scratch가 어디서 줄었고 어떤 오탐이 늘었는지 확인할 수 있다. [결과 표](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/05_result.md:28>) · [M6 혼동행렬](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/m6_lab0_s0_eval.json:266>) · [noTwin 혼동행렬](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/m6_notwin_lab0_s0_eval.json:266>)

**R4. [심각도: 경미] test 노출은 기록된 실행 규칙 위반이다.** 큐 로그에서 M6 seed 0의 frozen test 한 줄 노출과 필터 수정을 확인했다. 집계 스크립트는 val만 사용하고 FT 체크포인트도 val macro로 선택한다. 사전 기준으로 판정을 재현할 수 있었으며, 노출된 값이 사람의 판단에 쓰였는지는 파일로 확인할 수 없다. 보고서에 남긴 예외 기록을 유지하라. [큐 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_queue.log:20>) · [집계 코드](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/m6v_verdict.py:6>) · [FT 선택 코드](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122)

## 이 결과로 말할 수 있는 것과 없는 것

공통 FT와 고정된 라벨·val 분할에서 **K4 유지 결정은 타당하다.** M6는 S_e 대비 Scratch를 개선했지만 사전 채택 기준에 미달했고, K4_e에 비해 macro가 세 seed 모두 낮았다. Q3는 실행한 M6 설정에서 Twin의 큰 Scratch 이득을 보여준다. HN 효과, 다른 라벨 묶음이나 분할에서의 재현성, 프로젝트의 최종 test 목표 충족 여부는 이번 실험에서 확인되지 않았다.

## 다음에 꼭 확인할 것

- 보고서에 Scratch 혼동 방향과 후반 클래스별 F1을 추가하고, “필수”를 관측한 효과로 고쳐라. 기존 JSON으로 확인할 수 있다.
- K4 최종 보고에서는 val에서 확정한 설정으로 test macro F1 **0.795 초과**와 소수 5개 클래스 각각의 **WaFixMatch 대비 −0.03 하한**을 확인하라.

파일은 수정하지 않았다.