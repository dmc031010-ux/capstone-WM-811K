## 판정: 해석 타당

사전 기준에 따른 **A 미달, K4 warmcos 유지**에 동의한다. A와 K4의 결과 JSON 6개에서 다시 계산한 61–90 epoch macro F1 차이는 seed별 **+0.007933 / +0.005006 / −0.001952**, 평균 **+0.003662**다. 판정 1의 두 조건이 모두 미달이고 판정 2–4는 충족했다. 큐 로그에서도 같은 판정과 B 생략을 확인했다. [재계산 대조용 판정 출력](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/y18_verdict.txt:10>) · [큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y18_queue.log:14>)

## 지적

**R1. [중요] Edge-Loc의 best 정밀도 설명이 seed 2에서 틀렸다.** 05는 세 seed 모두 정밀도가 올랐다고 썼지만, seed 2에서는 **0.765 → 0.758**로 하락했다. TP가 **429 → 441**, FP가 **132 → 141**로 늘었고 재현율은 **0.827 → 0.850**으로 올랐다. 이 seed의 best F1 **+0.0066**은 정밀도 하락을 재현율 상승이 상쇄한 결과다. 마지막 epoch도 같은 방향이다. seed 2의 Edge-Loc 개선은 결함 회수 증가로 설명하라. [05의 해당 문장](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/05_result.md:71>) · [K4 seed 2 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s2_eval.json:35>) · [A seed 2 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y18/A_wc_lab0_s2_eval.json:69>)

**R2. [중요] 오탐 감소 해석은 관측한 체크포인트에 한정해야 한다.** seed 0·1의 best와 마지막 epoch에서 `none→Scratch`와 `none→Edge-Loc`이 모두 줄었다. 저장된 예측을 웨이퍼별로 짝지어 보니 마지막 epoch에서 K4가 Edge-Loc으로 잘못 분류한 none 중 A가 none으로 바로잡은 웨이퍼는 seed 0·1에서 각각 **26장, 27장**이었다. 반대로 K4가 none으로 맞혔으나 A가 Edge-Loc으로 분류한 웨이퍼도 **10장, 16장** 있었다. Scratch seed 0의 마지막 epoch에서는 `none→Scratch`가 6장 줄었지만 전체 FP는 **59 → 58**로 1장 줄었다. 따라서 05의 AUC 해석은 “seed 0·1의 두 체크포인트에서 예상한 방향의 변화가 관측됐다”로 좁히는 게 맞다. 61–90 전체의 오탐 감소나 7개 특징 중 어느 열이 이득을 냈는지는 이 자료로 판단할 수 없다. [05 혼동 표](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/05_result.md:58>) · [epoch별 저장 항목](C:/Users/annan/umm_y18/scripts/eval_ver3_ft.py:184) · [저장된 예측 예시](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y18/ver3ft_resnet18_y18A_wc_lab0_s0_valprobs.npz>)

**R3. [경미] 반올림 표기 두 곳을 바로잡아야 한다.** Random의 61–90 평균 차이 **−0.000038**에는 01에서 정한 “반올림 때문에 방향 불확실” 표시가 빠졌다. 마지막 epoch macro 차이도 원본 값에서 먼저 뺀 뒤 소수 넷째 자리로 반올림하면 **+0.0021 / +0.0009 / −0.0063**, 평균 **−0.0011**이다. 두 수정 모두 판정에는 영향이 없다. [반올림 규칙](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/01_proposal.md:69>) · [05 차이 표](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/05_result.md:27>)

## 이 결과로 말할 수 있는 것과 없는 것

- 같은 val에서 Edge-Loc F1은 best와 61–90 평균 모두 세 seed에서 올랐다. Scratch의 61–90 평균 차이는 **+0.020448**이지만 seed 2에서는 **−0.006757**이고, best에서는 **−0.0352**다. Near-full seed 2의 best **−0.0423**도 확인했다. val 양성 15장 중 TP가 **12 → 11**로 바뀐 결과다. [클래스별 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/y18_verdict.txt:21>)
- A와 K4의 seed별 인코더 경로와 90개 `lr_end` 값이 일치했다. 예측 파일 6개의 val 인덱스도 모두 같았다. 특징 파일은 재계산한 라벨 6,919장과 val 17,295장에 정확히 일치했고, JSON에 기록된 정규화 통계는 라벨 행만으로 재현됐다. 6개 JSON의 `no_test` 설정과 평가 코드의 반환 경로도 확인했다. [A 결과 JSON 예시](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y18/A_wc_lab0_s0_eval.json:8>) · [평가 분기](C:/Users/annan/umm_y18/scripts/eval_ver3_ft.py:225)
- 특징을 고르는 데 같은 val 라벨을 썼으므로 세 seed의 일치는 이 val에서의 학습 변동에 관한 증거다. 새 웨이퍼에서의 일반화, WaFixMatch test 목표 달성, 덩어리·뚜렷함의 개별 효과는 이번 결과로 판단할 수 없다. [특징 선정 근거](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/01_proposal.md:5>) · [B 실행 조건](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y18/04_decision.md:12>)

## 다음에 꼭 확인할 것

07에는 Edge-Loc seed 2의 정밀도 방향과 반올림 표기를 정정하고, 오탐 해석의 범위를 best와 마지막 epoch로 명시하면 된다. 후속 설계를 별도로 열 경우에는 특징 선정에 쓰지 않은 검증 표본을 먼저 고정하고, 같은 재현율에서 none 오탐 건수를 비교해야 한다.

파일 수정과 추가 학습 없이 검토했다.