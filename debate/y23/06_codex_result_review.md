## 판정: 해석 타당

고정 기준상 **‘유지됨’**이 맞다. 동일한 `warmcos`, `power 0.5` 조건에서 61–90 epoch macro F1의 KA−SA 차이는 **+0.020162**였고, 9쌍 모두 양수였다. 묶음별 macro 차이 **+0.026246 / +0.010174 / +0.024066**, Scratch F1 차이 **+0.112821 / +0.056316 / +0.122404**로 세 조건을 모두 충족했다. [SA 평가 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y23/SA_lab0_s0_eval.json:1268>) · [KA 평가 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y21/A_lab0_s0_eval.json:1268>) · [전체 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:24>)

네 조합의 평가 JSON 36개와 저장 확률 36개를 직접 읽었다. 모두 `split_seed=0`의 val 17,295장과 일치했고, 저장 확률로 복원한 best·마지막 epoch 혼동행렬도 JSON과 일치했다. SA와 KA의 완료 로그에서 파인튜닝 조건과 90 epoch 학습률 기록이 쌍별로 일치했다. 재시도한 두 쌍을 빼도 macro 차이는 **+0.021265**, 7/7 양수였다. [실행 큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y23_queue.log:3>) · [SA 재시도 완료 기록](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y23/SA_lab0_s1.done>) · [KA 실행 큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y21_queue.log:26>)

## 지적

**R1. [중요] 결함 놓침에 대한 결론은 마지막 epoch의 기본 판정에 한정해야 한다.** 기본 argmax에서 `power 0.5`는 `결함→none`을 S에서 **153.1→214.7장**, K4에서 **125.4→190.6장**으로 늘렸다. 저장 확률의 결함 점수와 none 점수 차이를 써서 각 쌍의 오탐 수를 SA 수준으로 맞추면, 결함 재현율은 S→SA **0.9151→0.9158**, K4→KA **0.9180→0.9195**였다. 따라서 05의 일반 문장은 “이 val의 마지막 epoch에서 기본 argmax를 적용했을 때 놓침이 늘었다”로 좁히는 게 정확하다. 같은 오탐 수 비교는 공유 val에서 수행한 사후 진단이다. [05 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/05_result.md:134>) · [오류 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:91>)

**R2. [경미] SimCLR의 ‘9/9 상승’은 부호 집계로 읽어야 한다.** 61–90 macro의 평균 상승 **+0.009718**은 재현됐다. 다만 한 쌍의 상승은 **+0.000007**이고, 묶음별 평균도 **+0.003503 / +0.021370 / +0.004282**로 편차가 크다. 마지막 epoch에서 재학습과 로짓 보정의 평균 차이는 **+0.000170**이지만, 쌍별 차이는 **−0.009855~+0.011388**, 재학습 우위는 **5/9**였다. 평균이 비슷하다는 해석은 타당하며, 행별 편차도 함께 적으면 두 방법의 성능을 동등하게 읽는 일을 피할 수 있다. [power별 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:71>) · [로짓 보정식](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y21/y21_verdict.py:62>)

**R3. [경미] Scratch 판정에 사용한 클래스 F1은 저장 전에 이미 반올림됐다.** macro는 저장된 전체 정밀도로 재집계했다. 클래스 F1은 epoch마다 소수 넷째 자리로 반올림된 뒤 저장되므로, 표의 ‘반올림 전 값’은 **저장값을 집계한 뒤 표시용으로 반올림하기 전**이라는 뜻으로 명시하면 정확하다. 현재 판정과 경보는 이 정밀도 차이의 영향을 받지 않는다. [F1 저장 코드](C:/Users/annan/umm_y21/wafer/engine.py:61) · [y23 집계 코드](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.py:29>)

## 이 결과로 말할 수 있는 것과 없는 것

- **이 공유 val과 체크포인트에서는 샘플링 조건을 맞춰도 K4의 우위가 유지됐다.** Scratch와 Donut이 macro 차이의 약 **92%**를 설명한다. 마지막 epoch에서 Scratch 오검출 수를 쌍별로 SA 수준에 맞춘 사후 비교에서도 재현율은 **SA 0.577, KA 0.723**으로 KA가 9쌍 모두 높았다. 크기별 표도 재현됐으며, 측정 가능한 Scratch 114장에서는 세 구간 모두 KA가 높았다. [클래스별 차이](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:34>) · [크기별 재현율](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:103>)
- **‘경보 없음’은 소수 클래스의 9쌍 평균 기준에 해당한다.** 개별 쌍에서는 Near-full **−0.0630**, Random **−0.0347**이 확인됐다. 9쌍은 val, 라벨 묶음, 인코더를 공유하고 두 사전학습의 배치와 스텝 수도 다르다. 따라서 K4 손실 설계의 단독 효과, 새 seed에서의 재현성, WaFixMatch 대비 test 목표 달성은 이 결과로 판단할 수 없다. [소수 클래스 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/y23_verdict.txt:31>) · [실험 한계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y23/05_result.md:185>)

## 다음에 꼭 확인할 것

07에는 **‘유지됨’**, **‘9쌍 평균 경보 없음’**, **‘마지막 epoch 기본 argmax에서 결함 놓침 증가’**를 함께 남기면 된다. y23 판정에 추가 학습은 필요 없다. 검토는 읽기 전용으로 수행했고, 파일을 수정하지 않았다.