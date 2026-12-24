## 판정: 해석 타당

고정된 split·val과 인코더 세 쌍에서 **라벨 묶음 1·2는 사전 기준을 모두 충족했다.** Scratch 개선의 양상은 묶음마다 달랐고, 변동의 원인을 특정하기에는 실험 범위가 좁다.

| K4 − S | Best val macro F1 | 61–90 epoch 평균 val macro F1 | Best Scratch F1 |
|---|---:|---:|---:|
| L1, 3쌍 평균 | +0.01815 | +0.01946 | +0.04767 |
| L2, 3쌍 평균 | +0.03526 | +0.04294 | +0.14890 |
| **L1·L2, 6쌍 평균** | **+0.02671** | **+0.03120** | **+0.09828** |
| 사전 합산 기준 | ≥ +0.01000 | ≥ +0.01500 | ≥ +0.05000 |

결과 JSON 18개에서 epoch 1–90, val macro 최고값이 처음 나온 `best_epoch`, 저장된 best val 지표를 확인했다. L1·L2의 여섯 쌍 모두 세 지표가 양수였고, 어느 학습 seed를 하나 빼도 합산 기준을 통과했다. 새 실행 로그 12개에는 지정 인코더 로드와 90 epoch 완료가 기록됐고, 큐 로그의 종료 코드는 모두 0이었다. 현재 인코더 6개의 SHA-256과 캐시에서 재계산한 라벨 인덱스 해시는 manifest와 일치했다. 라벨 묶음은 각각 6,919장이며 val·test 행과의 교집합은 모두 0이었다. [새 결과 JSON](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/label_subset>) · [L0 결과 JSON](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify>) · [큐 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/label_subset_queue.log:1>) · [입력 manifest](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/label_subset/inputs_manifest.json:1>)

## 지적

**R1. [중요] Scratch 개선을 FN 감소 하나로 요약하면 묶음별 차이가 가려진다.** Best 혼동행렬을 재계산하면 L1에서 seed 평균 재현율은 **0.583 → 0.782**, 정밀도는 **0.631 → 0.560**이다. FN은 **49.7 → 26.0**으로 줄었고 FP는 **41.3 → 73.7**로 늘었다. L2에서는 재현율이 **0.588 → 0.737**, 정밀도가 **0.562 → 0.703**으로 함께 올랐고, FN **49.0 → 31.3**, FP **57.0 → 37.0**으로 둘 다 줄었다. 보고서에는 L1에서 재현율 상승이 정밀도 하락을 상쇄했고, L2에서는 두 지표가 함께 개선됐다고 쓰는 편이 정확하다. 이 차이만으로 인코더 표현이 개선됐는지, 판정 기준이 이동했는지는 구분할 수 없다. [L1 혼동행렬 집계 근거](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:23>) · [L2 혼동행렬 집계 근거](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:29>)

**R2. [중요] 묶음 평균의 표준편차는 관측된 변동을 요약한다.** 61–90 epoch macro에서 묶음 평균의 표준편차는 S **0.00914**, K4 **0.00272**로 보고와 일치한다. Scratch에서 K4−S의 L1→L2 변화는 seed별 **+0.0512 / +0.1596 / +0.0929**였다. 묶음 효과의 크기가 seed마다 달랐고, 묶음을 바꿀 때 Scratch를 포함한 모든 클래스의 라벨 예시가 함께 바뀌었다. L0도 후보 선택에 쓰인 묶음이다. “관측한 세 묶음에서 K4의 후반 macro 묶음 평균이 덜 흔들렸다”까지는 타당하다. 어떤 Scratch 48장이 뽑혔는지가 차이의 원인이라는 설명은 추측이다. [묶음·seed별 차이](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:47>) · [표준편차 계산](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/ls_verdict.py:52>)

**R3. [중요] 소수 클래스 경고는 사전 집계 단위에서 통과했고, 개별 하락은 따로 남겨야 한다.** L1·L2 각각과 합산 평균에서 `−0.03` 미만인 클래스는 없었다. 개별 쌍에서는 보고서가 언급한 Near-full **L1 s2 −0.0756**, **L2 s1 −0.0397**, **L2 s2 −0.0395**에 더해 **Random L1 s0 −0.0513**도 있었다. Near-full 합산 차이는 **−0.01375**이고, s0을 제외한 네 쌍에서는 **−0.03215**였다. L2 Near-full은 best에서 **−0.0264**였지만 61–90 epoch 평균에서는 **+0.0360**이었다. Near-full val 15장이라는 표본 크기와 함께 이 수치를 병기하라. 모두 사전 판정 외 관찰이며 통과 판정은 유지된다. [클래스별 차이](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:54>) · [경고 집계 코드](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/ls_verdict.py:46>)

## 이 결과로 말할 수 있는 것과 없는 것

- **말할 수 있는 것.** 실행한 K4 설정의 val 우세는 새 라벨 묶음 L1·L2에서도 재현됐다. Best뿐 아니라 61–90 epoch 평균 macro와 후반 Scratch F1도 새 여섯 쌍에서 모두 높았다. [seed별 val 결과](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:23>)
- **남은 범위.** 동일한 val과 인코더 세 쌍을 재사용했고, S와 K4의 SSL 배치·step이 달랐다. 따라서 새 split·인코더에 대한 일반화, K4 방식 자체의 효과, WaFixMatch 대비 test 목표 달성은 미확인이다. L0 체크포인트의 당시 파일 해시도 남아 있지 않다. [실험 한계](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:87>)

## 다음에 꼭 확인할 것

- 프로젝트 목표를 별도로 보고할 때는 모델·설정·체크포인트 선택 규칙을 먼저 고정하고, WaFixMatch 재현값 기준으로 **test macro F1 0.795 초과**와 **소수 5개 클래스 각각의 하락 폭 0.03 이내**를 확인하라. 이번 집계의 `−0.03` 경고는 S 대비 val 차이다.

파일은 수정하지 않았다. 새 실행의 test 수치는 검토에서 제외했다. 실행 코드상 test 계산은 best 체크포인트 선택 이후에 이루어지고, 저장 로그 12개에서 `test`·`tst`가 포함된 줄은 0개였다. [best 선택 및 평가 순서](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122) · [로그 필터](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/ls_queue.sh:19>)