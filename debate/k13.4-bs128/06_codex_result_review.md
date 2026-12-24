## 판정: 해석 타당

사전 기준 1·3·4의 미충족을 원본에서 확인했다. **5% 후보는 K4_256 유지**가 타당하다. Near-full 하한 위반의 원인 설명은 seed별로 정정해야 한다.

## 지적

**R1. [경미] Near-full 하한 위반의 원인이 seed마다 다르다.** 05의 “FP 1장 차이, TP 12는 같음”은 seed 0에 해당한다. 혼동행렬에서 seed 0은 `(TP/FP/FN) 12/0/3 → 12/1/3`으로 오탐이 1장 늘었고, seed 2는 `13/1/2 → 12/1/3`으로 실제 Near-full 15장 중 정탐이 1장 줄었다. 두 seed 모두 F1 `0.8571`로 하한 `0.8589`에 미달한다. 판정은 그대로 두고 원인을 seed별로 고쳐 쓰면 된다. [05 결과 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.4-bs128/05_result.md:32>) · [seed 0 배치 256](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_lab0/metrics.json:105>) · [seed 0 배치 128](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_lab0_bs128/metrics.json:105>) · [seed 2 배치 256](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed2/k13.4_ssl50_ft30_lab0/metrics.json:105>) · [seed 2 배치 128](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed2/k13.4_ssl50_ft30_lab0_bs128/metrics.json:105>)

**R2. [경미] 학성 seed 0의 후반 이득은 이번 조건에서 재현되지 않았고, 차이의 원인은 확인되지 않았다.** 학성 쌍의 61–90 epoch 평균 차는 `+0.01496`, 이번 seed 0은 `−0.00080`이다. 학성 평가 JSON 두 개에는 인코더와 SSL 인덱스 경로가 없어 실행 간 입력 동일성을 확인할 수 없다. 05의 결론은 후반 지표에 한정하는 게 정확하다. 이번 seed 0에서도 best val은 `+0.00947` 올랐다. [학성 배치 128](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30/metrics.json:68) · [학성 배치 256](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_bs256/metrics.json:68) · [학성 128 평가 JSON](C:/Users/annan/umm_hb/results/k13_4_synth_hn_eval.json:1) · [학성 256 평가 JSON](C:/Users/annan/umm_hb/results/k13_4_synth_hn_bs256_eval.json:1)

## 이 결과로 말할 수 있는 것과 없는 것

6개 `metrics.json`에서 epoch 1–90이 순서대로 기록됐고, 저장된 best epoch와 val macro F1이 이력의 최고점과 일치했다. seed별 128·256 평가 JSON의 인코더·SSL 인덱스 경로와 `label_seed=0`이 일치했고, 저장된 FT 인자의 차이는 `batch_size`뿐이었다. 128 큐는 1% 비교 종료 뒤 시작해 세 seed 모두 `exit=0`을 기록했다. FT epoch 시간 합도 보고대로 128은 **8.3–8.8분**, 256은 **11.7–12.1분**이었다. 체크포인트와 인덱스의 실행 당시 해시는 확인하지 못했다. [128 큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_bs128_queue.log:1>) · [1% 완료 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_1pct_queue.log:13>)

| 사전 기준 | 원본 재계산 | 판정 |
|---|---|---|
| 1. 61–90 epoch val macro F1 | seed별 `−0.00080 / −0.00462 / −0.00773`, 평균 `−0.00438` | 미충족 |
| 2. best val macro F1 | 평균 차 `+0.00082` | 충족 |
| 3. best epoch Scratch F1 | 평균 차 `+0.02343`, seed 2 `−0.04060` | 미충족 |
| 4. 클래스별 하한 | Near-full seed 0·2 `0.8571 < 0.8589`, Random seed 0 `0.7867 < 0.7987` | 미충족 |

이 고정 val split과 세 학습 seed에서는 배치 128의 후반 평균이 모두 낮았다. 채택 기준을 적용하기에는 충분하다. 다른 split에서의 우열, 배치 크기와 갱신 횟수 각각의 효과, 프로젝트의 test 목표 달성 여부는 여기서 판단할 수 없다.

## 다음에 꼭 확인할 것

최종 test 보고 전에 **K4_256의 seed 0·1·2와 val로 고른 `best.pt`의 epoch 86·53·84**를 기록해 고정한다. 그 뒤 test macro F1 `0.795` 초과 여부와 다섯 소수 클래스 각각의 WaFixMatch 재현값 대비 `−0.03` 기준을 확인한다. 이번 검토에는 val 지표와 실행 기록만 사용했고 파일은 수정하지 않았다.