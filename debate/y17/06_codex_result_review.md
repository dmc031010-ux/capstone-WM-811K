## 판정: 과장 — 사전 기준 1·2·3이 모두 미달해 **y14 종료, K4 유지**는 타당하다. 다만 보조 과제의 학습 여부와 test 미접근 범위는 05의 서술보다 좁다.

K4와 y14의 원본 평가 JSON에서 `ft.history`와 `ft.val.all`을 직접 읽어 다시 집계했다. seed 0은 참고값으로만 확인했으며, 아래 판정에는 seed 1·2만 사용했다. [사전 판정 기준](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/04_decision.md:6>) · [K4 s1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s1_eval.json:302>) · [y14 s1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17/y14_wc_lab0_s1_eval.json:302>) · [K4 s2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s2_eval.json:302>) · [y14 s2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17/y14_wc_lab0_s2_eval.json:302>)

| y14 − K4 | seed 1 | seed 2 | 두 seed 평균 | 판정 |
|---|---:|---:|---:|---|
| 61–90 평균 val macro F1 | −0.013445 | −0.004423 | −0.008934 | 미달 |
| best val macro F1 | −0.017978 | −0.009068 | −0.013523 | 미달 |
| 61–90 평균 Scratch F1, history 4자리 | −0.001247 | −0.015583 | −0.008415 | 미달 |

두 비교쌍 모두 `label_seed=0`, 라벨 6,919장, 90 epoch의 전체 `lr_end` 배열, 저장된 val 인덱스가 일치했다. 큐 로그에는 5개 작업 모두 exit 0으로 기록됐고, 두 y17 SSL 로그에서 50 epoch 완료와 재개 기록 0건을 확인했다. z NPZ의 `idx`는 각 SSL subset과 순서까지 일치했고, `z > 3`은 seed 1에서 22,075건, seed 2에서 21,877건이었다. [큐 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17_queue.log:1>) · [SSL s1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17_ssl_s1.log:101>) · [SSL s2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17_ssl_s2.log:101>)

## 지적

**R1. [심각도: 중요] “test를 읽지도 않았다”는 문구는 실제 파일 로드 범위를 벗어난다.** `--dies ""`는 SSL의 test die 인덱싱을 건너뛰고, FT의 `--no_test`는 test die 인덱싱과 추론·집계를 건너뛴다. 그러나 공용 `WM811K`는 `np.load`로 test 행이 포함된 전체 packed 입력 캐시를 메모리에 올린다. FT와 z 생성도 전체 die·shape 배열을 먼저 읽는다. 확인한 경로에서 test 행을 학습이나 평가에 사용한 근거는 없다. 07에는 “전체 캐시를 로드했고, test 행을 별도로 인덱싱하거나 추론·평가에 사용하지 않았다”로 기록하라. 03이 허용한 라벨 캐시 로드와 분할 구성보다 실제 읽기 범위가 넓다. [03의 허용 범위](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/03_response.md:3>) · [packed 입력 로드](/C:/Users/annan/umm_y14/wafer/data.py:89) · [FT의 die 배열 로드](/C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:52) · [z 생성의 shape 배열 로드](/C:/Users/annan/umm_cleanbg/scripts/clean_bg.py:141) · [FT 평가 분기](/C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)

**R2. [심각도: 중요] SSL 훈련 손실 감소만으로 보조 과제의 일반화나 인코더 표현을 판단할 수 없다.** seed 1은 `0.2077 → 0.1163`, seed 2는 `0.2100 → 0.1146`으로, 훈련 중 합성 불량과 우연 불량을 구분하는 픽셀 BCE가 감소했다. 05가 제시한 것은 훈련 배치 손실이다. 별도 웨이퍼에서의 구분 성능이나 디코더를 제거한 인코더에 그 정보가 남았는지는 확인되지 않았다. “보조 손실은 훈련 중 감소했고, seed 1·2의 FT에서는 K4 대비 이득이 없었다”까지가 근거에 맞는다. [05 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/05_result.md:82>) · [손실 정의](/C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:656) · [s1 SSL 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17_ssl_s1.log:3>) · [s2 SSL 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17_ssl_s2.log:3>)

**R3. [심각도: 중요] seed 0의 우위가 재현되지 않았고, 그 원인은 특정할 수 없다.** 61–90 차이는 탐색에 사용한 seed 0에서 `+0.007820`, 확인용 seed 1·2에서 `−0.013445`, `−0.004423`이었다. seed 0을 판정에서 제외한 것은 타당하다. 다만 이 관측만으로 선택 편향의 크기나 SSL 부분집합·초기화·증강 각각의 영향을 추정할 수 없다. 후반 epoch SD도 한 실행 안에서의 변동이므로 seed 간 불확실성의 근거로 쓰기 어렵다. 07의 결론은 같은 라벨 묶음에서 두 확인 seed가 사전 기준에 미달했다는 데 두면 된다. [05 차이와 판정](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/05_result.md:38>) · [05 해석](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/05_result.md:82>)

**R4. [심각도: 경미] Scratch 오탐 해석은 seed 2에서 뒷받침되며, `none→Edge-Loc` 증가는 best에 한정된다.** seed 2는 best에서 Scratch FP가 `56 → 80`, 그중 `none→Scratch`가 `41 → 64`였다. epoch 90에서도 Scratch TP는 양쪽 모두 90이고 FP는 `53 → 71`이라 오탐 증가가 확인된다. 반면 epoch 90의 `none→Edge-Loc`은 seed 1에서 `140 → 135`, seed 2에서 `104 → 101`로 best와 반대 방향이다. 05의 best 표는 맞으며, 07에서도 이 혼동을 체크포인트에 한정해 서술하라. [K4 s1 epoch 90](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s1_eval.json:1762>) · [y14 s1 epoch 90](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17/y14_wc_lab0_s1_eval.json:1762>) · [K4 s2 epoch 90](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s2_eval.json:1762>) · [y14 s2 epoch 90](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17/y14_wc_lab0_s2_eval.json:1762>)

## 이 결과로 말할 수 있는 것과 없는 것

같은 5% 라벨 묶음과 warmcos FT에서 y14는 두 확인 seed 모두 K4보다 후반 평균과 best macro F1이 낮았다. seed 1의 Near-full best 하락 `−0.0889`는 val 양성 15장 중 TP가 `12 → 10`으로 바뀐 결과다. 소수 클래스 하락을 보고할 때는 이 표본 수도 함께 적는 편이 정확하다. 다른 라벨 묶음에서의 효과, test macro F1 목표 `0.795` 달성 여부, WaFixMatch 대비 소수 클래스별 `−0.03` 허용폭 충족 여부는 이 실험으로 판단할 수 없다. [K4 s1 best 혼동 행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s1_eval.json:41>) · [y14 s1 best 혼동 행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y17/y14_wc_lab0_s1_eval.json:41>)

## 다음에 꼭 확인할 것

07에서 **y14 종료, K4 유지**를 확정하고, test 관련 문구와 보조 과제 해석을 R1·R2의 범위로 고치면 된다. 사전 판정을 확정하는 데 추가 학습은 필요 없다. 검토는 기존 산출물과 코드 읽기로 진행했으며 파일은 수정하지 않았다.