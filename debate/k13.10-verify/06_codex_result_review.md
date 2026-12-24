## 판정: 과장 — 5%에서 K4를 선택하고 1% Q3를 통과시킨 판정은 맞다. 다만 S와 K4의 SSL 배치와 업데이트 횟수가 달라 성능 차이를 SSL 방식 자체의 효과로 돌리기에는 근거가 부족하다.

## 지적

**R1. [심각도: 중요] FT 배치는 같지만 SSL 배치는 다르다.** S는 `--batch_size`를 생략해 ResNet-18 기본값 **256**을 SSL과 FT에 모두 쓴다. K4와 K10은 SSL **128**, FT **256**이다. 같은 10만 장과 50 epoch에서 S는 **19,500 step**, K4·K10은 **39,050 step**을 수행한다. 이 차이는 Q1과 5% 인코더를 재사용한 Q3의 해석에 모두 남는다. 05의 “k13 계열 SSL 자체”는 “실행한 K4 설정이 실행한 ver3 설정보다 높았다”로 고치는 게 맞다. SSL 방식의 효과를 따로 주장하려면 공통 SSL 배치와 업데이트 횟수에서 비교해야 한다. [S 실행 스크립트](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/k13verify_queue.sh:32>) · [S의 SSL step 계산](C:/Users/annan/umm_hb/wafer/selfsup.py:77) · [K13 배치 기본값](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1362)

**R2. [심각도: 중요] 재개한 K4 seed 0의 SSL 데이터 순서는 복원되지만 합성·증강 난수 상태는 복원되지 않는다.** 로그에서 epoch 23 완료와 24 재개를 확인했다. 코드는 모델·옵티마이저·스케줄러·AMP scaler를 불러오고 NumPy 순열을 건너뛰어 데이터 순서를 맞춘다. PyTorch CPU·CUDA RNG 상태는 저장하지 않으며, 합성 결함은 `torch.multinomial` 등으로 다시 뽑는다. seed 0을 포함한 사전 판정은 유지하고 재개 사실을 결과에 남기면 된다. 참고로 중단이 없었던 seed 1·2에서도 K4−S는 best macro 평균 **+0.0250**, 후반 평균 **+0.0385**, Scratch 평균 **+0.1524**였다. [중단 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0_interrupted.log:24>) · [재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>) · [재개 구현](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:864) · [체크포인트 저장](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1019)

**R3. [심각도: 경미] K10의 Near-full 하한 미달 원인이 seed마다 다르다.** 하한 **0.8589**에 대해 seed 1은 **0.8571**, seed 2는 **0.8000**이다. seed 1은 K4와 똑같이 15장 중 **12장**을 맞혔고 오탐 **1건** 때문에 하한을 밑돌았다. seed 2는 **10장**을 맞혀 미탐이 늘었다. 05의 “2–3장 차이”는 seed 2 설명으로 한정하면 정확하다. K10의 S 대비 Near-full 평균 차는 **−0.02963**으로 평균 기준을 통과했다. 탈락 근거는 두 seed의 개별 하한이다. [WaFixMatch val](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/wafixmatch/metrics.json:48>) · [K10 seed 1 혼동행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed1/k13.10_ssl50_ft30_lab0/metrics.json:105>) · [K10 seed 2 혼동행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed2/k13.10_ssl50_ft30_lab0/metrics.json:105>)

**R4. [심각도: 중요] 1%의 macro 개선은 Scratch에 집중된다.** Q3는 Scratch **+0.4176 / +0.4283 / +0.3271**, best macro 평균 **+0.0337**로 통과했다. 세 seed 모두 Scratch 정탐이 늘었다. Scratch 평균 차 **+0.3910**의 9클래스 macro 기여분은 **+0.0434**이고, 나머지 8개 클래스의 합산 기여분은 **−0.0097**이다. Near-full과 Random은 세 seed 모두 하락했고, seed 2의 best macro 차는 **+0.0030**이었다. 1% 결론에는 Scratch 개선과 이 손실을 함께 적어야 한다. 1%와 5%의 val 표본 수는 같았고, Scratch **119장**, Near-full **15장**을 확인했다. [1% 결과표](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/05_result.md:54>) · [K4 seed 2 원본 val](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.01/seed2/k13.4_ssl50_ft30_lab0_enc5pct/metrics.json:69>) · [S seed 2 원본 val](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.01/seed2/ver3_ssl50_ft30/metrics.json:74>)

**R5. [심각도: 경미] Q4는 로컬 성능 허용 범위 통과로 보고하는 게 정확하다.** K10 seed 0이 로컬에서 SSL 1–50 epoch를 새로 실행했고, best **0.8571**, 후반 **0.8239**로 원본 **0.8542**, **0.8162** 대비 두 허용 범위를 모두 충족했다. 로컬에서 사용한 S의 seed 0 SSL 파일은 확인했다. 학성 원본의 SSL 인덱스와 동일한지는 확인할 수 없었다. [로컬 학습 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K10_s0.log:1>) · [로컬 실행 설정](<C:/Users/annan/OneDrive/바탕 화면/umm/results/k13verify/k13_10_lab0_s0_eval.json:3>) · [학성 원본 val](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.10_ssl50_ft30/metrics.json:69)

**R6. [심각도: 중요] val 기준 선택과 실행 중 test 기록을 구분해야 한다.** 검토한 15개 실행 모두 90 epoch 기록이 있고, 저장된 best epoch와 val macro 최고점이 일치했다. 집계 스크립트도 판정에는 val 필드만 사용한다. 다만 원본 로그에는 FT의 val 최고점 갱신 시 test와 K13의 frozen test가 기록되어 있다. 사람이 어느 시점에 열람했는지는 파일로 확인할 수 없다. 최종 보고에는 “판정에 val만 사용했다”라고 쓰고, test 평가가 실행 중 이미 이루어졌음을 명시하는 게 정확하다. [집계 스크립트](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/verdict.py:12>) · [FT 저장·평가 코드](C:/Users/annan/umm_hb/wafer/engine.py:75) · [K10 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K10_s0.log:53>)

## 이 결과로 말할 수 있는 것과 없는 것

- **고정한 5% 판정에서는 K4가 유일한 통과 후보다.** K4−S는 best macro **+0.0241**, 후반 평균 **+0.0332**, Scratch **+0.1303**이고 seed별 하한도 모두 충족했다. K10은 Q1 탈락으로 Q2 적용 대상에서 제외된다. 참고로 K10−K4의 후반 차 **+0.0009**도 채택 기준 **+0.005**에 못 미쳤다. 이 비교는 두 구성 전체에 대한 결과이며, 약한 SimCLR과 scanline HN 각각의 기여는 분리할 수 없다.
- **1% 결과는 지정된 5% 인코더를 재사용한 FT 비교에 해당한다.** K4 세 로그에서 5% 인코더 재사용을 확인했다. S는 seed마다 현재 1%·5% 인코더와 SSL 인덱스의 SHA-256이 각각 일치했고, 1% 로그에 SSL 학습이 없었다. 세 학습 seed가 같은 라벨 부분집합과 val을 공유하므로 다른 라벨 추출이나 데이터 분할에 대한 검증은 남아 있다.

## 다음에 꼭 확인할 것

1. 07_final에는 **K4 선택, Q3 통과, Q4 허용 범위 통과**를 기록하고, S와 K13의 SSL 배치·step 차이 및 K4 seed 0 재개를 함께 명시한다.
2. 실행 시점의 train/val/test·라벨·SSL 인덱스 해시 대조 기록을 첨부한다. 이번 검토에서는 CLI와 설정, 현재 SSL 파일의 미라벨 여부 및 1% 복사본 일치를 확인했다. 학습 전 해시 대조와 실제 캐시 사전 점검 기록은 확인하지 못했다.
3. K4와 체크포인트를 확정한 뒤, 프로젝트의 최종 기준인 **test macro F1 > 0.795**와 **다섯 소수 클래스 각각의 WaFixMatch 대비 −0.03 하한**을 보고한다. 이번 검토에서는 test 수치를 판정에 사용하지 않았고 파일을 수정하지 않았다.