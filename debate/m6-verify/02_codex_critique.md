## 판정: 수정 후 진행

3개 seed의 대응 비교는 타당하다. 본 학습 전에 FT 경로를 맞추고, Q4에서 HN만 바뀌게 하며, val 전용 실행에서 test 평가를 끄면 계획의 세 질문을 검증할 수 있다.

## 지적

**C1. [심각도: 중요] FT 경로 차이는 Q1·Q2 판정 전에 확인해야 한다**

- 문제. R0-ver3와 S seed 0의 macro F1이 비슷하다는 근거로는 클래스별 F1이나 61–90 epoch 평균까지 동등하다고 볼 수 없다.
- 근거. R0-ver3와 S seed 0의 best val macro는 각각 0.8198과 0.8202였지만, Scratch는 0.5109와 0.5526, Donut은 0.7642와 0.8264, Near-full은 0.9286과 0.8571이었다. 실행 환경과 인코더 파일도 통제되지 않은 비교라 이 차이를 FT 코드에 귀속할 수 없다. 두 FT 경로의 학습 설정은 대체로 일치하지만, `eval_ver3_ft`는 FP16 forward 후 FP32 softmax로 argmax를 계산하고 `selfsup`의 평가 경로는 출력에서 바로 argmax를 취한다. [R0 결과](/C:/Users/annan/umm_m6/results/resnet18_part2_baselines_ver3ft.json:585) · [S seed 0 결과](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/ver3_ssl50_ft30/metrics.json:175>) · [eval 평가 코드](/C:/Users/annan/umm_m6/run_spwnet_bench.py:49) · [selfsup 평가 코드](/C:/Users/annan/umm_m6/wafer/engine.py:43)
- 제안. **K4 seed 0 인코더를 `eval_ver3_ft`로 FT 1회** 돌리는 데 동의한다. 기존 K4 기준점은 best 0.8424, 61–90 평균 0.8119, Scratch 0.6388이다. 같은 인코더·라벨·seed로 세 지표와 나머지 소수 클래스 F1을 비교하라. 이 1회는 Q2의 +0.005 여유를 흔들 만한 차이가 있는지 가려내는 데 쓸 수 있다. Q1에도 같은 확인을 적용하려면 S seed 0을 추가하라. **본 판정에는 S·K4의 기존 인코더 6개를 M6와 같은 경로에서 FT하는 안을 권한다.** 계획서 속도 기준 약 72분이고 SSL 재학습은 필요 없다. 체크포인트 로드 시 누락 키가 `fc.weight`, `fc.bias`뿐이고 예상 밖 키가 없는지도 확인하라. [K4 seed 0 결과](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_lab0/metrics.json:69>) · [인코더 로드](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:58)

**C2. [심각도: 중요] Q4는 현재 HN과 clean view 노이즈의 결합 효과를 측정한다**

- 문제. `--hn_prob 0`으로 HN을 끄면 clean view의 픽셀 변화 방향과 공간 분포도 바뀐다. 확률 범위를 맞춰도 같은 증강이 되지 않는다.
- 근거. M6의 grain 노이즈는 정상 픽셀 `1→2`만 바꾸고 die 크기에 맞춘 격자를 사용한다. `_mild_wafer_noise`는 픽셀 단위로 `1↔2`를 뒤집으므로 원래 불량 픽셀도 지울 수 있다. 또한 `linear_sym`은 두 clean 계열 view에 HN을 독립적으로 샘플링한다. 제안서의 ‘대칭’은 양쪽에 같은 주입 규칙을 적용한다는 뜻으로 명시하는 편이 정확하다. [view 생성](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:931) · [clean view 분기](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:982) · [grain 노이즈](/C:/Users/annan/umm_m6/scripts/run_k13_ssl.py:148) · [mild 노이즈](/C:/Users/annan/umm_m6/scripts/run_wafer_dino_jepa.py:105)
- 제안. `linear_sym`의 두 번째 clean view에 grain 노이즈와 동일한 회전·뒤집기를 유지하고, `hn_prob`는 두 view의 HN 주입만 제어하게 하라. 짧은 배치 검사로 `hn_prob=0`에서 두 HN 주입이 꺼지고 grain 노이즈 경로는 유지되는지 확인하면 된다. **코드를 그대로 쓸 경우 Q4의 결론은 두 증강 정책의 비교로 제한**해야 한다.

**C3. [심각도: 중요] 로그 필터만으로는 val 전용 실행을 충족하지 못한다**

- 문제. 현 명령은 test를 실제로 추론하고 결과 JSON에 저장한다. 검토한 FT 코드에서 best 체크포인트는 val로 결정된다. 문제는 계획 단계에서 test 접근과 결과 노출을 막겠다는 실행 규칙이다.
- 근거. 하이브리드 실행기는 frozen probe를 항상 호출한다. 이 경로는 test 임베딩을 만들고 `Val/Tst`를 한 줄에 출력한다. FT도 best 체크포인트를 불러온 뒤 test를 예측하고 원본·보정 결과를 반환한다. [호출부](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:1537) · [frozen probe](/C:/Users/annan/umm_m6/scripts/run_k13_ssl.py:1103) · [FT 평가](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:139)
- 제안. val 전용 경로에서는 frozen probe를 생략하거나 val만 계산하고, FT의 test 추론·저장 분기를 끄라. 같은 설정으로 1 epoch 시험을 다시 확인하라. `ver3_ft.history`와 best val 혼동행렬이면 계획된 표를 만들 수 있다.

**C4. [심각도: 중요] Q2의 ‘채택’ 기준에 K4 대비 Scratch 보호 조건이 빠져 있다**

- 문제. Q1은 S 대비 Scratch 평균 +0.05를 요구하고, Q2는 K4 대비 macro만 본다. 따라서 현재 채택 규칙은 K4에서 얻은 Scratch 개선을 상당 부분 잃은 후보도 통과시킬 수 있다.
- 근거. 기존 3 seed의 best val Scratch 평균은 S **0.5380**, K4 **0.6683**이다. Q1의 Scratch 통과점 **0.5880**은 K4 평균보다 약 **0.080** 낮다. 또한 Q1의 Near-full 하한 0.8589는 WaFixMatch seed 0 val 0.8889에서 0.03을 뺀 값이며, Colab M6의 best val Near-full **0.8462**는 이 하한 아래다. 로컬 재실행에서도 지켜야 할 채택 조건이라면 그대로 사전 고정할 이유가 있다. [기존 3 seed 결과 집계](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/05_result.md>) · [WaFixMatch val](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/wafixmatch/metrics.json:45>) · [Colab M6 val](/C:/Users/annan/umm_m6/results/d_m6_lin_sym_hn_resnet18_p0.05_s0_eval.json:248)
- 제안. K4를 교체한다는 의미의 채택이라면, 공통 FT 기준에서 Scratch와 나머지 소수 클래스의 허용 손실을 사전에 정하라. 예를 들어 K4 대비 seed 대응 평균 차에 −0.03 하한을 적용할 수 있다. 프로젝트 최종 목표인 test 기준 충족은 이번 연구의 val 판정 이후 별도로 확인해야 한다.

**C5. [심각도: 중요] Q3가 보여주는 것은 M6 설정에서 Twin을 추가한 효과다**

- 문제. Q3가 통과해도 Twin이 Scratch 형태를 학습했다거나 M6와 S·K4 간 격차를 설명한다고 단정할 수 없다. Twin이 비교하는 두 입력에는 합성 결함과 함께 HN 유무 차이도 있다.
- 근거. `--lam_twin 0`은 같은 네 view를 쓰면서 손실에서 Twin 항만 제거하므로 그 설정에서의 추가 효과를 묻는 대조군으로 적절하다. 반면 `--nested_hn`은 `x_plus`의 내용과 유효 Twin 쌍을 함께 바꾼다. [Twin 손실](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:1098) · [nested 분기](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:963)
- 제안. Q3는 계획대로 유지하고, 결론을 **M6에서 Twin 항을 켰을 때의 Scratch 차이**로 한정하라. Twin 효과가 HN에 의존하는지까지 묻는다면 노이즈를 고정한 `noHN+noTwin` 조건이 필요하다. 선택 단계의 nested seed 0은 탐색 결과로 두면 된다.

## 빠진 대조군·검증

- **기존 기준점 확인.** 여섯 `metrics.json`에서 라벨 6,919장, SSL 인덱스 100,000개, FT history 90개를 확인했다. 기존 경로 기준으로 S의 3 seed 평균은 best **0.8231**, 61–90 평균 **0.7850**이고, K4는 각각 **0.8472**, **0.8182**다. K4 seed 0의 SSL은 epoch 24부터 재개했다. 결과 표에 기존 재개 이력도 포함하라. [K4 seed 0 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:1>)
- **입력과 산출물 확인.** 로컬 SSL 인덱스 세 파일은 각각 중복 없는 100,000개였고, 전부 미라벨이며 해당 seed의 `r0=0` 추출을 재계산한 배열과 일치했다. Colab의 실제 인덱스 배열 동일성은 확인하지 못했다. 시험 인코더는 확인했으며, 시험 JSON과 시간·메모리 원본 로그는 확인하지 못했다. 큐 시작 전에는 대상 인코더 옆의 `.ckpt`도 검사하라. 최종 `.pt`가 없어도 `.ckpt`가 있으면 자동 재개한다. [기존 큐의 입력 설정](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/k13verify_queue.sh:20>) · [M6 자동 재개](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:1206)
- **학습량과 판정 단위.** step 외에 원본 웨이퍼 추출 횟수와 인코더 입력 view 수를 같이 적어라. 코드상 M6는 약 **250만 회 추출·998만 view**, S는 **499만 회·998만 view**, K4는 **500만 회·500만 view**다. 이 수치는 입력량을 설명하며 연산량은 별도다. 61–90 평균은 seed마다 한 값으로 집계하고, 대응 차이 세 개를 함께 제시하라. [M6 배치 구성](/C:/Users/annan/umm_m6/scripts/run_hybrid_ssl.py:982) · [S 학습 루프](</C:/Users/annan/OneDrive/바탕 화면/umm/wafer/selfsup.py:68>) · [K4 학습 루프](/C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:839)

## 더 싸거나 더 나은 대안

25시간짜리 큐 전에 **val 전용 경로와 HN 제거 분기를 1 epoch로 확인 → K4·S seed 0의 FT 교차 확인 → 기존 인코더의 공통 FT → M6 단계 1** 순서로 진행하라. 단계 1 뒤에 Q1·Q2를 보고 ablation 착수 여부를 결정하는 기존 중단점은 유지할 만하다.

파일은 수정하지 않았다.