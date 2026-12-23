# 01. 제안 — k13.10 검증 (학성 SSL 계열 B를 기반으로 삼아도 되는가) — Claude (2026-12-22)

## 배경
- 10차 미팅에서 교수님이 k13.10 (학성, ResNet-18 + 합성 결함 SSL) 위에 쌓아도 된다고 함. 사용자는 쌓기 전에 검증을 원함.
- k13.10 = `origin/feat/hanbandoche:scripts/run_k13_ssl.py --mode synth_hn_scanline_simclr`.
  - 라벨 없는 웨이퍼 10만 장에 코드로 그린 결함 7종 (Clean 25%, Scratch 25%, Loc 12%, Edge-Loc 12%, Center 9%, Donut 9%, Edge-Ring 8%) 을 붙임
  - 맞히는 것: 종류 7분류 + 6×6 위치 + 가벼운 SimCLR (con_weight 0.25)
  - Clean 웨이퍼에는 짧은 점선·점 방해꾼 (hard negative, scanline tick)
  - 미세조정은 ver3 `selfsup.finetune` (90 epoch, 진짜 라벨 6,919장만)
- 합성 Scratch는 SSL 에서만 쓰고 라벨 데이터에는 넣지 않으므로 사용자 규칙 (합성 Scratch 를 라벨 학습 데이터로 쓰지 않음) 과 충돌하지 않음 (사용자 확인 2026-12-22).

## 이미 있는 근거 (학성 브랜치 b5fe8ef 의 결과 파일, 학습 없이 확인)

### V1. 원래 목표 — seed 0 test (best val epoch 86)
seed 0 의 라벨 부분집합은 WaFixMatch 재현과 같음 (`labeled_subset(0.05, 0)`, split_seed 0) → 직접 비교 가능.

| | test F1 | 하한 (WaFixMatch − 0.03) | 여유 |
|---|---|---|---|
| macro | 0.8629 | 0.7950 (재현값) | +0.068 |
| Near-full | 0.8966 | 0.8367 | +0.060 |
| Donut | 0.8073 | 0.8019 | **+0.005** |
| Random | 0.9012 | 0.7174 | +0.184 |
| Scratch | 0.6992 | 0.4346 | +0.265 |
| Loc | 0.7644 | 0.6309 | +0.134 |

- 전부 통과. 단 Donut 여유가 0.005 로 얇고, 다이 수 1200 미만 웨이퍼의 Donut test F1 은 0.667.
- test 는 최종 보고용. 아래 판정에는 쓰지 않음.

### Frozen 표현 (seed 0)
- kNN: val macro 0.760, Scratch 0.296
- linear probe (가중치 없음, 3회): val macro 0.829, test 0.843, val Scratch 0.553
- → 미세조정 없이도 Scratch 를 꽤 구분함. r4d+ReCL-NC 의 kNN Scratch 0 문제와 다름.

### best epoch 편향 (seed 0, ver3 미세조정 90 epoch, val 기준)
| 실행 | best val (epoch) | 61–90 epoch val 평균 ± SD |
|---|---|---|
| ver3 (SimCLR) | 0.8202 (80) | 0.7893 ± 0.0265 |
| k13.4 (합성 + HN) | 0.8547 (73) | **0.8237** ± 0.0201 |
| k13.10 | 0.8542 (86) | 0.8162 ± 0.0251 |
| k13.10a (−SimCLR) | 0.8433 (81) | 0.8195 ± 0.0187 |
| k13.10b (−6×6 위치) | 0.8385 (71) | 0.8112 ± 0.0249 |
| k13.11 (+donut_real) | 0.8555 (26) | 0.8179 ± 0.0285 |

- val 이 epoch 마다 ±0.02~0.03 흔들려서 best 는 후반 평균보다 0.03~0.04 높음.
- SimCLR 대비 이득은 후반 평균으로도 남음 (k13.10 +0.027).
- 그러나 **k13.4 → k13.10 의 추가 요소 (SimCLR, scanline 방해꾼) 의 이득은 후반 평균에서 보이지 않음.** 보고서의 절제 결과 (−SimCLR −1.09%p) 도 후반 평균으로는 반대 (k13.10a 0.8195 > k13.10 0.8162). seed 1개 best 값끼리의 차이는 잡음 범위.

## 질문
1. k13.10 의 SimCLR 대비 이득이 seed 0 에서만이 아니라 seed 1·2 에서도 나오는가?
2. 쌓을 기반으로 k13.10 과 더 단순한 k13.4 중 무엇이 맞는가?
3. 라벨 1% 에서도 Scratch 이득이 유지되는가?
4. 우리 장비에서 seed 0 이 재현되는가?

## 팔 (학성 스크립트 그대로, 값 조정 없음)
| 팔 | 내용 | seed | 새 학습 |
|---|---|---|---|
| S | ver3 SimCLR (대조군) | 0 (있음), 1, 2 | SSL + 미세조정 × 2 (학성 체크포인트를 받으면 미세조정만) |
| K10 | k13.10 | 0 (재현), 1, 2 | SSL + 미세조정 × 3 |
| K4 | k13.4 | 1, 2 (0 은 있음) | SSL + 미세조정 × 2 |
| 1% | S, K10 의 SSL 체크포인트로 `--frac 0.01` 미세조정 | 0, 1, 2 | 미세조정 × 6 |

- 라벨 부분집합 규칙은 학성 방식 (`labeled_subset(frac, seed)`, seed 마다 다른 6,919장) 을 따름. 학성의 SimCLR 3-seed (0.8182) 와 맞추기 위함. WaFixMatch 와 같은 조건은 seed 0 뿐임을 보고에 명시.
- 실행은 `origin/feat/hanbandoche` 를 별도 git worktree 로 꺼내서 함. yeeun 브랜치에 학성 코드를 합치지 않음.

## 판정 (val, 결과 보기 전 고정)
같은 seed 짝으로 차이를 계산.

**질문 1 — K10 − S**
1. best val macro 평균 차 ≥ +0.02
2. 61–90 epoch val 평균 차가 세 seed 모두 > 0
3. Scratch F1 (best) 평균 차 ≥ +0.05
4. Near-full, Donut, Random, Loc 각각 평균 차 ≥ −0.03
- 넷 다 통과 → "k13.10 의 이득은 seed 에 걸쳐 재현됨".

**질문 2 — K10 − K4**
- 61–90 epoch val 평균 차의 seed 평균이 ≥ +0.005 이고 best 평균 차 ≥ 0 이면 K10 을 기반으로.
- 아니면 더 단순한 K4 를 기반으로 추천 (단, 최종 선택은 사용자).

**질문 3 — 1%**
- seed 마다 K10 Scratch F1 − S Scratch F1 ≥ +0.20, 그리고 macro 평균 차 ≥ +0.03.

**질문 4 — 재현**
- K10 seed 0 재실행의 best val 이 0.8542 ± 0.010 안. 61–90 epoch 평균이 0.8162 ± 0.015 안.
- 참고 잡음: 원비율 CE seed 0 재실행 0.008.

## 학습 전 확인
1. **SSL 부분집합 파일.** k13 스크립트는 `<cache>/ver3/ssl_subset_random.npy` 를 seed 와 상관없이 읽고, 없으면 `select_subset(ds, V3["r0"]=0.02, …, args.seed)` 로 **현재 seed** 로 만들어 같은 경로에 저장함. 우리 캐시에는 이 파일이 없음. seed 1 을 먼저 돌리면 seed 1 부분집합이 저장되고 이후 seed 0 도 그걸 씀. → 학성이 쓴 파일 (r0=0.02 인지 0 인지, seed 0 인지) 을 받아 같은 경로에 두고 시작.
2. 학성 Colab 과 우리 장비의 차이: GPU (우리 RTX 3050 4GB), AMP. batch 128 이 메모리에 맞는지 smoke test (`--smoke_test`) 로 확인.
3. 첫 SSL step 의 손실과 합성 결함 비율 (7종 빈도) 이 코드 값과 맞는지.
4. history 에 test macro 가 epoch 마다 찍히지만 선택에는 val 만 쓰는지 다시 확인 (코드상 val 로 best 저장).

## 비용
- 학성 Colab 에서 SSL 1 epoch 66 초 → 50 epoch 약 55 분. 우리 3050 에서는 몇 배 느릴 것 (smoke test 로 측정).
- SSL 이 필요한 실행: S × 2, K10 × 3, K4 × 2 = 7회. 학성 체크포인트 (SimCLR seed 1·2, k13.10 seed 0) 를 받으면 4회로 줄어듦.
- 미세조정만: 1% × 6회.
- GPU 는 한 번에 한 작업. 충전기 연결 확인 후 시작.

## 다음
- 질문 1 통과 → 질문 2 결과대로 K10 또는 K4 를 기반으로 다음 버전 설계.
- 질문 1 실패 → k13 계열 이득은 seed 0 의 운일 가능성. 교수님께 보고하고 기반 재선정.
