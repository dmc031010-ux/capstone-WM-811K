# 01 계획: k13.4 + fine-tune 배치 128 검증 (Claude)

## 배경
- k13.10-verify (05_result.md) 에서 5% 후보는 **K4 = k13.4, FT 배치 256** 으로 정해짐 (3 seed, val 만).
- 그 검증은 비교를 공정하게 하려고 모든 팔의 FT 배치를 256 으로 통일했음 (Codex C1).
- 그런데 학성 seed 0 결과에서 k13.4 는 FT 배치 128 일 때 더 좋았음. 차이는 배치 하나만 다름 (lr 0.01, mu 4, 라벨 6,919장, seed 0 동일):

| 실행 (seed 0, val) | FT 배치 | best val | best epoch | 61–90 평균 | Scratch | Near-full | Donut |
|---|---|---|---|---|---|---|---|
| 학성 k13.4 | 128 | 0.8547 | 73 | 0.8237 | 0.658 | 0.889 | 0.908 |
| 학성 k13.4_bs256 | 256 | 0.8395 | 58 | 0.8087 | 0.647 | 0.846 | 0.867 |
| 우리 K4 s0 | 256 | 0.8424 | 86 | 0.8119 | 0.639 | 0.889 | 0.870 |

- 우리 K4 s0 (256) 은 학성 256 과 비슷함 (best +0.003, late +0.003) → 256 쪽 재현은 맞음. 128 의 +0.012~0.015 가 seed 하나 잡음인지 진짜인지를 확인하려는 것.
- 이 설정은 결과를 보고 고른 것이므로, 기준을 먼저 정하고 3 seed 로 확인한다.
- **반대 증거 (추가)**: 같은 계열 k13.1 은 학성 seed 0 에서 배치 효과가 없음 — 128: best 0.8432 / late 0.8136, 256: best 0.8440 / late 0.8152 (`origin/feat/hanbandoche:runs/resnet18/p0.05/seed0/k13.1_ssl50_ft30{,_bs256}/metrics.json`). 따라서 k13.4 의 +0.015 는 seed 잡음일 사전 가능성이 높다고 보고, 기준을 느슨하게 하지 않는다.

## 원리 (가설)
- 라벨 6,919장에서 배치 128 은 epoch 당 갱신 횟수가 2배 (약 55 vs 28 step) 이고, 갱신 하나의 기울기 잡음이 더 큼.
- lr 을 그대로 (0.01) 두므로 "작은 배치" 와 "갱신 횟수 2배" 가 섞여 있음. 이번 실험은 둘을 분리하지 않고 **학성 설정 (128, lr 0.01) 을 그대로 재현할지** 만 판정함. 원인 분리는 범위 밖.
- mu 4 는 비율이므로 비라벨 pseudo-label 배치도 함께 절반이 됨.

## 실험 설계
- 팔 하나만 새로 돌림: **K4_128** = 기존 K4 의 5% SSL 인코더 (`<cache>/ver3/runs/resnet18/p0.05/seedN/k13_4_lab0_e50.pt`) 재사용 + FT 배치 128. SSL 은 다시 돌리지 않음.
- 비교 대상: 이미 끝난 **K4_256** (seed 0/1/2, `runs/resnet18/p0.05/seedN/k13.4_ssl50_ft30_lab0`).
- 같은 인코더를 쓰므로 seed 별 짝 비교 (FT 배치 외에는 전부 동일).
- 라벨 = `labeled_subset(0.05, 0)` 고정, 학습 seed 0/1/2, SSL 인덱스 = 각 seed 의 `ssl_subset_random.npy` (K4_256 과 같은 파일).
- 명령 (seed N):
  ```
  python -u scripts/run_k13_ssl.py --mode synth_hn --frac 0.05 --seed N --label_seed 0 \
    --ssl_subset <cache>/ver3/runs/resnet18/p0.05/seedN/ssl_subset_random.npy \
    --enc_path   <cache>/ver3/runs/resnet18/p0.05/seedN/k13_4_lab0_e50.pt \
    --ssl_epochs 50 --ft_epochs 30 --ft_batch_size 128 --ft_dir_suffix _lab0_bs128 \
    --out results/k13verify/k13_4_lab0_bs128_sN_eval.json
  ```
- 결과 폴더는 새 이름 (`k13.4_ssl50_ft30_lab0_bs128`) → 기존 결과 덮어쓰기 없음.
- 로그에서 "Reusing existing SSL encoder" 확인. 없으면 중단.
- 비용: FT 만 3회. epoch 당 갱신이 2배라 1회 20분 안팎 예상 → 약 1시간. 1% 비교 (진행 중) 가 끝난 뒤 시작 (GPU 한 번에 하나).

## 판정 기준 (실행 전 고정, val 만)
**Q1. K4_128 이 K4_256 보다 나은가** — 모두 만족해야 채택
1. 61–90 epoch val macro 평균 차: 3 seed 평균 ≥ +0.005, 그리고 seed 별 모두 ≥ 0
2. best val macro 평균 차 ≥ 0
3. best epoch 시점 val Scratch F1 평균 차 ≥ −0.02 (나빠지지 않음)
4. Near-full, Donut, Random, Loc: seed 별로 WaFixMatch seed 0 val 하한 (Near-full 0.8589, Donut 0.7867, Random 0.7987, Loc 0.6319) 이상 — k13.10-verify 와 같은 하한

**결과에 따른 행동**
- 채택: 최종 5% 후보를 K4_128 로 바꿈. test 는 여전히 후보·체크포인트 확정 뒤 한 번만 공개.
- 미채택: K4_256 유지. 128 의 seed 0 이득은 잡음으로 기록.

## 범위 밖 / 열린 질문
- S (ver3 SimCLR) 의 배치 128 은 돌리지 않음. wafixmatch CLI 결과 폴더 이름에 배치가 들어가지 않아 기존 `ver3_ssl50_ft30` 과 충돌하기 때문. 따라서 이번 결과로 "k13 계열 vs SimCLR" 차이는 다시 판정하지 않음.
- 1% 비교 (k13.10-verify Q3) 는 배치 256 으로 진행 중. K4_128 이 채택되면 1% 도 128 로 다시 볼지 → Codex 의견 요청.
- test 는 이번 실험에서도 보지 않음. 진행 보고에서 test/Tst 줄 숨김.
