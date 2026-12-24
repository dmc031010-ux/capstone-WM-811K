# 01 계획: k13.4 (K4) vs SimCLR (S), 다른 라벨 묶음에서 재확인 (5%, val 만)

## 목적
라벨 묶음 0 (`labeled_subset(0.05, 0)`) 에서 본 K4 의 우세 (m6-verify 공통 FT: best +0.021, 61–90 +0.029, Scratch +0.095) 가 라벨 묶음 1, 2 에서도 유지되는지 확인한다. 모델·설정은 확정된 상태이고 결과를 보고 바꾸지 않는다.

## 확인한 사실
- `labeled_subset(frac, seed)` 는 train 에서 클래스별로 `round(frac × 클래스 수)` 장을 seed 로 섞어 뽑음. 라벨 묶음 0/1/2 모두 6,919 장, 클래스별 장수 동일 (Center 172, Donut 22, Edge-Loc 208, Edge-Ring 387, Loc 144, Random 35, **Scratch 48**, **Near-full 6**, none 5,897). val·test 와 겹침 0.
- 묶음끼리 겹치는 웨이퍼: 0∩1 334, 0∩2 339, 1∩2 340 장 (약 5%, 무작위 기대값 수준). 즉 라벨 묶음 1, 2 는 거의 새로운 라벨 집합.
- SSL 은 원래 라벨이 없는 웨이퍼 (638,507 장) 에서만 뽑은 10만 장을 씀 (train 과 겹침 0). 인코더는 라벨 묶음과 무관 → 재사용 가능. K4 파일 이름의 `lab0` 은 이름일 뿐.
- 인코더 6개 존재: `<cache>/ver3/runs/resnet18/p0.05/seed{0,1,2}/{simclr_random_cut_e50.pt, k13_4_lab0_e50.pt}`.
- 실행기 `umm_m6/scripts/m6v_ft_only.py` (git blob `7e3139f`) 는 m6-verify 에서 쓴 것 그대로, 수정 없음. 라벨 묶음 0 결과 (`runs/m6verify/{S_e,K4_e}_lab0_s{0,1,2}_eval.json`) 도 같은 실행기·같은 인코더 (label_seed 0, n_labeled 6919 확인).

## 실험 (FT 만 12회)
- label_seed L ∈ {1, 2} × 모델 {S, K4} × 학습 seed N ∈ {0, 1, 2}. 학습 seed N 은 인코더 seed 폴더 N 과 짝 (m6-verify 와 동일).
- 공통 FT (`run_ver3_ft_one`): AdamW lr 1e-3, wd 3e-4, 배치 256, 90 epoch, rotate 만, flat head, best 는 val macro.
- 명령 (umm_m6 에서):
  ```bash
  python -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --enc_path "$C/ver3/runs/resnet18/p0.05/seedN/k13_4_lab0_e50.pt" \
    --frac 0.05 --seed N --label_seed L --ft_epochs 90 \
    --tag K4_e_labL --out "$OUT/K4_e_labL_sN_eval.json"
  ```
  S 는 `--enc_path .../simclr_random_cut_e50.pt`, `--tag S_e_labL`, `--out $OUT/S_e_labL_sN_eval.json`. `OUT=umm/runs/label_subset`.
- tag 에 label_seed 포함 → best 체크포인트 `ver3ft_resnet18_{tag}_s{N}_best.pt` 가 서로 덮어쓰지 않음.
- 순서: L=1 (S s0–2, K4 s0–2) → L=2 (같은 순서). GPU 하나씩.
- 예상 시간: m6-verify 의 같은 FT 가 회당 13–14 분 → 12회 약 2시간 45분.

## 확인
- 실행 전: 인코더 6개 존재, 출력 JSON 없음 (있으면 건너뜀이 아니라 중단), 충전기 연결, GPU 비어 있음.
- 실행 후 (매 회): `n_labeled=6919`, `label_seed=L`, `enc_ckpt` 가 지정 경로 (구분자 정규화 후 비교), history epoch 1–90. 하나라도 어긋나면 큐 중단.
- test: 새 실행의 test 값은 읽지 않음. 로그는 `test`, `tst` 가 든 줄을 대소문자 무관으로 걸러 저장. 집계 스크립트는 `history` 와 `ft.val` 만 읽음.

## 판정 (실행 전 고정, K4 − S, 같은 label_seed·학습 seed 끼리 짝)
1. label_seed 1, 2 **각각**: 3 seed 평균 차가 best macro > 0, 61–90 평균 > 0, Scratch > 0
2. label_seed 1, 2 를 **합친 6쌍** 평균 차: best macro ≥ +0.01, 61–90 평균 ≥ +0.015, Scratch ≥ +0.05
- 모두 만족 → "다른 라벨 묶음에서도 유지됨", 아니면 "사전 기준 미충족".
- Near-full, Donut, Random, Loc 은 평균 차가 −0.03 보다 나쁘면 따로 표시 (판정 외. val Near-full 15장, 라벨 Near-full 6장).
- 정의: best = 90 epoch 중 val macro 최고값, 61–90 = epoch 61–90 val macro 평균, Scratch = best 체크포인트의 val Scratch F1.
- 라벨 묶음 0 은 판정에 넣지 않음 (이미 후보 선택에 쓰였으므로). 보고 표에는 함께 실음.

## 보고
- 라벨 묶음 (0/1/2) × 학습 seed 별 표와 묶음별 평균.
- 변동 분해 (서술용, 판정 외): 9쌍 (L 0–2 × N 0–2) 의 K4−S 차와 각 팔의 값에 대해 라벨 묶음 평균 간 분산과 학습 seed 평균 간 분산을 따로 적음. 학습 seed 는 인코더 seed 와 묶여 있으므로 "학습 seed 변동" 은 인코더 + FT 초기화 변동을 함께 담음.
- 한계: SSL 인코더는 seed 별로 같은 것을 재사용, 데이터 분할 하나 (split_seed 0), val 도 하나. S 와 K4 의 SSL 배치·step 이 다름 (256·19,500 / 128·39,050), K4 seed 0 인코더는 SSL 재개 실행. 결론은 "실행한 K4 설정 vs 실행한 S 설정" 으로 한정.
