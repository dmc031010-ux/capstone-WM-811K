# 01 계획: y13 (HF, 숨은 불량 찾기 SSL), seed 0 탐색 (5%, val 만)

이름: 사용자 지시로 이 실험은 **y13**. 작업 지시서의 이름을 y13 으로 바꿔 쓴다.
- 토론 폴더 `debate/y13/` (지시서의 `debate/hidden-fail/`)
- 인코더 `y13_hf_lab0_e50.pt` (지시서 `hf_lab0_e50.pt`)
- FT tag `y13_HF_e_lab0` (지시서 `HF_e_lab0`)
- 출력 `umm/runs/y13/` (지시서 `umm/runs/hidden_fail/`)

## 가설
k13.4 는 합성 결함을 분류·위치 찾기로 배운다. 진짜 웨이퍼의 불량 칩 일부를 정상으로 바꿔 숨기고, pooled 512 벡터만으로 "정상으로 보이는 칩 중 어디에 불량이 숨어 있는가" 를 맞히게 하면, 인코더가 진짜 결함 무늬의 모양·연속성 (예: Scratch 선이 이어질 자리, Edge-Loc 덩어리의 나머지) 을 전역 표현에 담게 된다. 이것이 FT 의 val 성능으로 이어지는지 seed 0 에서 본다.

## k13.2 (inpaint, 기존 경로 val 0.8006) 와의 차이
| | k13.2 | y13 |
|---|---|---|
| 숨기는 단위 | 96 해상도의 4×4 픽셀 블록 (유효 블록의 35%) | 원래 칩 격자의 **불량 칩만** (웨이퍼마다 r ~ U(0.1, 0.7)) |
| 숨긴 자리 표시 | 값 0 (웨이퍼 밖과 같음) → 구멍이 보임, 어디를 채울지 알려 줌 | 값 1 (정상) → 정상 칩과 구별 안 됨. 어디인지 찾아야 함 |
| 정보 누출 | 칩 하나가 여러 픽셀이면 블록 밖에 남은 같은 칩 픽셀이 답을 알려 줌 | 칩 전체를 숨김 (누출 없음, 검사로 확인) |
| 과제 | 구멍 블록의 불량 밀도·유무 회귀 (BCE, 국소 보간) | 후보 (값 1 픽셀) 전체 softmax 에서 숨긴 불량 위치 찾기 (순위) |
| 디코더 입력 | FPN: layer1–4 중간층 연결 → 국소 질감만으로 풀 수 있음 | **pooled 512 만** (중간층 연결 없음) → 전역 표현이 정보를 담아야 함 |
| 가중 | 웨이퍼 불량률 역수 가중 | 없음. 숨긴 칩 2개 미만 웨이퍼 제외, 웨이퍼 단위 평균 |

참고: 같은 기존 경로 FT 에서 k13.4 는 0.8547, k13.2 는 0.8006. 복원형 과제가 이 데이터에서 약했다는 선례다.

## 실패 위험
1. **대부분의 SSL 웨이퍼는 흩뿌린 불량이다.** 예시 그림 (`hf_examples.png`) 처럼 무늬 없는 웨이퍼에서는 숨긴 위치를 원리적으로 맞힐 수 없다. 그러면 배울 수 있는 것은 "불량 밀도·테두리 쪽 분포" 같은 사전 분포뿐이다. 학습 신호가 무늬 있는 소수 웨이퍼에 몰린다.
2. pooled 512 → 48×48 디코더는 좁은 Scratch 의 정확한 선 위치를 복원하기 어렵다. Scratch 는 칩 수가 적어 제외 (숨긴 칩 < 2) 되기도 쉽다.
3. 분류형 목표 (k13.4 의 7종 합성) 가 없어 클래스 구분 표현이 안 생길 수 있다 (k13.2 선례).
4. 지름길: 보이는 불량 밀도로 숨긴 수를 짐작하고 테두리·반경 사전 분포를 쓰는 것. 누출은 아니지만 표현이 약해질 수 있다.
5. 비교 기준 K4 s0 의 SSL 은 epoch 24 에서 torch RNG 복원 없이 재개됐다. 기준 자체가 깔끔한 단일 실행이 아니다.

## 코드 (worktree `C:/Users/annan/umm_hf`, 브랜치 `y13hf` @ `b5fe8ef`)
- 새 파일 `scripts/hidden_fail.py` 하나. 기존 파일은 수정하지 않음 (git status 로 확인). 다른 worktree 도 수정하지 않음.
- 칩 번호 지도 (`ChipIndex`):
  - 격자 → 96: `floor((arange(96)+0.5)*h/96)` 행·열 위치. 칩 번호 = 격자 행 × w + 격자 열.
  - h 또는 w > 96 이면 96×96 픽셀 하나가 칩 하나.
  - 칩 격자 크기 (h, w) 는 `wm811k_shapes_dies.npy` 앞 두 열.
- 숨기기 (`hide_chips`): 웨이퍼마다 r ~ U(0.1, 0.7), 칩마다 균등 난수 < r 이고 불량인 칩을 숨김 → 그 칩의 모든 픽셀을 값 3 으로.
- 변환 (`make_hf_batch`): 값 3 이 든 한 장에 `A.rotate` (임의 각도, nearest) + `A.hflip` (p 0.5). 그 뒤 입력 = 3 → 1, 정답 = 값 3 위치, 후보 = 입력 값 1 인 픽셀. 숨긴 칩 2개 미만이거나 정답 픽셀 0 이면 제외.
- 모델 (`HFModel`):
  - 인코더: 기존과 같은 ResNet-18 (`_encoder`, `run_k13_ssl.reset_model_globals` 와 같은 전역 설정). 출력은 pooled 512 벡터.
  - 디코더: Linear(512 → 256·6·6) + ReLU → 3단계 [×2 bilinear 업샘플 → 3×3 conv → BN → ReLU] (128, 64, 32 채널) → 1×1 conv → 48×48 logit → bilinear 96×96. FT 때 버림.
- 손실 (`hf_nll`, float32):
  - 후보 밖은 −1e9 로 막고 후보 전체 log_softmax. 숨긴 불량 픽셀의 평균 −log p.
  - 상대 손실 = 손실 − log(후보 수). 0 이 균등하게 찍기.
  - 제외되지 않은 웨이퍼만 웨이퍼 단위 평균. 학습 손실은 원래 손실이다 (상수 차이라 기울기 같음). 기록은 상대 손실도 함께.
- 학습 (`pretrain_hf`): k13.4 의 `pretrain_k13` 과 같음.
  - AdamW lr 1e-3, wd 1e-4, step 단위 cosine, fp16 autocast (손실은 float32), GradScaler.
  - 배치 128, `len(sub)//128` = 781 step/epoch × 50.
  - 배치 순서 `numpy.default_rng(seed)` permutation, epoch 마다 원자적 재개 체크포인트.
  - 저장: 인코더만 state_dict (k13.4 와 같은 형식) → `y13_hf_lab0_e50.pt`. 진단용 전체 모델 (디코더 포함) 은 `y13_hf_lab0_e50_full.pt` 에 따로.
- SSL 뒤 진단 (`diag_val`): val 웨이퍼에 고정 seed (20261225) 로 숨겨 클래스별 상대 손실 평균. val 라벨은 클래스로 묶는 데만 씀.

## 학습 전 검사 결과 (`hf_precheck.py` → `hf_precheck.json`, 전부 통과)
| 검사 | 결과 |
|---|---|
| 격자 왕복: 96 → 격자 → 96 이 원본과 같음 (h, w ≤ 96 인 SSL 94,654장) | 불일치 0 |
| 칩 번호 일관성: 같은 칩 번호의 픽셀 값이 모두 같음 (SSL 10만 장) | 불일치 0 |
| 숨긴 칩의 모든 픽셀이 3, 값 3 은 원래 불량에만, 숨긴 칩에 보이는 불량 픽셀 없음 (99,968장, 배치 128 한 바퀴) | 위반 0 |
| 변환 후 값이 0/1/2/3 뿐 | 위반 0 |
| 입력에 값 3 없음, 정답 위치의 입력은 모두 1 | 위반 0 |
| 후보에 보이는 불량 없음, 정답이 모두 후보 안에 있음 (`make_hf_batch` 출력으로도 따로 확인) | 위반 0 |
| 64장 외우기 (숨김 고정, 300 step) | 상대 손실 +0.03 → −3.02 (문턱 −1.0), eval 모드 −3.00 |
| 기존 코드 수정 없음 | `?? scripts/hidden_fail.py` 만 |

배치 통계 (SSL 한 바퀴):
- 손실에 쓰이는 웨이퍼 81.2%. 숨긴 칩 0개 14.3%, 1개 4.5%.
- 쓰이는 웨이퍼의 숨긴 칩 수 중앙값 40 (평균 59), 정답 픽셀 중앙값 191, 후보 픽셀 중앙값 6,842. 평균 log(후보 수) 8.80.
- h 또는 w > 96 (픽셀 = 칩): 5.35%.
- 속도: step 당 155 ms → epoch 약 121 s, SSL 50 epoch 약 101 분. GPU 최대 1.36 GB.
- 그림 `hf_examples.png`: 입력 / 정답 / 외운 모델의 예측 8장.

## 실행 (seed 0 만, 사용자 승인 후)
1. SSL (worktree `umm_hf`):
   ```bash
   python -X utf8 -u scripts/hidden_fail.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
     --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy" \
     --enc_path "$C/ver3/runs/resnet18/p0.05/seed0/y13_hf_lab0_e50.pt" \
     --seed 0 --out "$U/runs/y13/y13_hf_lab0_s0_ssl.json"
   ```
   - 배치 128, 50 epoch, lr 1e-3, wd 1e-4, cosine (기본값).
   - 인코더 파일이 이미 있으면 스크립트가 중단.
2. 판정용 FT: `umm_m6/scripts/m6v_ft_only.py --enc_path .../y13_hf_lab0_e50.pt --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag y13_HF_e_lab0 --out umm/runs/y13/y13_HF_e_lab0_s0_eval.json`.
3. 앙상블 (참고값): K4 s0 best (`runs/m6verify/ver3ft_resnet18_K4_e_lab0_s0_best.pt`) 와 y13 best FT 체크포인트로 val 확률을 구해 평균한 val macro·클래스별 F1. `eval_ver3_ft` 의 모델 생성·`predict_probs`·`compute_metrics` 를 쓰고 val 만 계산.
- 시간: SSL 약 1 시간 40 분 + 진단 1 분 + FT 14 분 + 앙상블 1 분 → **약 2 시간**. 기존 경로 FT·frozen probe 는 돌리지 않음.
- 로그: `runs/y13_queue.log`, `runs/y13_HF_ssl_s0.log`, `runs/y13_HF_e_s0.log` (`grep -v -iE "test|tst"` 로 거름).

## 확인
- 실행 전:
  - 인코더·`.ckpt`·`_full.pt` 없음, 출력 JSON 없음 (있으면 중단).
  - SSL 인덱스·dies 파일 존재.
  - 충전기·GPU 확인.
- 실행 후:
  - SSL epoch 50 완료, 재개 여부 기록.
  - 마지막 epoch 상대 손실 < 0.
  - FT 로그 `missing=2, unexpected=0`, `n_labeled=6919`, `label_seed=0`, history 1–90, 인코더 경로 일치.
- test: 읽지 않음. 로그에서 `test`/`tst` 줄 제거, 집계는 `ft.history`·`ft.val.all` 만.

## 판정 (실행 전 고정, seed 0 val)
| 기준 모델 | best | 61–90 평균 | Scratch (best) |
|---|---|---|---|
| S | 0.8233 | 0.7889 | 0.547 |
| K4 | 0.8450 | 0.8144 | 0.623 |

- **A**: best ≥ 0.8400 이고 61–90 ≥ 0.8094 → 3 seed 확인.
- **B**: A 는 아니지만 61–90 > 0.7889 이고 Scratch (best) > 0.547 → k13.4 와 결합을 검토.
- **C**: 그 외 → 멈추고 보고.
- 결과를 본 뒤 숨김 비율, 구조, 기준을 바꾸지 않는다. 결과는 "seed 0 탐색값" 으로만 쓴다.

## 함께 보고
- 클래스별 F1 (best, 61–90), best 체크포인트의 none→Edge-Loc, none→Scratch, Scratch→none.
- 클래스별 상대 손실 (val, 진단용).
- K4 s0 와 y13 의 확률 평균 앙상블 val (서로 다른 걸 배웠는지 보는 참고값, 판정에 쓰지 않음).
- 한계: seed 하나. K4 s0 SSL 은 중간 재개.
