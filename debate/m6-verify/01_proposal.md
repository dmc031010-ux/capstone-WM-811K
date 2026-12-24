# 01 계획: M6 검증 (5% 라벨, 3 seed, val 만) — Claude

## 목적
1. M6 (학성, `E23 + Dual-View Linear/Collinear Sym-HN 0.80`) 의 seed 0 결과가 우연이 아닌지 확인하고 S (ver3 SimCLR), K4 (k13.4, FT 배치 256) 와 비교
2. M6 의 효과가 Twin 손실에서 오는지 확인
3. M6 의 방해꾼 (`linear_sym` HN) 이 도움이 되는지 확인

## M6 가 하는 일 (코드 확인, `scripts/run_hybrid_ssl.py` @ cf81fb0)
- 한 웨이퍼에서 4개 view 를 만든다: `x_hn` (정상 + 방해꾼), `x_plus` (정상 + 합성 결함 6종), 그리고 각각의 회전·뒤집기 view (`v_clean`, `v_plus`).
- 손실 = VICReg (같은 쌍의 두 view 를 가깝게, 분산·공분산 정규화) + **Twin** (`x_hn` 과 `x_plus` 를 멀게: `softplus((cos(hn, plus) − ½(pos1+pos2)) / T)`, 결함 픽셀 ≥ 4 인 쌍만). M6 는 `lam_loc 0`, `lam_cls 0` → k13 계열과 달리 **결함 종류·위치를 맞히는 항이 없음**. 결함 유무를 구별하게 하는 신호는 Twin 하나.
- `linear_sym` HN: 짧은 토막 30%, 일직선 점열 30%, 평행 스캔라인 25%, 가장자리 점 15% (die 크기에 맞춤). 확률 0.8 로 `x_hn` 과 clean view 양쪽에 대칭으로 넣음.
- SSL: 배치 128 쌍, 10만 장, epoch 당 390 step → 50 epoch **19,500 step** (S 19,500 · K4 39,050, 한 step 의 이미지 구성은 서로 다름).
- FT: `scripts/eval_ver3_ft.py::run_ver3_ft_one` — ver3 FT 를 다시 구현한 것 (90 epoch, 배치 256, AdamW lr 1e-3 / wd 3e-4 고정, BalancedSampler power 0, rotate 만, 평면 선형 헤드, val macro 최고 체크포인트). S·K4 는 `wafer/selfsup.py::finetune` 경로. 두 경로가 같은 결과를 내는지는 학성의 R0-ver3 (eval_ver3_ft 경로 val 0.8198) 와 우리 S seed 0 (selfsup 경로 0.8202) 이 거의 같다는 간접 근거뿐.

## 코드 준비 (완료, 커밋 안 함)
- worktree `C:/Users/annan/umm_m6`, 로컬 브랜치 `m6verify` @ `cf81fb0`. `umm_hb` 는 건드리지 않음.
- `scripts/run_hybrid_ssl.py`
  - `--label_seed` (기본 None = `--seed`): `labeled_subset` 에만 적용. SSL·FT seed 는 `--seed` 그대로.
  - `--ssl_subset` (기본 None = 기존 경로 규칙): 지정 파일이 없으면 `sys.exit` (새로 만들지 않음).
  - 결과 JSON 에 `label_seed`, `ssl_subset`, `n_labeled` 추가.
- `scripts/eval_ver3_ft.py::run_ver3_ft_one`: 매 epoch `{"epoch", "val_macro_f1", "val_per_class_f1"}` 를 `history` 로 반환 (결과 JSON 의 `ver3_ft.history`).
- 새 옵션을 안 쓰면 기존 동작 그대로 (기본값 경로 동일, history 는 키 추가만).
- 확인: `py_compile` 통과, `--smoke_test` 전체 통과 (`m6_lin_sym` 포함).

## 시험 실행 (실제 M6 설정, SSL 1 epoch + FT 1 epoch, tag `m6_trial`, seed 0)
- 정상 종료. JSON 에 `label_seed 0`, `n_labeled 6919`, `ssl_subset = <cache>/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy`, `history` 1개 확인.
- GPU 최대 **2,852 MiB / 4 GB**, SSL **158 s/epoch** (bf16), FT **8 s/epoch**.
- 예상: 실행 1회 ≈ SSL 132분 + frozen·geometry 수 분 + FT 12분 ≈ **2.5 시간**.
  - 단계 1 (3회) ≈ 7.5 h, 단계 2+3 (6회) ≈ 15 h, 단계 4 (1회) ≈ 2.5 h → 총 약 25 h.
- 시험 인코더 `m6_trial_resnet18_e1.pt` 는 캐시에 남아 있음 (tag 가 달라 본 실행과 겹치지 않음).

## 공통 조건
- 라벨 `labeled_subset(0.05, 0)` 고정 (6,919장), 학습 seed 0/1/2.
- SSL 50 epoch `--batch_size 128`, FT 90 epoch 배치 256.
- 캐시 `C:/Users/annan/wafer_cache`, SSL 인덱스 `<cache>/ver3/runs/resnet18/p0.05/seedN/ssl_subset_random.npy` (**seed 0 도 명시**). S·K4 와 같은 파일.
- M6 seed 0 은 로컬에서 SSL 부터 새로 학습. 학성 Colab 값 (best val 0.8481) 은 참고용. Colab 실행은 `<cache>/ver3/ssl_subset_random.npy` (seed 0 기본 경로) 를 썼으므로 SSL 인덱스가 우리와 다를 수 있음.

## 실험
| 단계 | 이름 | M6 에서 바꾸는 것 | tag | seed |
|---|---|---|---|---|
| 1 | M6 | 없음 | `m6_lab0` | 0, 1, 2 |
| 2 | M6-noTwin | `--lam_twin 0` | `m6_notwin_lab0` | 0, 1, 2 |
| 3 | M6-noHN | `--hn_prob 0` | `m6_nohn_lab0` | 0, 1, 2 |
| 4 (선택) | M6-nested | `--nested_hn` | `m6_nested_lab0` | 0 |

단계 1 명령 (seed N, `C:/Users/annan/umm_m6` 에서):
```bash
C="C:/Users/annan/wafer_cache"; OUT="C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify"
python -u scripts/run_hybrid_ssl.py --mode h1 --backbone resnet18 \
  --def_mode k13_6 --hn_mode linear_sym --hn_prob 0.8 --no_cmv \
  --lam_vicreg 1 --lam_twin 1 --lam_loc 0 --lam_cls 0 --bg_noise_max 0.04 \
  --batch_size 128 --ssl_epochs 50 --ft_epochs 90 \
  --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
  --seed N --label_seed 0 \
  --ssl_subset "$C/ver3/runs/resnet18/p0.05/seedN/ssl_subset_random.npy" \
  --tag m6_lab0 --out "$OUT/m6_lab0_sN_eval.json"
```
- 다른 단계는 해당 옵션, `--tag`, `--out` 만 바꿈. 인코더 `<cache>/ver3/runs/resnet18/p0.05/seedN/{tag}_resnet18_e50.pt`, FT 체크포인트 `runs/m6verify/ver3ft_resnet18_{tag}_sN_best.pt` → tag·seed 별로 겹치지 않음.
- 설정값은 학성 `results/d_m6_lin_sym_hn_resnet18_p0.05_s0_eval.json` 의 기록 (def_mode k13_6, hn_mode linear_sym, hn_prob 0.8, use_cmv false, lam_vicreg 1, lam_twin 1, lam_loc 0, lam_cls 0, bg_noise_max 0.04, grain on) 과 일치.

### 알려진 교란 (단계 3)
- `--hn_prob 0` 은 방해꾼만 빼는 것이 아님. 코드상 (`make_hybrid_batch`, 983–1000행) clean view 가 `hflip(rotate(linear_sym(grain 노이즈 0.002–0.012)))` 에서 `_unmasked_geom_view` = `hflip(rotate(mild 노이즈 0.002–0.012))` 로 바뀜 → 방해꾼 제거 + 노이즈 함수 변경이 같이 일어남. 노이즈 세기 범위는 같음. 코드를 더 고치지 않고 이 교란을 결과에 명시하는 안을 제안 (Codex 의견 요청).

## 실행 규칙
- GPU 하나씩, 큐 스크립트로 순서 실행. 실행 전: 인코더·출력·FT 체크포인트가 없음, 입력 파일 존재. 실행 후: JSON 의 `n_labeled 6919`, `label_seed 0`, `ssl_subset` 경로, `ver3_ft.history` epoch 1–90, M6 설정값 확인. 하나라도 어긋나면 큐 중단.
- 메모리 부족 시 배치를 줄이지 않고 멈춰서 보고.
- 중단 후 재개 시 (SSL `.ckpt`) 합성·증강 난수 상태는 복원되지 않으므로 결과에 기록.
- test 는 읽거나 보고하지 않음. 로그는 test / Tst / `Test=` 줄을 거르고, 집계 스크립트는 `ver3_ft.history`, `ver3_ft.val` 만 읽음 (`test_argmax`, `test_tuned`, frozen test 는 읽지 않음).

## 판정 기준 (실행 전 고정)
비교값은 기존 3 seed `metrics.json` (S: `runs/resnet18/p0.05/seedN/ver3_ssl50_ft30`, K4: `.../k13.4_ssl50_ft30_lab0`) 에서 다시 읽음. M6 계열은 `ver3_ft.val.all` (best 체크포인트) 와 `ver3_ft.history`.

**Q1. M6 − S** (모두 만족)
- best val macro 평균 차 ≥ +0.02
- 61–90 epoch 평균 차가 3 seed 모두 > 0
- Scratch (best epoch) 평균 차 ≥ +0.05
- Near-full, Donut, Random, Loc: S 대비 평균 차 각각 ≥ −0.03, seed 별 하한 0.8589 / 0.7867 / 0.7987 / 0.6319 이상

**Q2. M6 − K4** (Q1 통과 시, 모두 만족하면 M6 채택)
- 61–90 epoch 평균 차 ≥ +0.005
- best val macro 평균 차 ≥ 0

**Q3. Twin 효과: M6 − M6-noTwin**
- Scratch 차가 3 seed 모두 > 0, 평균 ≥ +0.05

**Q4. 방해꾼 효과: M6 − M6-noHN**
- 61–90 epoch 평균 차가 3 seed 모두 ≥ 0, 평균 ≥ +0.005

단계 4 는 seed 1개 → 판정 없이 참고.

## 멈춰서 확인받을 지점
1. 01~03 작성 후, 학습 시작 전
2. 단계 1 완료 후: Q1, Q2 보고 → 단계 2 이후 진행 여부 질문 (Q1·Q2 탈락해도 단계 2 는 논문 근거용으로 가능)
3. 단계 2, 3 완료 후: 05_result.md → Codex 결과 검토

## 결과 정리
- seed 별 표: best val, best epoch, 61–90 평균, 5개 소수 클래스 F1, Scratch→none, none→Scratch
- SSL 학습량: S ≈ 19,500 step, K4 ≈ 39,050 step, M6 ≈ 19,500 step (한 step 의 이미지 구성은 서로 다름)
- FT 경로 차이 (M6 계열 eval_ver3_ft vs S·K4 selfsup) 명시
- 기준 미달은 "사전 기준 미충족" 으로 씀. 라벨 묶음·데이터 분할이 하나뿐이라는 한계 명시.

## Codex 에게 묻고 싶은 것
- FT 경로 차이가 M6 vs S·K4 비교에 교란이 될 만큼인지, 되면 싼 확인 방법 (예: K4 seed 0 인코더를 eval_ver3_ft 로 FT 1회, 약 15분)
- 단계 3 의 view 함수 교란 처리
