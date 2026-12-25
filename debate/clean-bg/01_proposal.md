# 01 계획: k13.4 + 배경 청소 (KB), seed 0 탐색 (5%, val 만)

## 가설
k13.4 SSL 의 배경 (Clean) 웨이퍼 일부에는 진짜 결함이 있어 합성 학습의 Clean 라벨이 틀린다. 뭉친 무늬가 있는 배경만 불량 칩 위치를 섞어 무늬를 지우면 val 성능이 오른다.

## 코드 (worktree `C:/Users/annan/umm_cleanbg`, 브랜치 `cleanbg` @ `b5fe8ef` + `run_k13_ssl_label_seed.patch`)
- `umm_hb`, `umm_m6` 는 수정하지 않음.
- 새 파일 `scripts/clean_bg.py`:
  - 격자 변환: 96 → 격자 `floor((arange(h)+0.5)*96/h)`, 격자 → 96 `floor((arange(96)+0.5)*h/96)` (`_resize_nearest` 와 같음). 칩 격자 크기 (h, w) 는 `wm811k_shapes_dies.npy` 의 앞 두 열.
  - z 계산 (`main`): SSL 10만 장 각각, 격자에서 8방향 이웃 불량 쌍 수 (무향, 쌍당 1회) 를 유효 칩 안 무작위 배치 20회와 비교. `z = (원본 − 평균) / max(표준편차(ddof=0), 1)`. 무작위 배치 난수는 `torch.Generator` seed 0. 결과 `<cache>/ver3/clean_bg/z_seed0_subset.npz` (idx, z, nfail, h, w, big, eligible).
  - `CleanBG`: 배치마다 eligible (z > 3, 불량 ≥ 4, h·w ≤ 96) 웨이퍼만 유효 칩 안에서 불량 위치를 새로 섞음 (불량 개수 유지). 섞기 난수는 별도 `numpy.default_rng(seed + 7_919_000)` — 학습의 torch RNG·배치 순서 RNG 를 건드리지 않음.
- `run_k13_ssl.py` 수정 (기본 꺼짐): `--clean_bg`, `--clean_bg_z` (켜면 파일이 있어야 함, 없으면 종료). `ds.fetch` 직후 `x = cbg(x, idx)` 한 줄, epoch 통계에 섞은 수 기록, 결과 JSON 에 `clean_bg`, `clean_bg_z`. 수정 전과의 차이는 이 부분뿐 (diff 확인).

## 학습 전 검사 결과 (`cb_precheck.py` → `cb_precheck.json`, 전부 통과)
| 검사 | 결과 |
|---|---|
| 격자 왕복 (h·w ≤ 96 인 SSL 웨이퍼 94,654장) | 불일치 0 |
| 섞기 전후 격자 불량 개수·유효 칩 영역·96 해상도 웨이퍼 영역 동일, 값 {0,1,2} (eligible 22,024장 1회씩) | 위반 0, 22,024장 모두 실제로 바뀜 |
| `--clean_bg` 끔: 첫 3 step 의 입력 배치와 `inject_synthetic_defects` 출력 (합성 입력·클래스·마스크) 이 수정 전 코드와 같음 (같은 seed) | 같음 |
| `--clean_bg` 켬: 합성 클래스가 끔과 같음 (섞기 여부가 합성 클래스와 무관), 바뀐 웨이퍼는 eligible 뿐 | 같음 / eligible 만 (3 step 384장 중 86장) |
| 섞은 뒤 z (eligible 2,000장 표본) | 평균 0.02, z > 3 0.7% |

비율 (SSL 10만 장):
- h 또는 w > 96 (그대로 둠): 5.35%
- 불량 4개 미만 (그대로 둠): 18.94%
- **z > 3 (섞음): 22.02%** (예상 약 23%). 불량 ≥ 4·h,w ≤ 96 인 웨이퍼 중에서는 29.1%.
- 그림: `cb_examples.png` (섞기 전후 8장), `cb_z_hist.png` (z 분포).
- 관찰: z > 3 에는 뚜렷한 덩어리 (예: z 51 의 Edge-Loc 모양) 외에 테두리에 불량이 몰린 웨이퍼 (Edge-Ring 비슷한 경향) 도 많이 들어감. 섞으면 테두리 불량이 안쪽으로 퍼짐. 기준 3 은 고정, 바꾸지 않음.

## 실행 (seed 0 만)
1. SSL + 기존 경로 FT (K4 와 같은 명령, worktree `umm_cleanbg` 에서):
   ```bash
   python -u scripts/run_k13_ssl.py --mode synth_hn --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
     --runs "$U/runs" --seed 0 --label_seed 0 --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy" \
     --enc_path "$C/ver3/runs/resnet18/p0.05/seed0/k13_4_cleanbg_lab0_e50.pt" \
     --clean_bg --clean_bg_z "$C/ver3/clean_bg/z_seed0_subset.npz" \
     --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _cleanbg_lab0 --out "$U/runs/clean_bg/k13_4_cleanbg_lab0_s0_full_eval.json"
   ```
   - 배치 128 (기본값), 781 step × 50 = 39,050 step, 나머지 기본값 K4 와 동일.
   - 이 스크립트는 SSL 뒤에 frozen probe·기존 경로 FT (`selfsup.finetune`) 도 돌림 (스크립트를 고치지 않으려면 피할 수 없음). 기존 경로 FT 결과 (`runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_cleanbg_lab0/`) 는 참고로만.
2. 판정용 FT: `umm_m6/scripts/m6v_ft_only.py --enc_path .../k13_4_cleanbg_lab0_e50.pt --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90 --tag KB_e_lab0 --out umm/runs/clean_bg/KB_e_lab0_s0_eval.json`.
- 시간: K4 SSL epoch 126 s + 섞기 약 16 s (step 당 20 ms 측정) → SSL 약 2 시간, frozen·기존 FT 약 15 분, 판정용 FT 14 분 → **총 약 2시간 30분**.

## 확인
- 실행 전: 인코더 `k13_4_cleanbg_lab0_e50.pt` 와 `.ckpt` 없음 (있으면 중단), 출력 폴더·FT 폴더 없음, z 파일 존재, 충전기·GPU.
- 실행 후: 로그에 `clean_bg ON ... eligible=22024/100000`, epoch 50 완료, 섞은 수 / 본 수 ≈ 0.22, `n_labeled=6919`, `label_seed=0`, FT history 1–90, 인코더 경로 일치.
- 중단 후 재개 시: 섞기 RNG 는 처음부터 다시 시작 (상태 저장 안 함) — 발생하면 기록.
- test: 읽지 않음. 로그에서 `test`/`tst` 줄 제거, 집계는 val 만.

## 판정 (실행 전 고정, `runs/m6verify/K4_e_lab0_s0_eval.json` 과 비교, 모두 만족하면 3 seed 확인으로)
1. 61–90 평균 val macro 차 ≥ +0.005
2. best val macro 차 ≥ −0.005
3. 61–90 평균 Scratch 차 ≥ −0.02
- 통과해도 "3 seed 로 확인할 가치 있음" 까지만. 미달이면 멈추고 보고.
- 참고값 (K4_e s0): best 0.8450 (ep 67), 61–90 0.8144, 61–90 Scratch 0.577.

## 함께 보고
- best 체크포인트 val 혼동: none→Edge-Loc, Edge-Loc→none, Scratch→none, none→Scratch. 5개 소수 클래스 F1 (best, 61–90).
- 한계: seed 하나라 학습 seed 변동 (K4_e 3 seed 의 61–90 범위 0.8144–0.8237, best 0.8410–0.8540) 보다 작은 차이는 구분 불가. K4 seed 0 은 SSL 을 epoch 24 에서 재개 (torch RNG 미복원) — 비교 기준 자체가 깔끔한 단일 실행이 아님. z 기준이 진짜 결함 외에 테두리 몰림도 잡음.

## 통과 시 다음 단계 (이번에는 실행하지 않음)
seed 0, 1, 2 로 ① KB ② z > 3 웨이퍼를 그냥 빼기 ③ 모든 배경 섞기 비교.
