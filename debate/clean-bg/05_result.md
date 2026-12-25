# 05 결과: y12 (KB, k13.4 + 배경 청소), seed 0 탐색값 (val 만)

이름: 이 실험은 y12 (= KB, clean-bg). 파일·태그 이름은 실행 당시 이름 (`clean_bg`, `KB_e_lab0`) 그대로 둔다.
이 문서의 모든 수치는 **seed 0 탐색값**이며 val 만 썼다.

## 실행 조건과 확인
- 코드: worktree `C:/Users/annan/umm_cleanbg` (branch `cleanbg` @ `b5fe8ef` + `run_k13_ssl_label_seed.patch`) 에 `scripts/clean_bg.py` 추가, `scripts/run_k13_ssl.py` 에 `--clean_bg` / `--clean_bg_z` 추가 (기본 OFF). 전체 diff 는 `cleanbg_code_vs_b5fe8ef.patch` (label_seed 패치 포함). `umm_hb`·`umm_m6` 는 수정하지 않음.
- 사전 검사 (`cb_precheck.json`, `cb_check2.json`, 03 참조): 왕복 불일치 0, 섞기 불변식 위반 0, OFF = 기존 코드, ON 은 적격 웨이퍼만 바뀜.
- SSL: `run_k13_ssl.py --mode synth_hn`, seed 0, label_seed 0, `ssl_subset_random.npy`, 50 epoch (배치 128, 781 step/epoch), z 파일 `z_seed0_subset.npz` (적격 22,024 / 100,000).
  - 로그에 `clean_bg ON ... eligible=22024/100000` 확인. 재개 없음 (처음부터 끝까지 한 번에 실행, 04:06–05:49).
  - loss ep 1 0.5218 → ep 50 0.0869.
  - 섞인 비율 shuffled/seen = 0.2202 (seen 4,998,400; 허용 범위 0.20–0.24 통과).
  - 결과 JSON: `clean_bg` true, `label_seed` 0, `ssl_epochs` 50.
- 판정용 FT: `umm_m6/scripts/m6v_ft_only.py` (수정 없음), tag `KB_e_lab0`, 90 epoch, 공통 FT (AdamW 1e-3, wd 3e-4, 배치 256, rotate 만, flat head, best = val macro). 05:49–06:02.
  - 로그 `missing=2, unexpected=0`, `n_labeled` 6919, `label_seed` 0, history epoch 1–90, `enc_ckpt` 일치.
- 집계 `cb_verdict.py` (출력 `cb_verdict.txt`): `ft.history`·`ft.val.all` 만 읽음. epoch 1…90, `best_epoch`·`ft.val.all.macro_f1` 이 history 최고값과 일치하는지 확인 (두 JSON 통과).
- 비교 기준: `runs/m6verify/K4_e_lab0_s0_eval.json` (같은 실행기, 같은 라벨 묶음, 같은 학습 seed).
- test: 읽지 않음. 두 로그 (`runs/clean_bg_KB_ssl_s0.log`, `runs/clean_bg_KB_e_s0.log`) 의 `test`/`tst` 줄 0. 결과 JSON 에는 실행기가 계산한 test 필드가 있으나 열지 않음 (04, C2). SSL 실행기 안의 기존 경로 FT (`--ft_epochs 30` 은 라운드당 값, 30 epoch × 3 라운드 = 총 90 epoch) 와 frozen 결과도 읽지 않음 (06 R4 반영).

## val 결과

| 팔 | best | ep | 61–90 평균 | 61–90 Scratch |
|---|---|---|---|---|
| K4_e s0 | 0.8450 | 67 | 0.8144 | 0.577 |
| y12 (KB_e) s0 | 0.8416 | 67 | 0.8078 | 0.570 |

## 판정 (04 에서 고정)

| 기준 | 차이 (y12 − K4) | 문턱 | 결과 |
|---|---|---|---|
| 1. 61–90 평균 val macro | −0.0066 | ≥ +0.005 | **미달** |
| 2. best val macro | −0.0034 | ≥ −0.005 | 통과 |
| 3. 61–90 평균 Scratch | −0.007 | ≥ −0.02 | 통과 |

- 기준 1 미달. 61–90 차가 음수이므로 "[0, +0.005) → KB OFF 실행 여부 질문" 구간이 아니다. 04 에 따라 **멈추고 보고**한다.
- 사전 진행 기준에 대해서는 문턱 근처 실패가 아니다 (문턱보다 0.0116 낮음, 방향도 반대). 이 말은 진행 기준에 한정되며, y12 효과 크기의 오차 범위를 뜻하지 않는다 (06 R3 반영).
- **판정: y12 는 seed 0 탐색에서 3 seed 확인으로 넘어가지 않는다.** K4 를 유지한다.

## best 체크포인트 val 혼동

| 항목 | K4 | y12 |
|---|---|---|
| none → Edge-Loc | 116 | 42 |
| Edge-Loc → none | 44 | 81 |
| Scratch → none | 19 | 23 |
| none → Scratch | 53 | 58 |
| Edge-Loc TP/FP/FN | 447/168/72 | 392/79/127 |
| Scratch TP/FP/FN | 86/71/33 | 88/83/31 |
| Near-full TP/FP/FN | 11/0/4 | 11/0/4 |

## 클래스별 F1 (K4 → y12, 차이)

| 클래스 | best | 61–90 평균 |
|---|---|---|
| Near-full | 0.846 → 0.846 (+0.000) | 0.816 → 0.816 (+0.000) |
| Donut | 0.872 → 0.891 (+0.019) | 0.853 → 0.849 (−0.005) |
| Random | 0.862 → 0.855 (−0.007) | 0.835 → 0.850 (+0.015) |
| Scratch | 0.623 → 0.607 (−0.016) | 0.577 → 0.570 (−0.007) |
| Loc | 0.760 → 0.739 (−0.021) | 0.697 → 0.665 (−0.032) |
| Center | 0.912 → 0.899 (−0.013) | 0.872 → 0.862 (−0.010) |
| Edge-Loc | 0.788 → 0.792 (+0.004) | 0.741 → 0.724 (−0.017) |
| Edge-Ring | 0.956 → 0.958 (+0.003) | 0.961 → 0.959 (−0.002) |
| none | 0.986 → 0.987 (+0.001) | 0.979 → 0.976 (−0.003) |

- 보고 표시 (판정 밖): 소수 5 클래스 중 0.05 넘게 떨어진 것 없음. 가장 큰 하락은 Loc 61–90 −0.032.

## 해석 (검증하지 않은 가설)
- 관측 사실 (06 R1 반영): epoch 67 best 체크포인트에서 Edge-Loc 예측 수는 615 → 471, none 예측 수는 14,602 → 14,790 이었다. Edge-Loc 정밀도는 72.7% → 83.2% 로 올랐고 재현율은 86.1% → 75.5% 로 떨어졌다. Scratch 는 재현율 72.3% → 73.9%, 정밀도 54.8% → 51.5%. 이는 분류기 예측의 변화이며, 인코더 표현이 none 쪽으로 옮겨 갔다는 것은 아래의 별도 가설이다.
- 가설은 "Clean 배경에 진짜 결함이 섞여 있어 none 경계를 흐린다" 였다. 결과에서 none → Edge-Loc 오분류는 116 → 42 로 크게 줄었지만 Edge-Loc → none 은 44 → 81 로 늘었다. Edge-Loc F1 (best) 은 거의 같다 (+0.004). 경계가 개선되기보다 none 쪽으로 옮겨 간 모습이다.
- C4 사전 검사에서 z>3 적격 웨이퍼의 약 62% 가 (라벨 train 기준) 결함 웨이퍼였고, Edge-Loc 의 적격률은 89.7% 였다. 단, 이 수치는 라벨 train 에서 적격 규칙이 결함 클래스에 많이 반응한다는 근거일 뿐이며, 미라벨 SSL 배경의 실제 결함 비율을 추정하지 않는다 (06 R2). 또 입력을 섞으면 합성 RNG 가 어긋나고 grain 추정도 바뀌므로 (적격 웨이퍼의 최종 Clean 비율 25.66% → 25.59%, grain 변화 13.1%), 합성 과정 자체도 달라졌다. 이를 전제로, 섞기가 "배경 오염"뿐 아니라 실제 결함과 닮은 군집 신호까지 지워, SSL 이 군집된 fail 을 none 쪽 표현으로 묶었을 가능성이 있다. 이것은 확인하지 않았다.
- Loc (−0.021 / −0.032) 와 Center 의 하락도 같은 방향 (국소 군집이 덜 구별됨) 과 맞지만, seed 하나의 차이라 잡음과 구별할 수 없다.

## 한계
- seed 0 하나. 참고로 K4 세 seed 의 61–90 평균 범위는 0.8144–0.8237 이지만, 이것은 y12 효과나 K4 재개 영향의 오차 범위가 아니다 (06 R3). 이 비교로는 "KB 가 해롭다", "Clean 배경 오염 가설이 틀렸다", "인코더 군집 표현이 약해졌다" 중 어느 것도 판단할 수 없고, "사전 기준을 충족하는 개선 신호가 없다" 까지만 말한다.
- K4 s0 SSL 은 epoch 24 에서 torch RNG 복원 없이 재개된 실행이고, y12 SSL 은 재개 없이 한 번에 돌았다. 또 ON/OFF 는 step 7 부터 RNG 가 어긋난다 (C1). 따라서 차이에는 배경 청소 외의 무작위 차이가 섞여 있다. KB OFF 새 실행은 04 결정대로 하지 않았다.
- 01 의 다음 단계 (3 seed, z>3 제거·전체 섞기 비교, 무작위 제거 대조) 는 진행하지 않는다.

## 파일
- 코드 diff: `debate/clean-bg/cleanbg_code_vs_b5fe8ef.patch`
- 집계: `debate/clean-bg/cb_verdict.py`, `cb_verdict.txt`
- 결과: `runs/clean_bg/KB_e_lab0_s0_eval.json`, `runs/clean_bg/k13_4_cleanbg_lab0_s0_full_eval.json`
- 로그: `runs/clean_bg_queue.log`, `runs/clean_bg_KB_ssl_s0.log`, `runs/clean_bg_KB_e_s0.log`
- 인코더 `k13_4_cleanbg_lab0_e50.pt`, FT 체크포인트 `.pt` 는 커밋하지 않음.
