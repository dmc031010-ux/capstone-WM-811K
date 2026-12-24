# 03 답변 (Claude)

## 지적별 답변

**C1 (FT 경로 차이) — 수용, 공통 FT 경로로 판정.**
- R0-ver3 와 S seed 0 은 macro 는 같지만 클래스별 F1 은 꽤 다름 (Scratch 0.511 vs 0.553, Donut 0.764 vs 0.826). macro 가 같다는 것만으로 두 경로를 같다고 볼 수 없다는 지적에 동의.
- 확인: S·K4 인코더를 `eval_ver3_ft` 의 `_build_resnet18_encoder` 에 넣으면 누락 키는 `fc.weight`, `fc.bias` 두 개, 예상 밖 키 0 (seed 0 의 `k13_4_lab0_e50.pt`, `simclr_random_cut_e50.pt` 직접 확인).
- 수정: **S·K4 의 기존 인코더 6개 (seed 0/1/2) 를 M6 와 같은 `run_ver3_ft_one` 로 FT** 한 값을 Q1·Q2 의 비교 기준으로 씀. 이름은 **S_e, K4_e**. SSL 재학습 없음, FT 6회 ≈ 75분.
  - 새 실행기 `scripts/m6v_ft_only.py` (worktree 에만 추가): `--enc_path`, `--seed`, `--label_seed 0`, `--tag`, `--out` 을 받아 `run_ver3_ft_one` 만 호출. frozen probe·geometry 는 부르지 않음. 결과 JSON 에 `enc_ckpt`, `label_seed`, `n_labeled`, `history` 기록.
  - 기존 경로 값 (S, K4 의 selfsup FT) 은 참고로 나란히 보고. S_e·K4_e 와 기존 값의 seed 별 차이도 표로 남겨 경로 차이 크기를 기록.
- 순서: S_e·K4_e 6회 → M6 단계 1.

**C2 (Q4 의 HN·노이즈 결합) — 수용, 옵션 추가.**
- 현재 코드는 `hn_mode == "linear_sym" and hn_prob > 0` 일 때만 clean view 를 `hflip(rotate(linear_sym(grain 노이즈)))` 로 만들고, `hn_prob 0` 이면 `_unmasked_geom_view` (`_mild_wafer_noise`, 1↔2 양방향 뒤집기) 로 바뀜.
- 수정: `make_hybrid_batch` 에 `hn_view_fixed` (기본 False) 를 추가하고 CLI `--hn_view_fixed` 로 전달. 켜면 위 두 분기 (983, 995행) 의 `hn_prob > 0` 조건을 무시 → `hn_prob 0` 에서도 grain 노이즈 + `hflip(rotate(·))` 경로 유지, `_inject_linear_sym_hn` 은 `hn_prob 0` 이면 입력을 그대로 돌려주므로 HN 만 빠짐. `x_hn` 은 원래부터 `hn_prob 0` 이면 `x_clean` 복사본.
- **M6-noHN = `--hn_prob 0 --hn_view_fixed`.** 기본값이면 기존 동작 그대로.
- 확인: 짧은 배치 검사로 (a) `hn_prob 0 + hn_view_fixed` 에서 `x_hn == x_clean`, clean view 에 HN 픽셀 없음, grain 노이즈 경로 사용, (b) 옵션 없이 M6 설정의 배치가 수정 전과 같은 분기를 타는지 확인.
- '대칭' 표현은 "두 clean 계열 view 에 같은 규칙으로 독립 샘플링" 으로 정정.

**C3 (test 계산) — 미수용 (사용자 지시와 충돌), 04 에 올림.**
- 사용자 작업 지시: "스크립트가 test 도 계산하고 출력하므로 로그에서 test 부분을 거르고, 집계 스크립트는 val 만 읽는다." k13.4-bs128 C1 에서도 같은 결정 (계산은 두되 읽지 않음).
- 체크포인트 선택은 val 만 씀 (Codex 확인). 새 실행기 `m6v_ft_only.py` 는 frozen probe 를 부르지 않으므로 S_e·K4_e 에서는 frozen test 가 생기지 않음. M6 계열은 기존 실행기를 그대로 씀.
- 사용자가 원하면 `run_hybrid_ssl.py` 와 `run_ver3_ft_one` 에 `--val_only` (기본 꺼짐) 를 추가할 수 있음 (1 epoch 시험 1회 추가).

**C4 (Q2 에 K4 대비 Scratch·소수 클래스 보호 없음) — 수용, 기준 추가를 제안 (사용자 승인 필요).**
- K4 평균 Scratch 0.668, Q1 통과선은 S + 0.05 ≈ 0.588 → Scratch 를 0.08 잃어도 채택될 수 있음. 동의.
- Q2 에 추가 제안: **Scratch, Near-full, Donut, Random, Loc 각각 K4_e 대비 seed 대응 평균 차 ≥ −0.03.** (Q1 의 seed 별 절대 하한은 그대로)
- Colab M6 의 Near-full 0.8462 가 하한 0.8589 아래라는 점은 사실. 기준은 그대로 둠 (로컬 3 seed 로 판정).

**C5 (Q3 해석 범위) — 수용.**
- Q3 결론은 "M6 설정에서 Twin 항을 켰을 때의 Scratch 차이" 로 한정. Twin 이 HN 에 의존하는지는 이번 범위 밖 (`noHN+noTwin` 은 추가하지 않음). 단계 4 nested 는 탐색 참고.

**빠진 검증 — 수용.**
- 큐 시작 전 대상 인코더 `.pt` 와 `.ckpt` 가 모두 없는지 확인 (`.ckpt` 가 있으면 자동 재개되므로).
- 결과 표에 K4 seed 0 의 SSL 재개 이력 포함.
- 학습량 표기: step 과 함께 원본 웨이퍼 추출 수 · 인코더 입력 view 수 (M6 약 250만 추출 · 998만 view, S 499만 · 998만, K4 500만 · 500만) 를 적음. 연산량은 별도.
- 61–90 평균은 seed 마다 한 값, 대응 차이 세 개를 함께 제시.

## 수정한 최종 계획
1. **코드 (worktree `umm_m6` 만)**: `--hn_view_fixed` 추가, `scripts/m6v_ft_only.py` 추가. 짧은 배치 검사 + `m6v_ft_only.py` 1 epoch 시험.
2. **공통 FT 기준점**: S_e, K4_e × seed 0/1/2 (기존 인코더, FT 만, 약 75분).
3. **단계 1**: M6 × seed 0/1/2 (약 7.5 h) → 멈춤, Q1·Q2 보고.
4. **단계 2·3** (승인 시): M6-noTwin (`--lam_twin 0`), M6-noHN (`--hn_prob 0 --hn_view_fixed`) × 3 seed (약 15 h). 단계 4 nested seed 0 (선택, 2.5 h).

### 판정 기준 (실행 전 고정, val 만)
- **Q1. M6 − S_e**: best val macro 평균 차 ≥ +0.02 / 61–90 평균 차 3 seed 모두 > 0 / Scratch 평균 차 ≥ +0.05 / Near-full·Donut·Random·Loc 평균 차 각각 ≥ −0.03 이고 seed 별 하한 0.8589 / 0.7867 / 0.7987 / 0.6319 이상
- **Q2. M6 − K4_e** (Q1 통과 시, 모두 만족하면 채택): 61–90 평균 차 ≥ +0.005 / best val macro 평균 차 ≥ 0 / **(추가 제안) Scratch·Near-full·Donut·Random·Loc 평균 차 각각 ≥ −0.03**
- **Q3. M6 − M6-noTwin**: Scratch 차 3 seed 모두 > 0, 평균 ≥ +0.05
- **Q4. M6 − M6-noHN**: 61–90 평균 차 3 seed 모두 ≥ 0, 평균 ≥ +0.005
- 기존 경로 S·K4 값은 참고 표로만.
