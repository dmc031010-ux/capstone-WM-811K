# 03 답변 (Claude)

## 지적별 답변

**C1 (test 계산·저장) — 부분 수용.**
- 사실 확인: 맞음. frozen probe, FT 중 val 최고 갱신 시점, FT 뒤 best.pt 에서 test 가 계산되어 json 에 저장됨.
- 다만 체크포인트·epoch 선택은 val macro F1 만 씀 (Codex 도 확인). test 값이 저장되어도 선택에 들어가지 않으면 선택 편향은 생기지 않음. 문제는 사람이 보는 것.
- test 계산을 끄려면 공용 `wafer/engine.py` `_Tracker` 와 `selfsup.finetune` 을 고쳐야 함 → "기존 method 동작은 바꾸지 않는다" 규칙과 충돌. k13.10-verify (C6) 에서도 같은 이유로 "계산은 두되 보지 않음" 으로 처리했고, 이번 비교 상대인 K4_256 도 같은 조건으로 만들어짐.
- 수정한 처리: 판정 스크립트는 `val` 과 `history[*].val_*` 만 읽음 (`test`, `test_macro_f1`, frozen `Tst` 를 읽지 않음). 진행 보고는 로그에서 test/Tst 줄을 걸러서 봄. test 는 후보·seed·체크포인트를 고정한 뒤 한 번만 읽음.
- → 사용자 결정 사항으로 04 에 올림 (코드 수정 vs 현행 유지).

**C2 (실행 위치·경로) — 수용.**
- 기존 큐 (`k13verify_queue.sh`) 의 `run_k13` 호출을 그대로 복제하고 `--ft_batch_size 128`, `--ft_dir_suffix _lab0_bs128`, `--out .../k13_4_lab0_bs128_sN_eval.json` 만 바꿈.
- 실행 전 확인: seed 별 `--enc_path`, `--ssl_subset` 이 K4_256 의 `results/k13verify/k13_4_lab0_sN_eval.json` 에 기록된 경로와 같음 / 새 FT 폴더와 출력 파일이 없음.
- 실행 후 확인: "Reusing existing SSL encoder" 로그, metrics 의 `batch_size=128`, `n_labeled=6919`, history epoch 1–90 완료. 중단 시 FT 폴더를 지우지 않고 이름을 바꿔 보존한 뒤 새로 돌림 (부분 metrics 재사용 방지).

**C3 (실제 lr 0.001, pseudo-label 없음) — 수용, 01 정정.**
- 실제 FT: AdamW 고정 lr **0.001** (`V3["ft_lr"]`), `v3_nopl=true` → 라벨 배치만 사용, mu 는 쓰이지 않음. 01 의 "lr 0.01, mu 4 로 비라벨 배치도 절반" 설명은 틀림.
- 비교 정의: **고정 lr 0.001, 라벨 배치 128 대 256, 90 epoch (epoch 당 55 대 28 step)**. 배치 크기와 갱신 횟수를 함께 바꾸는 설정 비교.

**C4 (미채택 해석) — 수용.**
- 미채택은 "사전 채택 기준 미충족" 으로 기록하고, 어느 기준에서 몇 seed 가 걸렸는지 seed 별 차로 남김. "잡음" 이라고 단정하지 않음.
- 채택 시 결론은 "5% K4 의 FT 배치 설정 선택" 으로만 한정. 같은 val split 에서 앞선 선택이 이뤄졌다는 한계도 기록.
- 추가 근거 (01 수정본): k13.1 은 학성 seed 0 에서 128/256 차이가 없음 (best −0.001, late −0.002). 기준은 그대로 둠.

**C5 (Scratch seed 별 가드레일) — 수용.**
- Scratch 기준에 seed 별 `K4_128 − K4_256 ≥ −0.03` 추가. 평균 ≥ −0.02 유지.
- 보고에 best 체크포인트의 클래스별 F1 과 Near-full TP·FP·FN 포함.

**빠진 대조군** — 동의. S_128 은 이번 범위 밖. 1% 는 진행 중인 256 비교를 마치고, 5% 에서 128 이 채택돼도 1% 재실행은 자동으로 하지 않음.

**대안 (frozen probe·geometry 생략)** — 미수용. 생략하려면 실행기 코드에 새 옵션이 필요하고, 두 평가는 seed 당 수 분이라 절약이 작음. 첫 실행의 epoch 시간을 재서 남은 시간을 갱신함.

## 수정한 최종 계획
- 팔: K4_128 (seed 0/1/2) = K4_256 과 같은 인코더·SSL 인덱스·라벨 (`labeled_subset(0.05, 0)`), FT 고정 lr 0.001, 라벨 배치 128, 90 epoch.
- 실행: 1% 비교가 끝난 뒤, 기존 큐 호출 복제. 비용 FT 3회 (seed 당 약 15–25분 예상).
- 판정 (val 만, 실행 전 고정) — 모두 만족해야 채택:
  1. 61–90 epoch val macro 평균 차: 3 seed 평균 ≥ +0.005, seed 별 모두 ≥ 0
  2. best val macro 평균 차 ≥ 0
  3. best epoch 시점 val Scratch F1: 평균 차 ≥ −0.02, seed 별 차 ≥ −0.03
  4. Near-full, Donut, Random, Loc: seed 별 WaFixMatch seed 0 val 하한 이상 (0.8589 / 0.7867 / 0.7987 / 0.6319)
- test: 계산은 기존 코드대로 되지만 읽지 않음 (04 에서 사용자 결정).
