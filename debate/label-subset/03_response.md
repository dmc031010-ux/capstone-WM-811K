# 03 답변 (Claude)

## 지적별 답변

**C1 (실행기가 test 를 평가·저장) — 미수용 (사용자 지시와 충돌), 04 에 올림.**
- 사용자 작업 지시: 실행기 `m6v_ft_only.py` 를 "수정 없이 사용", "새 실행의 test 값은 읽지 않는다. 로그에서 `Test`, `Tst` 가 든 줄을 거르고 집계는 val 만 읽는다." val 전용 옵션을 넣으려면 `run_ver3_ft_one` 또는 실행기를 고쳐야 하므로 지시와 충돌. m6-verify C3 에서도 같은 결정 (계산은 두되 읽지 않음).
- Codex 확인대로 test 는 체크포인트 선택에 쓰이지 않음. 집계 스크립트는 `ft.history`, `ft.val.all` 만 열고 `test_argmax`, `test_tuned` 키는 접근하지 않음.
- 사용자가 원하면 val 전용 옵션 (기본 꺼짐) 추가 + 1 epoch 시험을 할 수 있음.

**C2 (합산 평균의 인코더 seed 의존) — 수용 (보고 추가, 기준 불변).**
- 사전 판정 기준은 그대로.
- 보고 추가: L=1·2 의 K4−S 2×3 표 (best, 61–90, Scratch), 학습 seed N 을 하나씩 뺀 합산 평균 (4쌍 평균 3개).
- 통과 시 문구: "고정한 split·val 과 인코더 세 쌍에서, 라벨 묶음 1·2 가 사전 기준을 충족했다". 묶음 0 은 참고로 표시.

**C3 (소수 클래스 경고가 합산 평균에만 적용) — 수용 (판정 외 표시 확대).**
- Near-full·Donut·Random·Loc 경고 (−0.03 보다 나쁨) 를 묶음별 3-seed 평균과 합산 평균 모두에 적용. 판정에는 넣지 않음.
- Near-full·Scratch 는 best 체크포인트의 TP·FP·FN 과 61–90 epoch 평균 F1 도 보고.
- 결론은 S 대비 val 재확인에 한정 (WaFixMatch 기준과는 별개).

**C4 (입력 고정 확인) — 수용.**
- 큐 시작 전 (CPU, 학습 없음): 인코더 6개 sha256, 라벨 묶음 1·2 인덱스 배열 (정렬 후) sha256 을 큐 로그와 `inputs_manifest.json` 에 기록.
- 같은 검사에서 인코더 6개를 `_build_resnet18_encoder` 에 `strict=False` 로 넣어 누락 키가 정확히 `{fc.weight, fc.bias}`, 초과 키 0 인지 확인. 어긋나면 시작하지 않음.
- 실행 후: 로그의 `missing=2, unexpected=0` 확인 추가. 라벨 인덱스 해시는 실행기가 기록하지 않으므로 사전 기록으로 대신함 (같은 코드·같은 seed 면 같은 배열; 같은 L 의 S·K4 는 같은 `labeled_subset(0.05, L)` 호출).
- 기존 묶음 0 JSON 에는 인코더 해시가 없어 당시와 현재 파일의 바이트 동일성은 확인 불가 — 한계로 적음. (인코더 파일은 m6-verify 이후 덮어쓴 적 없음; 수정 시각을 manifest 에 함께 기록.)

**빠진 검증 — 수용.**
- 집계에서 매 회: epoch 배열 = 1…90, `best_epoch` = val macro 최고값이 처음 나온 epoch, `ft.val.all.macro_f1` = 그 값. 실패하면 집계 중단.

## 수정한 최종 계획
1. 사전 검사 (CPU): 인코더·라벨 해시 manifest, 인코더 키 검사, 출력 없음, 충전기·GPU 확인.
2. FT 12회: L=1 (S s0–2, K4 s0–2) → L=2. 실행기 수정 없음. 로그에서 `test`/`tst` 줄 제거.
3. 매 회 사후 확인: `n_labeled=6919`, `label_seed=L`, `enc_ckpt` 경로, history 1–90, 로그 `missing=2, unexpected=0`.
4. 집계 (val 만): 판정 + 2×3 표 + seed 하나 뺀 평균 + 묶음별·합산 소수 클래스 경고 + Near-full·Scratch TP/FP/FN·후반 F1 + 변동 분해.

### 판정 기준 (01 그대로, 실행 전 고정)
1. label_seed 1, 2 각각: 3 seed 평균 차 best macro > 0, 61–90 평균 > 0, Scratch > 0
2. 6쌍 합산 평균 차: best macro ≥ +0.01, 61–90 ≥ +0.015, Scratch ≥ +0.05
- 모두 만족 → "다른 라벨 묶음에서도 유지됨", 아니면 "사전 기준 미충족".
