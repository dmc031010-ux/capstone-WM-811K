# 03 답변: y16 Codex 비판 (02) 에 대한 대응

02 판정 "수정 후 진행", 치명 지적 없음. 판정 기준 (A·B) 은 지시문대로 바꾸지 않는다. 실행 목록 (warmcos 7회) 도 바꾸지 않는다.

| # | 심각도 | 대응 | 반영 위치 |
|---|---|---|---|
| C1 | 중요 | **반영 (큐), 재실행은 하지 않음.** 큐가 작업 디렉터리 `umm_y16`, `--cache --dies --enc_path --seed --label_seed 0 --ft_epochs 90 --schedule warmcos --no_test --save_extra` 를 모두 명시하고, 수정 후 코드 해시 (`m6v_ft_only.py` `b4efe8d4…11eb`, `eval_ver3_ft.py` `ca4b6946…a4bd`), 인코더 존재, 출력 부재를 확인한다. 각 실행 뒤 seed·라벨·epoch 1–90·인코더 경로·`schedule`·`no_test`·test 필드 없음·last/probs 파일·epoch 1/5/6/45/90 의 `lr_end` 를 기록·확인한다 (epoch 5→6 warmup 전환을 실제 90 epoch 실행에서 확인). **K4 s0 const 90 epoch 재실행은 하지 않는다**: 지시문의 실행 목록을 바꾸게 되고, const 경로는 함수 단위로 기존 코드와 손실·가중치가 완전히 같음을 확인했으며, 기존 const 결과도 같은 runner 설정 (TF32, `benchmark=True`) 에서 나왔다. 비결정성 때문에 재실행이 과거 이력과 bit 단위로 같지는 않을 것이라는 점은 한계로 적는다. 스케줄러는 GradScaler 가 갱신을 건너뛴 step 에도 전진한다 (배치 시도 단위). y11 이 쓴 `selfsup.finetune` 도 `scaler.step(opt); scaler.update(); sched.step()` 로 같다. | `y16_queue.sh`, 05 한계 |
| C2 | 중요 | **보고에 추가, 판정은 그대로.** 후반 SD (seed 별, 감소 여부), 10 epoch 구간 평균, 후반 중앙값, epoch 90 점수를 05 에 적는다. 판정 A 에 SD 조건을 넣지 않는다 (지시문 고정). | 05 |
| C3 | 중요 | **보고에 추가.** seed 별 K4 (warmcos − const), S (warmcos − const), 두 효과의 차이, K4−S 격차 (const 대비) 를 적는다. B 는 순위 유지 여부만 답한다. S 하락 허용 폭은 판정에 넣지 않고 수치로 보고한다. | 05 |
| C4 | 중요 | **반영.** A3 의 best Scratch F1 은 반올림된 `per_class_f1` 대신 양쪽 `ft.val.all.confusion` 의 TP·FP·FN 으로 다시 계산한다. 61–90 평균은 history 의 클래스별 F1 (넷째 자리 반올림) 을 쓴다 (판정 A1·B 는 macro 로, macro 는 반올림 없음). seed 별 Scratch 차와 소수 5개 클래스 최악 하락을 보고한다. const 대비 val 하락은 WaFixMatch 대비 test 허용폭과 섞지 않는다. | `y16_verdict.py`, 05 |
| C5 | 경미 | **고침.** `--no_test` 일 때 `dies_test=None` (test 인덱스로 die 표를 자르지 않음). 함수 (`run_ver3_ft_one`) 는 그대로라 사전 검사 결과는 유효하고, 큐 사후 확인이 실제 CLI 경로를 검증한다. | `m6v_ft_only.py` |
| 보고 범위 | — | best 는 `ft.val.all`, 마지막은 history epoch 90 (warmcos 는 `last_val` 도 있음). 혼동 비교는 best 기준으로 none→Scratch, none→Edge-Loc, Scratch→none, Scratch→Loc. | 05 |
| 대안 | — | y14 s0 대신 K4 s0 const 재실행: 지시문의 실행 목록이라 바꾸지 않는다 (C1). | — |

## 사전 검사 (`y16_precheck.json`, all_ok true) — 01 참조. C5 수정은 CLI 한 줄이라 함수 검사에 영향 없음.
