## 판정: 수정 후 진행 — 12회 짝비교는 질문에 맞지만, 현재 사전 점검은 올바른 라벨 묶음도 `FAIL`로 판정하며 큐는 그 실패를 막지 못한다.

## 지적

C1. **[심각도: 치명] 라벨 해시 계산 방식을 맞추고 사전 점검을 큐의 시작 조건으로 걸어야 한다.**

- **문제** — 기존 manifest는 인덱스를 정렬하고 `int64`로 변환한 뒤 해시한다. y20은 반환 순서 그대로 해시한다. 큐는 사전 점검의 성공 여부와 별개로 시작할 수 있다.
- **근거** — `umm_y16`의 실제 분할·표본 추출 코드로 다시 계산했다. 묶음 1·2의 원순서 해시는 각각 `484e03f48114…`, `713c5eb57a1f…`이고, 정렬한 `int64` 해시는 manifest의 `16e1693da310…`, `2afd667cdad7…`와 정확히 일치한다. 두 묶음 모두 6,919장이며 val·test와 교집합은 0이다. 인코더 6개의 해시와 수정 시각, FT 스크립트 2개의 해시도 일치했다. 기존 y20 사전 점검 로그는 코드 해시 확인에서 끝나며 `all_ok` 기록이 없다. [기존 해시 계산](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/ls_precheck.py:22>), [y20 해시 계산](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_precheck.py:20>), [사전 점검 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_precheck.log:7>), [큐 시작 검사](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_queue.sh:12>)
- **제안** — 검증용 해시만 기존 형식에 맞추고 FT에 전달하는 인덱스 순서는 유지한다. 큐가 지정된 Python311로 사전 점검을 실행하고 성공한 경우에만 FT를 시작하도록 한다. 재개 시에도 입력 검증을 반복하고, 출력 검사는 재개 상태에 맞춰 적용한다.

C2. **[심각도: 중요] 재개 로직이 결과 JSON의 존재를 완료로 간주한다.**

- **문제** — JSON 기록 중 중단되면 재개 시 파싱 오류로 큐가 멈춘다. 반대로 유효한 JSON이 있으면 이전 실행의 `exit=0`과 로드 로그를 확인하지 않고 건너뛸 수 있다. 사후 검사는 last 모델과 val 확률 파일만 확인하므로 best 모델이 없어도 통과한다.
- **근거** — 러너는 최종 경로에 `json.dump`로 바로 쓰고, 큐는 JSON이 있으면 `post`만 실행한다. 신규 실행의 덮어쓰기 검사도 best·JSON·기본 로그만 열거한다. [JSON 저장](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:97), [사후 검사](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_queue.sh:22>), [재개 분기](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/y20_queue.sh:31>), [best 모델 경로](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:105)
- **제안** — 정상 종료, 로드 로그, JSON 검사, best·last·val 확률 파일 확인이 모두 끝난 뒤 회차별 완료를 기록한다. 재개는 이 기록을 기준으로 하고, 기록이 없는 회차는 기존 계획대로 `_r2`에서 한 번만 다시 실행한다.

C3. **[심각도: 중요] 소수 클래스 경보를 6쌍 평균에만 걸면 실제 하락이 가려진다.**

- **문제** — 같은 클래스라도 묶음이나 seed에 따라 방향이 달라진다. 또한 이번 경보의 비교 기준은 공통 FT의 S에 대한 val 차이다. 프로젝트 목표는 WaFixMatch 재현값에 대한 test 차이이므로 이번 경보로 그 목표의 충족 여부를 판정할 수 없다.
- **근거** — 고정 lr 원본 JSON에서 L1·s2의 best Near-full은 K4−S **−0.0756**, L1·s0의 61–90 평균 Random은 **−0.0515**였다. 두 값 모두 각각의 L1·L2 통합 평균에서는 −0.03 경보에 걸리지 않는다. y16에서도 s0의 61–90 평균 Random 차가 **−0.0317**이었다. [고정 lr 결과표](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:49>), [고정 lr 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/label_subset/K4_e_lab1_s0_eval.json>), [y16 원본 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s0_eval.json>)
- **제안** — 계획대로 별도 경보를 유지하되, 클래스마다 6쌍 평균과 묶음별 평균, −0.03 미만인 개별 쌍을 함께 적는다. best는 각 팔에서 **val macro로 선택한 체크포인트의 argmax F1**, 후반 값은 **61–90 epoch의 클래스 F1 평균**으로 명시한다.

C4. **[심각도: 중요] `유지됨`의 범위를 두 묶음의 평균으로 명시해야 한다.**

- **문제** — 현재 규칙은 한 묶음의 macro 차가 +0.0001이고 다른 묶음이 +0.0159여도, Scratch 조건을 충족하면 `유지됨`이다. `부분 유지`도 macro 차이 크기 기준에서 탈락한 경우와 Scratch가 하락한 경우를 같은 이름으로 묶는다.
- **근거** — 원본 JSON을 재집계한 결과, 고정 lr의 L0·L1·L2 후반 macro 차는 각각 **+0.028821 / +0.019464 / +0.042938**이다. y16의 L0 세 쌍은 **+0.017613 / +0.013304 / +0.017343**, 평균 **+0.016087**이다. 따라서 +0.008은 y16 평균의 약 절반이라는 설명과 맞는다. 적용 단위는 L1·L2 통합 평균이다. [y20 판정 규칙](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y20/01_proposal.md:22>), [고정 lr 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:49>), [y16 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/05_result.md:19>)
- **제안** — 임계값은 사전 고정하고, 결론은 ‘L1·L2의 평균 우위 유지’로 쓴다. 조건 1–3의 통과 여부와 L1·L2의 6쌍 중 양수인 쌍 수를 함께 보고한다. 같은 인코더 seed 하나를 양쪽 묶음에서 동시에 뺐을 때 평균 차의 부호가 바뀌는지도 기술하면, 추가 학습 없이 특정 인코더 쌍에 대한 의존도를 확인할 수 있다.

## 빠진 대조군·검증

- **12회 비교 설계에 동의한다.** 같은 라벨 묶음·seed의 S/K4에 공통 FT를 적용한다. 러너는 `split_seed=0`에서 라벨을 뽑고, `--no_test` 분기는 test 추론 전에 반환한다. y20 질문에 필요한 대조군은 이미 있다. [FT 러너](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:46), [평가 분기](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)
- 최종 집계에서 저장된 `val_idx`가 y16 및 같은 쌍의 두 팔과 일치하는지 확인한다. `lr_end`가 같아도 현재 스케줄러는 `GradScaler`가 optimizer 업데이트를 건너뛴 경우에도 전진하므로, LR 검사는 스케줄 일치의 근거로 사용한다. [업데이트 루프](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:132), [val 인덱스 저장](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:170)
- 고정 lr과 warmcos의 차이는 동일 인코더·묶음·seed별로 나란히 기술한다. 고정 lr은 이전 코드에서 실행했고 y16의 코드 동등성 확인은 56 step이었다. 스케줄 변경의 효과 크기까지 결론에 넣으려면 같은 환경의 90 epoch 대조가 필요하다. [고정 lr 실행 기록](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/label-subset/05_result.md:4>), [y16 비교 한계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/05_result.md:89>)

파일은 수정하지 않았다. 기존 사전 점검 스크립트는 JSON을 쓰므로 실행하지 않았고, 실제 데이터 코드로 라벨 인덱스를 재계산해 읽기 전용으로 검증했다.