## 판정: 수정 후 진행 — seed 1·2의 K4 비교는 성립하지만, SSL 명령이 test 미접근 조건을 어기고 Scratch 판정의 정밀도와 SSL 재개 처리도 실행 전에 고정해야 한다.

## 지적

**C1. [심각도: 중요] `--ssl_only`에서도 test 웨이퍼의 die 수를 읽는다**

- **문제:** 계획의 SSL 명령은 실재하는 `--dies` 파일을 넘긴다. 코드는 `dies[ds.test]`를 실행한 뒤에야 `--ssl_only` 분기로 들어간다. test 추론이나 점수 계산으로 이어지지는 않지만, 계획의 “test를 읽지도 않는다”는 조건과 충돌한다. FT의 `--no_test`는 test die 인덱싱과 test 추론을 모두 건너뛴다. [SSL의 die 인덱싱](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1488) · [SSL 조기 반환](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1521) · [FT 입력 분기](C:/Users/annan/umm_y16/scripts/m6v_ft_only.py:52) · [FT 평가 분기](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:176)
- **제안:** SSL에만 `--dies ""`를 넘겨 해당 블록을 건너뛰어라. 이 블록의 결과는 `pretrain_k13`에 전달되지 않는다. z 생성과 FT에는 기존 die 파일 인자를 유지하라. 공용 `WM811K` 초기화는 전체 라벨 캐시를 로드하고 고정 분할 인덱스를 구성하므로, 그 초기화까지 금지하는 조건이라면 현재 무수정 명령으로는 충족할 수 없다. 실행 전에 허용 범위를 명시하라. [SSL 호출부](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1513) · [WM811K 초기화](C:/Users/annan/umm_y14/wafer/data.py:89)

**C2. [심각도: 중요] Scratch 통과 기준에 쓰는 history는 이미 반올림돼 있다**

- **문제:** 기준 3은 61–90 Scratch 평균 차가 `≥ 0`인지 판정하며 “반올림 전 값”을 요구한다. 실제 FT 코드는 epoch별 클래스 F1을 소수점 넷째 자리로 반올림한 뒤 history에 저장한다. 두 arm의 평균 차가 0에 가까우면 반올림으로 부호나 동률 여부가 달라질 수 있다. best 체크포인트의 혼동 행렬로는 나머지 epoch의 원값을 복원할 수 없다. macro F1에는 이 문제가 없다. [지표 계산](C:/Users/annan/umm_y16/run_spwnet_bench.py:61) · [history 저장](C:/Users/annan/umm_y16/scripts/eval_ver3_ft.py:143) · [y17 기준 3](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/01_proposal.md:63>)
- **제안:** 기존 K4 JSON을 그대로 쓸 경우, 기준 3을 “history에 저장된 4자리 Scratch F1의 평균 차”로 사전 명시하라. 평균을 출력용으로 반올림하기 전에 판정하고, `|Δ| ≤ 0.0001`이면 원래 F1 차의 방향은 불확실하다고 표에 표시하라.

**C3. [심각도: 중요] SSL 재개가 발생한 seed를 판정에 넣을지 정해 두어야 한다**

- **문제:** K4 seed 1·2 로그는 각각 새 SSL 학습으로 시작해 재개 없이 50 epoch를 완료했다. y17은 재개가 발생하면 기록만 남긴다. SSL 체크포인트는 모델·optimizer·scheduler·scaler를 복원하지만 Torch 난수 상태는 저장하지 않는다. 재개 시 NumPy의 배치 순열만 이전 epoch 수만큼 진행하므로, 동일한 합성 증강 궤적이 이어진다고 볼 수 없다. [K4 seed 1 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s1.log:1>) · [K4 seed 2 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s2.log:1>) · [재개 코드](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:910) · [체크포인트 저장](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1097)
- **제안:** 재개가 감지된 seed는 판정에 넣기 전에 중단·보고하도록 규칙을 고정하라. 재실행한다면 충돌하지 않는 새 경로에서 같은 seed를 처음부터 돌리는 조건을 미리 정하라.

**C4. [심각도: 경미] z 재현 검사에서 NaN과 실제 제외 마스크를 명시해야 한다**

- **문제:** 기존 seed 0 NPZ를 직접 확인했다. 7개 필드가 모두 100,000행이고 `idx`도 subset과 순서까지 일치한다. `z > 3`은 22,024건이며 `z`에는 NaN이 5,346건 있다. 일반적인 배열 동등 비교는 같은 위치의 NaN도 불일치로 처리한다. 또 생성 CLI가 `z>3`으로 표시하는 수치는 `eligible` 기반이고, SSL은 `z > 3` 마스크를 직접 사용한다. seed 0에서는 두 집계가 같았지만 코드상 집계 조건은 다르다. [z 계산](C:/Users/annan/umm_cleanbg/scripts/clean_bg.py:69) · [CLI 집계](C:/Users/annan/umm_cleanbg/scripts/clean_bg.py:147) · [SSL 제외 마스크](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:928)
- **제안:** `z`는 NaN 위치와 유한 값의 일치를 검사하고, `idx` 및 SSL이 실제 쓰는 제외 마스크도 원소별로 비교하라. seed 1·2 큐 로그에는 실제 제외 건수와 분모를 남겨라.

**C5. [심각도: 중요] 통과하더라도 소수 클래스별 손실이 평균에 가려질 수 있다**

- **문제:** 현 기준은 한 seed의 Scratch 하락을 다른 seed의 상승으로 상쇄할 수 있고, 나머지 소수 클래스는 보고 항목에만 있다. y14 const seed 0의 Loc best F1은 `0.7599 → 0.7169`로 `−0.0430`이었다. warmcos에서도 같은 하락이 생긴다는 근거는 없지만, 이번 보고에서 확인할 이유는 충분하다. [y14 클래스별 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/05_result.md:72>) · [y17 판정 기준](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y17/01_proposal.md:61>)
- **제안:** 세 기준을 후속 검증 후보 선별용으로 유지하되, 각 소수 클래스의 seed별 차이와 최악 seed 차이를 best 및 61–90에 모두 표기하라. 후속 실험 진입 자체에 클래스별 제한을 걸 의도라면 val 기준을 실행 전에 별도로 고정하라. 프로젝트의 `−0.03`은 WaFixMatch 대비 **test** 목표이므로 비교 대상과 분할이 다른 이번 판정에는 그대로 적용할 수 없다.

## 빠진 대조군·검증

- **같은 seed의 K4 warmcos 대조군은 충분하다.** K4 JSON에서 두 seed 모두 `label_seed=0`, 라벨 6,919장, warmcos 90 epoch, `no_test=true`를 확인했다. 61–90 macro F1은 seed 1 `0.845899`, seed 2 `0.845478`이다. K4 SSL 기록의 subset 경로도 계획과 일치한다. 현재 subset 배열에서 각 100,000개 인덱스가 중복 없이 전부 미라벨이고, seed 0과의 교집합이 각각 15,632개와 15,502개임을 확인했다. 실행 전에는 파일 존재 확인에 더해 이 조건과 K4 JSON의 seed·인코더·history를 함께 검사하라. [K4 warmcos seed 1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s1_eval.json:5>) · [K4 warmcos seed 2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y16/K4_wc_lab0_s2_eval.json:5>) · [K4 SSL 실행 큐](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/k13verify_queue.sh:17>)
- **seed 0을 판정에서 빼는 데 동의한다.** y14 const의 61–90 차이 `+0.003535`와 warmcos JSON에서 다시 집계한 seed 0의 `+0.007820` 및 best `+0.007281`을 확인했다. seed 1·2도 동일한 validation 분할과 라벨 묶음을 쓰므로, 통과 결론은 계획대로 다른 라벨 묶음에서 확인할 가치가 있다는 수준이다. [y14 최종 판정](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/07_final.md:4>) · [y16 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y16/y16_verdict.txt:35>)
- **코드 고정 상태를 확인했다.** 네 파일의 SHA-256이 계획과 일치했고, `umm_y14`는 `b5fe8ef`에서 `scripts/run_k13_ssl.py`만 수정된 상태였다. 저장된 패치와 현재 diff는 `index` 줄을 제외하고 일치했다. 파일은 수정하지 않았으며, seed 0 z 재계산과 학습은 실행하지 않았다. [저장된 y14 패치](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_code_vs_b5fe8ef.patch>)