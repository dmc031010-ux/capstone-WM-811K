## 판정: 수정 후 진행 — 기존 인코더를 재사용하는 12회 짝비교는 목적에 맞다. 새 실행에서 test 평가를 끄고, 판정 범위를 두 라벨 묶음과 고정된 인코더로 명시하라.

라벨 묶음 0의 공통 FT JSON 6개에서 K4−S 평균 차이를 다시 계산했다. **best macro +0.02136, 61–90 평균 macro +0.02882, best Scratch +0.09483**으로 계획과 일치한다. 실제 분할 코드와 캐시 라벨로 재계산한 묶음 0·1·2는 각각 6,919장이고, 클래스별 장수와 교집합 334·339·340장도 계획과 일치한다. val·test와 겹치는 행 인덱스는 0개였다. 인코더 6개를 읽을 수 있었고, seed별 SSL 인덱스 파일에는 각각 고유한 미라벨 웨이퍼 10만 장이 들어 있었다. [라벨 분할과 추출 코드](/C:/Users/annan/umm_m6/wafer/data.py:99) · [기존 공통 FT 결과](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify>) · [K4 SSL 입력 경로](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/k13verify_queue.sh:23>)

## 지적

**C1. [심각도: 중요] 현재 실행기는 새 12회 모두에서 test를 평가하고 저장한다.**

- **문제.** 로그 필터는 화면에 남는 줄만 가린다. val로 best를 고르는 로직은 계획과 일치하며, 확인한 코드에서 test가 체크포인트 선택으로 되돌아가는 경로는 없었다.
- **근거.** 실행기는 `ds.test`용 die 수를 준비한다. 공통 FT 함수는 best를 다시 로드한 뒤 test 추론을 수행하고 `test_argmax`, `test_tuned`를 반환한다. 실행기는 이 결과를 통째로 JSON에 쓴다. 기존 K4 JSON에도 두 필드가 있다. [best 선택](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122) · [test 평가와 반환](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:139) · [JSON 저장](/C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:76) · [기존 K4 JSON](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:287>)
- **제안.** 실행자가 val 전용 옵션을 추가해 test 추론과 저장을 건너뛰게 하라. 학습 루프와 best 선택을 그대로 두고, 짧은 실행에서 `ft.val`과 `ft.history`가 생성되며 test 필드가 없음을 확인하라.

**C2. [심각도: 중요] 합산 평균은 인코더 seed 하나에 얼마나 의존하는지 보여주지 못한다.**

- **문제.** 두 라벨 묶음에서 같은 인코더를 재사용하므로 여섯 짝은 세 인코더 짝을 두 번 평가한 결과다. 묶음 평균과 seed 평균의 분산만 보고하면 특정 묶음에서 특정 seed의 효과가 달라지는 패턴을 놓칠 수 있다.
- **근거.** 묶음 0에서 best Scratch 차이는 seed 0·1·2 순으로 **+0.0763 / +0.1858 / +0.0224**였다. seed 1을 빼면 평균은 **+0.04935**로, 이번 계획의 합산 기준인 +0.05보다 작다. [S·K4 공통 FT JSON](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify>)
- **제안.** 사전 판정 기준은 유지하라. L=1·2의 `K4−S` 2×3 표와 N을 하나씩 제외한 합산 평균을 함께 보고하라. 통과 문구는 **“고정한 split·val과 인코더 세 쌍에서, 라벨 묶음 1·2가 사전 기준을 충족했다”**로 쓰고, 묶음 0은 참고로 표시하라.

**C3. [심각도: 중요] 소수 클래스 경고를 합산 평균에만 적용하면 묶음별 손실이 가려진다.**

- **문제.** 계획의 `−0.03` 경고가 두 묶음 합산 평균에만 적용되면 한 묶음의 하락이 다른 묶음의 상승에 상쇄될 수 있다. 이번 판정의 비교 대상은 S이고, 프로젝트의 소수 클래스 목표는 WaFixMatch 재현값을 기준으로 한다.
- **근거.** 묶음 0의 Near-full에서 K4−S는 **−0.0504 / +0.0222 / +0.0602**였다. 평균은 **+0.0107**이지만 seed 0은 경고선 아래다. val Near-full은 15장이므로 F1과 함께 TP·FP·FN을 볼 필요가 있다. [S seed 0 혼동행렬](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/S_e_lab0_s0_eval.json:38>) · [K4 seed 0 혼동행렬](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:38>) · [기존 프로젝트 test 기준](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/08_test_plan.md:15>)
- **제안.** Near-full·Donut·Random·Loc의 경고를 **묶음별 3-seed 평균**과 합산 평균에 모두 적용하라. Near-full과 Scratch는 best의 TP·FP·FN과 61–90 epoch F1 평균도 보고하라. 이번 판정은 S 대비 val 재확인에 한정하라.

**C4. [심각도: 중요] 경로와 장수만 확인하면 실제 실험 입력이 고정됐는지 알 수 없다.**

- **근거.** JSON의 `enc_ckpt`와 `label_seed`는 인자를 그대로 기록한다. 라벨 묶음 0·1·2 모두 6,919장이라 장수로는 묶음을 구별할 수 없다. 인코더 로더는 `strict=False`로 읽고 누락·초과 키의 개수만 출력한다. 기존 6회 로그는 모두 `missing=2, unexpected=0`이었다. 실행기 `7e3139f`와 공통 FT 함수 `af177ef`의 현재 해시는 기존 패치 기록과 일치했다. [실행기](/C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:76) · [인코더 로더](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:58) · [기존 로드 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify_K4_e_s0.log:1>) · [기존 코드 패치](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/m6verify_code_vs_cf81fb0.patch:1>)
- **제안.** 실행 직전에 인코더 6개의 파일 해시와 라벨 인덱스 배열 해시를 기록하라. 각 묶음 내 S·K4의 인덱스 해시가 같은지 확인하고, 로드 시 누락 키가 `fc.weight`, `fc.bias`뿐이며 초과 키가 없음을 검사하라. 기존 JSON에는 인코더 해시가 없어 당시 파일과 현재 파일의 바이트 동일성은 확인하지 못했다.

## 빠진 대조군·검증

- **추가 SSL 대조군은 이번 질문에 필요 없다.** 같은 L·N의 S가 직접 대조군이다. 기존 K4와 S의 SSL 배치·step 차이와 K4 seed 0의 재개 이력은 그대로 보고하라. 이 설계는 두 설정의 비교를 뒷받침한다. [SSL 조건표](</C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/05_result.md:15>) · [K4 seed 0 재개 로그](</C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>)
- 집계 입력은 `ft.history`와 `ft.val.all`로 고정하라. 매 회 epoch 배열이 정확히 `1…90`인지, `best_epoch`가 val macro 최고값이 처음 나온 epoch인지, `ft.val.all.macro_f1`이 그 값과 일치하는지 확인하라. 기존 6개 JSON은 이 검사를 통과했다. [history와 best 선택 코드](/C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122)

파일은 수정하지 않았으며, 새 FT나 test 평가는 실행하지 않았다.