# 04 결정: y13 (HF), seed 0 탐색

사용자 (2026-12-25): "응 셋 다 그대로 승인, y13 학습 시작해줘"

## 승인 내용 (03 의 "사용자 결정이 필요한 것")
1. **C1**: FT 실행기 `umm_m6/scripts/m6v_ft_only.py` 를 그대로 쓴다. test 값은 읽거나 보고하지 않는다. 로그에서 `test`/`tst` 줄 제거, 집계는 `ft.history`·`ft.val.all` 만. 실행 명령에 `--cache`·`--dies` 포함.
2. **C2**: 한 축만 > 96 인 웨이퍼를 축별로 처리하는 `ChipIndex` 변경을 승인 (지시서 문구 "h 또는 w > 96 이면 픽셀 = 칩" 대신). 두 축 모두 > 96 이면 픽셀 = 칩.
3. **C5**: 판정 A/B/C 는 지시서 그대로. 소수 5 클래스가 K4 s0 대비 0.05 넘게 떨어지면 보고 표시만 추가 (판정 밖).

## 그 밖에 03 대로 진행
- C3: val 진단에 단순 기준 R (반경), D (거리, τ 2/4/8) 를 같은 마스크로 채점 (진단용).
- C4: Scratch 제외 주장 철회 (val Scratch 유지율 100%).
- C6: 체크포인트에 RNG·history 저장, `resumed_from` 기록. 빈 상태에서 새로 시작.
- 앙상블: K4·y13 단독 val macro, 확률 평균 val macro·클래스별 F1, 오분류 겹침 수 (참고값).

## 판정 (고정, seed 0 val)
- A: best ≥ 0.8400 이고 61–90 ≥ 0.8094 → 3 seed 확인
- B: A 는 아니지만 61–90 > 0.7889 이고 Scratch (best) > 0.547 → k13.4 와 결합 검토
- C: 그 외 → 멈추고 보고
- 결과를 본 뒤 숨김 비율, 구조, 기준을 바꾸지 않는다. 결과는 "seed 0 탐색값" 으로만 쓴다.

## 코드 상태
- worktree `C:/Users/annan/umm_hf` (브랜치 `y13hf` @ `b5fe8ef`), 새 파일 `scripts/hidden_fail.py` 만. 사전 검사 `hf_precheck.json` all_ok true (C2·C6 수정 후 재실행).
