# 04 결정: y14 (k13.4 + --die_sep), seed 0 탐색

사용자 (2026-12-25): "응 ssl_only로 생략하고, 5%는 검사 보고 정할게. test 열어보지도 마" → 검사 뒤 "응 그대로 두고 y14 학습 시작해줘"

## 결정
- C2: `--ssl_only` 사용 (frozen probe·기존 경로 FT 생략). 큐 `SSL_ONLY=1`.
- C5: 합성 Scratch 웨이퍼 음성 중 모순 픽셀 1.03% (< 5%) → 지시서대로 손실에 그대로 둔다.
- test 값·필드는 열지 않는다. 로그 `test`/`tst` 줄 제거, 집계는 `ft.history`·`ft.val.*` 만, 구간 분석은 val 예측만.
- 가중치 0.5, z > 3 제외 (die_sep BCE 항만), 판정 기준은 지시서 그대로. 결과를 본 뒤 바꾸지 않는다.

## 판정 (고정, `runs/m6verify/K4_e_lab0_s0_eval.json` 대비, 반올림 전 값)
1. 61–90 평균 val macro 차 ≥ +0.005
2. best val macro 차 ≥ −0.005
3. 61–90 평균 Scratch 차 ≥ 0
- 모두 만족 → 3 seed 확인 (짝지은 K4 OFF 포함). 미달 → 멈추고 보고. "seed 0 탐색값".

## 실행
- `bash debate/y14/y14_queue.sh` (SSL → 판정용 FT → val 구간 분석 → 배경 바꾸기 시험). 사전 검사 `y14_precheck.json` all_ok true.
