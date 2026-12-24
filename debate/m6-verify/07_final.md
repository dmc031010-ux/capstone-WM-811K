# 07 최종 (m6-verify)

## Codex 결과 검토 (06): "해석 타당"
- Q1·Q2 미충족, Q3 충족을 val 재계산으로 확인. K4 유지 결정 타당.
- R1 (중요) "Twin 은 필수" → 관측 범위로 좁힘. **반영**: "실행한 M6 설정에서 Twin 을 켰을 때 val Scratch F1 이 3 seed 모두 크게 올랐음" 으로 수정, HN 의존성·원인 특징은 판정 불가로 명시.
- R2 (중요) Near-full·Random 손실은 best 체크포인트 값 → **반영**: 61–90 평균 클래스별 F1 표 추가. Random 은 후반 평균 차 ≈ 0, Near-full 손실은 s0 에 집중, K4_e 대비 Scratch 는 후반 평균에서 3 seed 모두 −0.03 수준 열세임을 적음. 사전 판정은 바꾸지 않음.
- R3 (중요) Scratch 혼동 방향 누락 → **반영**: Scratch→none, Scratch→Loc, none→Scratch 표 추가.
- R4 (경미) M6 s0 frozen test 한 줄 노출 → 05 의 예외 기록 유지.

## 결론
- **M6 (실행한 설정) 미채택.** Q1 (S_e 대비) 사전 기준 미충족: best 평균 +0.008 (< +0.02), Near-full s0·s1 하한 미달, Random 평균 −0.031. Q2 (K4_e 대비) 참고 계산도 미충족.
- **5% 최종 후보: K4 (k13.4, FT 배치 256) 유지.**
- **Q3 충족**: 실행한 M6 설정에서 Twin 항을 켰을 때 val Scratch F1 +0.383 / +0.227 / +0.306 (평균 +0.305).
- 공통 FT (`run_ver3_ft_one`) 로 다시 FT 한 S_e·K4_e 는 기존 FT 경로 값과 평균 0.002 이내.
- 한계: 라벨 묶음 하나, val split 하나 (앞선 선택에도 쓰인 split), 팔마다 SSL step·추출 수가 다름. Q4 (HN 효과) 미실행.

## 남은 일
- K4 최종 test 보고 (k13.10-verify `08_test_plan.md`, 사용자 승인 대기): test macro F1 > 0.79497, 소수 5개 클래스 각 하한 확인.
