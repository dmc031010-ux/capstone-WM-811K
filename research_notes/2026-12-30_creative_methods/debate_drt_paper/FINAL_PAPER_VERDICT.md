# DRT-Net 논문 출판 가능성 최종 합의 판정 (Antigravity × Claude Opus 5.6 medium)

> **일시**: 2026-12-31  
> **참여**: Antigravity (Track B 저자·데이터 재검증) × Claude Opus 5.6 `medium` (R1·R2 Area Chair / Reviewer #2)  
> **토론 기록**: [r1_antigravity_paper_pitch.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/debate_drt_paper/r1_antigravity_paper_pitch.md) → [r1_claude_opus56_review.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/debate_drt_paper/r1_claude_opus56_review.md) → [r2_antigravity_rebuttal.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/debate_drt_paper/r2_antigravity_rebuttal.md) → [r2_claude_opus56_final.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/debate_drt_paper/r2_claude_opus56_final.md)

---

## 1. 최종 합의 결론 (양측 100% 일치)

**`DRT-Net`은 단독 논문으로 낼 수 없다 — 현재 Not Publishable, 지금 접는다 (Kill).**
- **최상위 ML/CV 학회 (NeurIPS/ICML/ICLR/CVPR)**: **Reject** (보강해도 불가 — 핵심 연산 공개 완료 + 단일 도메인).
- **IEEE TSM (반도체 제조 저널)**: 현재 **Reject 수준**, 수 주 추가 실험(10시드 + 엄격 SSL 재학습 + ResNet-18 + 90p 고리 히스토그램 대조군 + Official 118.6K)을 다 채워도 **기껏 Borderline** — ROI 불가.
- **Official 118.6K Test 구제 시험도 하지 않는다**: DRT-Net이 Official의 23.6%p 폭락(주로 결함 재현율 급락)을 뒤집을 근거가 없으며, 오히려 결함을 더 놓치는 경향(`d→n` 증가)을 보였다.
- **활용처**: 결과를 버리지 않고 **캡스톤 보고서의 의미 있는 진단·음성 결과(negative result) 절**로 정리한다.

---

## 2. 왜 접는가 — 실측으로 확증된 5대 결정 사유

1. **대표 성과(안전성)가 한 줄 규칙으로 대체됨**:
   - WM-811K 실측 결과 `if fr <= 0.5%: return none` 한 줄만으로 **`EmptyOOD_FAR = 0.00%`, `Near-Empty (0–0.5%) = 0.00%`** 가 나오며, `UNSEEN_VAL` 결함 3,109장 중 **0장**, `UNSEEN_TEST` 결함 3,011장 중 **0장**, 전체 라벨 결함 25,519장 중 단 **2장(0.01%)** 만 손실한다 (`0` 파라미터, `0 ms` 비용).
2. **핵심 연산 2종이 이미 선행 논문에 공개됨 (Gate 1)**:
   - [Hidden Clues in WM-811K (arXiv:2611.31292, 2026-11)](https://arxiv.org/abs/2611.31292)의 `Layout-only`(모든 2→1)와 `Radial-shuffle`(동심원 8개 띠 내 순열)이 `x_0`, `x_ring`과 사실상 동일하다. 남는 차이는 진단 연산을 학습 분기로 바꾼 결합 방식뿐이다.
3. **잔여 정확도 이득도 실체가 없거나 반전됨**:
   - Stage 1에서 고리 가지(`drt_net`)의 `null_diff` 대비 Test 이득은 `+0.22%p (2/3승, p≈0.71)`, 마지막 에폭 `drt` vs `b0` Test 차이는 `+0.15%p`.
   - Stage B Random `Val = 0.8698`은 사전 기준(`>= 0.8760`) **미달(FAIL)**, `dp_kd_ssl(0.8732)`보다 `-0.34%p` 낮음.
   - Stage B OOD Test에서 `d→d`가 3시드 합계 `750 → 658 (-92)` 줄었지만 `d→n`(놓친 결함)이 `907 → 1,030 (+123)` 더 크게 늘어, **정확히 맞힌 결함 수는 `7,376 → 7,345 (-31)`로 오히려 감소**했고 Val 표준편차는 `0.0150 → 0.0186`으로 증가했다.
4. **"미관측 제품 0% 중복" 주장 불가 (데이터 누수 확인)**:
   - SSL 10만 장 중 `22,677장(22.68%)`이 held-out `(h, w, dies)` 제품이고, `make_unseen_product_split` 자체도 `UNSEEN_VAL`의 `38.3%`, `UNSEEN_TEST`의 `46.9%`가 Train과 동일 `(h, w)` 크기를 공유했다.
5. **비용·대안 열위**:
   - 추론 속도가 1ch `WMRNet` 대비 약 4배 느린 반면, 같은 저장소의 1ch 대안(`strict_unseen_dp_kd_phys`, `official_dp_kd_phys`)이 0배 추론 오버헤드로 이미 `FAR 0% = 0.00%`를 달성했다. (단, ResNet-18 Official에서는 평범한 `raw2_kd 0.7076 > dp_kd_phys 0.7021`이므로 `DP-KD`로의 즉각 피벗도 아직 이르다.)

---

## 3. 합의된 후속 조치 (사용자 결정 전 실행 금지)

1. **즉시 완료**: `DRT-Net` 추가 GPU 투자 중단 + [track_b_stier_protocol.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/track_b_stier_protocol.md)의 과장 표현 정정.
2. **사용자 선택지**:
   - **선택 1 (추천 — 논문을 진짜 노린다면, 학습 0회 원인 진단부터)**: Official WM-811K의 `Val 0.9545 → Test 0.7184` (**클래스 비율 보정 후에도 ~21.6%p 진짜 하락**)의 원인을 저장된 예측·라벨만으로 3분할 진단(① 동일/쌍둥이 웨이퍼 라벨 기준 불일치 vs ② 미관측 제품군 붕괴 vs ③ 난이도 분포 이동). 원인이 갈릴 때만 새 연구 시작.
   - **선택 2 (캡스톤 마감)**: 현 단계에서 보고서 마감 — 빈 웨이퍼 시드 양극화(`0%/68%/100%`) 발견 + `fr <= 0.5%` 단순 규칙의 실효성 + `DRT-Net` 음성 결과 및 누수 점검 교훈을 정직하게 서술.
