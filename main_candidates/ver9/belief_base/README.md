# `belief_base` (`ver9.80`) — 반복 공간 신념 추론 모듈 기본형

## 도입 목적
- `ver9.1B`의 단순 `SpatialSelfAttention`은 특징 벡터끼리만 정보를 교환해 **"각 공간 칸이 어떤 결함 클래스 같아 보이는지"**라는 의미적 신념(Belief)을 반영하지 못하고, 1회성 연산이라 멀리 끊어진 `Scratch` 조각을 충분히 이어 붙이지 못합니다.
- 이를 개선하기 위해 `layer3` 뒤(`6×6`, 36칸)에서 **칸별 임시 클래스 확률을 생성하고 3스텝 반복 추론하며 2D 상대 위치 문맥을 교환**하는 모듈로 도입했습니다.

## 동작 원리 (`IterativeSpatialBeliefAttentionBase`)
1. **칸별 임시 신념(Belief) 계산**: 36칸 각각에 `belief_head`를 통과시켜 9개 클래스 확률 `softmax(cell_logits)`를 계산하고 `belief_proj`로 토큰 특징에 주입.
2. **2D 상대 위치 어텐션 (`_rel_mha`)**: 칸 사이의 상대 좌표 `(Δy, Δx)` 바이어스를 반영해 멀리 떨어진 선 조각끼리 문맥을 연결.
3. **연속성 FFN (`_conv_ffn`)**: `3×3` Depthwise Conv FFN으로 인접 격자 연결성을 보강하고 `0.05` 초기화 LayerScale로 잔차 연결(가중치 공유 3-step 반복).
4. **보조 감독 (`last_step_logits`)**: 학습 시 매 스텝 끝 칸별 로짓을 `cell_gate` 가중합해 보조 Cross-Entropy 손실 계산에 활용 가능.

## 실측 성능 (`ver9.80`, `seed=0`, 단독 적용)
- Test Macro F1: `0.8288`
- Scratch F1: `0.4074` (`TP=44/120`, `none→Scratch=49`)
- Loc: `0.7450` / Edge-Loc: `0.7680` / Near-full: `0.9655`

## 포함된 파일
- [`belief_base.py`](./belief_base.py): `IterativeSpatialBeliefAttentionBase` 독립 모듈
- [`metrics.json`](./metrics.json): `ver9.80_ssl50_ft30` 원본 평가 로그
