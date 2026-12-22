# `ver9.2x` — 사전학습(SSL) 멀티뷰 어텐션 · 게이트 결합 실험

## 도입 목적
- 기존 바둑판 마스킹 사전학습(`ver7`)에서는 4개의 마스킹된 뷰 예측 벡터를 단순히 `1/4` 산술 평균해 타깃(`z`)과 맞췄습니다.
- 결함이 많이 가려진 뷰보다 **유용한 정보가 잘 남은 뷰에 더 높은 가중치를 주도록 어텐션·게이트를 두면 표현력이 오를지** 검증하기 위해 설계했습니다.

## 실험 변형 & 결과 (`ResNet-18`, 5% 라벨, `seed=0`)

| 버전 | 4뷰 결합 방식 | Test Macro F1 | Scratch F1 | 판단 |
| --- | --- | ---: | ---: | --- |
| `ver9.2A` | **Inter-View Self-Attention** (`InterViewSelfAttention`) | `0.8296` | `0.4150` | `Val 0.7881 / Val Scratch 0.3618` · 쉬운 뷰에 가중치 쏠림, 단순 평균(`ver7` `0.8314`) 미만 |
| `ver9.2B` | **Target Similarity Gate** (타깃 `z`와의 코사인 유사도 softmax 가중) | `0.8148` *(신규 s0: `0.8139`)* | `0.3346` *(신규 s0)* | `Val 0.8012 / Val Scratch 0.3287` (`TP 47/119, n->S 98`) · 타깃과 원래 가까운 쉬운 뷰만 편식 |
| `ver9.2C` | **Target Conditioned Gate** (`TargetConditionedViewGate` + KL 규제) | `0.8165` *(신규 s0: `0.8300`)* | `0.4928` *(신규 s0)* | `Val 0.8054 / Val Scratch 0.4402` (`TP 46/119, n->S 29`) · 게이트 편향으로 어려운 뷰 복원 학습 저하 |

> **교훈**: 마스킹 사전학습에서는 쉬운 뷰 1장에 쏠리는 편식 현상 때문에, 어텐션/게이트보다 **4뷰를 공평하게 평균 내어 전부 학습하게 만드는 기본 방식(`ver7`)**이 더 우수했습니다. (어텐션은 지도 신호가 있는 파인튜닝에 배치)

## 포함된 파일
- [`view_aggregation.py`](./view_aggregation.py): `InterViewSelfAttention`, `target_similarity_pool`, `TargetConditionedViewGate`
