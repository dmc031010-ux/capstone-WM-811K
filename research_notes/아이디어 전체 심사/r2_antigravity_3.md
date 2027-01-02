# 2라운드 반박 및 재검증 보고서 (`r2_antigravity_3`, 담당 3)

- **담당 후보**: **A168 (+C139+C140)**, **A171**, **A175**
- **최종 결론**: **내 담당에는 뼈대가 없다.** (최종 판정: **A168 = 부품**, **A171 = 탈락**, **A175 = 부품**; 뼈대 후보 0개)
- **URL 실제 접속 확인 요약**: 1라운드에 인용한 arXiv URL을 전부 직접 열어 제목·저자·초록을 대조한 결과, **A168의 E-SSL arXiv 번호(`2201.07571`)가 오기였음을 확인**했다(`2201.07571`은 추천시스템 능동학습 논문이며, 실제 Dangovski et al. E-SSL은 `2111.00899`). 또한 Bruce & Tsotsos (2005) NeurIPS 해시 링크는 404였으므로 실제 접속해 초록을 읽은 `PaDiM (2011.08785)`과 `PatchCore (2106.08265)`로 대체·검증했다.

---

## 최종 판정 요약표

| 후보 | 1라운드 판정 | 최종 점수 (새/전/효/검) | 최종 판정 | 1라운드에서 바뀐 이유 (한 줄) |
| :-: | :-: | :-: | :-: | :--- |
| **A168** (+C139+C140) | 통과 (조건부) | **1 / 2 / 1 / 3** | **부품** | `arXiv:2611.31292`가 WM-811K 섞기 사다리 분석을 이미 출판했고 `2106.04009`가 클래스별 증강 원리를 선점해, $G_1$ 환별 회전 1단계 추가만으로는 `none↔결함` 71% 오류축을 건드리지 못해 뼈대 불가. |
| **A171** | 통과 (조건부) | **1 / 2 / 1 / 3** | **탈락** | `arXiv:2211.08486`이 zero-bias 분류와 0-이미지 거동을 이미 다뤘고, `fr==0` 빈 웨이퍼 차단은 `if n_fail == 0: return none` 1줄로 대체 가능하며 Val/Test Macro F1 이득도 0%p. |
| **A175** | 통과 (조건부) | **1 / 2 / 1 / 3** | **부품** | `PaDiM(2011.08785)`·`PatchCore(2106.08265)`·LBP 웨이퍼 문헌과의 차이가 `(r, 크기, 불량률)` 조건부 표뿐이고 $3\times 3$ 창은 `Scratch`와 `none`을 가르기엔 너무 근시안적이라 보조 입력 채널(부품) 수준. |

---

## 후보 1: A168 (+C139+C140) — 중첩 대칭군 여과 ($G_0 \subset G_1 \subset G_2 \subset G_3$)

### 1. Claude 반박에 대한 항목별 대응
1. **"arXiv 2611.31292가 섞기 단계별 클래스 F1을 이미 냈다. 남은 것은 '고리마다 따로 돌리기' 한 단계와 none, 비라벨, 학습 방법뿐이다."** → **인정**
   - `https://arxiv.org/abs/2611.31292` 초록을 직접 읽어 확인했다. Tolani(2026-11)는 WM-811K 8개 결함 클래스(25,513장, lot·중복 분리)에 대해 `Layout-only(0.3829) → Global-shuffle(0.5803) → Radial-shuffle 8고리(0.7439) → Original(0.8563)`을 이미 비교했다. 따라서 "섞기 계층으로 결함 클래스가 갈린다"는 관찰 자체는 새로움이 0에 가깝다.
2. **"SymTwin의 이득 자체가 강한 레시피에서 +0.39/+0.06%p였다. 여기에 한 단계를 더하면 이득이 날 근거가 있는가?"** → **인정**
   - `문서_최신본.md` tab2에 따르면 현재 기준선(Val Macro 0.8702)의 남은 오류 454장 중 **71%(321장)가 `none ↔ 결함`**이고, 결함끼리 혼동 133장 중에서도 `Loc ↔ Edge-Loc`(40장), `Edge-Loc ↔ Edge-Ring`(26장)이 주축이다. `G_1`(환별 독립 회전)은 `Scratch`(반경 관통)와 `Edge-Loc`(환내 호)을 가르는 데 이론적 의미가 있지만, 실제 `none` 자체가 12-링 셔플과 AUC 0.78로 구별되는 뭉침을 가지므로 `none ↔ Scratch` 주오류축을 정면으로 줄인다는 보장이 없다. 강한 레시피에서 `G_2`(`SymTwin`)의 테스트 이득이 +0.06%p에 그쳤는데 `G_1` 추가로 논문 1편 분량의 유의미한 도약을 기대할 근거가 약하다.
3. **"클래스별 증강 학습(arXiv 2106.04009)과도 비교하라."** → **인정**
   - `https://arxiv.org/abs/2106.04009` 초록을 직접 읽어 확인했다. Mahan et al.(2021)은 클래스마다 불변이어야 할 변환 분포가 다름(예: 불가사리는 회전 불변, 개는 아님)을 지적하고 **클래스 조건부 증강 분포 학습**과 데이터 내재 대칭 탐색 도구를 이미 제안했다. 따라서 C139/C140("이름마다 허가되는 섞기가 다르다")의 일반 원리는 이미 선점되어 있다.
4. **"E-SSL의 arXiv 번호를 다시 확인하라."** → **인정 (1라운드 오기 정정)**
   - 1라운드에 적은 `https://arxiv.org/abs/2201.07571`은 직접 열어 보니 **Toon De Pessemier, Sander Vanhove, Luc Martens — *Batch versus Sequential Active Learning for Recommender Systems***로 완전히 다른 논문이었다. Dangovski et al.(ICLR 2022) E-SSL의 정확한 URL은 **`https://arxiv.org/abs/2111.00899`**이다.

### 2. 1라운드 인용 URL 실접속 검증 및 가장 가까운 논문 2편 초록 재판정
- **URL 검증 결과**:
  - `https://arxiv.org/abs/2201.07571` → **오류 정정**: 실제는 De Pessemier et al. (추천시스템). 정정 URL: `https://arxiv.org/abs/2111.00899` (*Equivariant Self-Supervised Learning: Encouraging Equivariance in Representations*, Rumen Dangovski et al., 2021/ICLR 2022) `[초록]`
  - `https://arxiv.org/abs/2303.04427` → **일치**: *Self-Supervised Learning for Group Equivariant Neural Networks*, Yusuke Mukuta, Tatsuya Harada (2023) `[초록]`
  - `https://arxiv.org/abs/2611.31292` → **일치**: *Hidden Clues in WM-811K: Uncovering the Spatial Signals Behind Wafer Map Prediction*, Kabir Tolani (2026) `[초록]`
  - `https://arxiv.org/abs/2106.04009` → **일치**: *Rotating spiders and reflecting dogs: a class conditional approach to learning data augmentation distributions*, Scott Mahan, Henry Kvinge, Tim Doster (2021) `[초록]`
- **가장 가까운 논문 2편 초록 기반 겹침 재판정**:
  1. **Tolani (2026), `arXiv:2611.31292`** `[초록]`: WM-811K에서 Layout-only / Global-shuffle / 8-ring Radial-shuffle / Original 4단계로 클래스별 신호 원천을 이미 분해했다. **겹침**: 섞기 사다리 기반 WM-811K 공간 신호 분해. **남는 것**: `G_1`(환별 독립 회전), `none` 포함, 비라벨 SSL 학습법.
  2. **Mahan, Kvinge, & Doster (2021), `arXiv:2106.04009`** `[초록]`: 클래스별 불변 변환 분포를 학습하고 데이터 대칭을 탐침하는 방법론을 이미 정립했다. **겹침**: 클래스별로 허용되는 변환/대칭이 다르다는 원리(C139+C140 핵심). **남는 것**: 비라벨 웨이퍼에서의 환별 회전($G_1$)·환내 셔플($G_2$) 조합을 사전학습 보조 손실로 쓰는 구체적 설계뿐.

### 3. 새 웹 검색어 (3회 이상, Claude 미검색어)
1. `"concentric ring" OR "annular" permutation OR rotation wafer map defect classification self-supervised` → 기존 웨이퍼 SSL(WaPIRL 등)은 전역 회전 불변과 패치 직소 퍼즐 수준에 머물며, 환별 독립 회전($G_1$)을 SSL에 쓴 웨이퍼 논문은 못 찾음 `[검색 요약]`.
2. `"symmetry breaking" contrastive learning OR self-supervised learning group hierarchy representation` → 대조학습의 대칭 파괴 동역학·계층적 대조학습(HCCL) 이론 연구는 존재하나, 원판 중첩 부분군($G_1 \subset G_2$)의 결함 분류 적용은 못 찾음 `[검색 요약]`.
3. `"radial" OR "polar" "rotation" per-ring OR independent ring augmentation image classification SSL` → 극좌표 변환 SSL(PoCo 등)과 동심원 환별 독립 회전 증강 개념이 의료영상/비강체 SSL 맥락에서 논의됨 `[검색 요약]`.

### 4. 최종 점수 및 판정
- **최종 점수**: 새로움 **1** / 전제 **2** / 효과 **1** / 검증 **3**
- **최종 판정**: **부품** (뼈대 불가. `SymTwin`($G_2$) 계열 학습 시 $G_1$ 환별 회전을 보조 증강/손실 1개로 붙여 볼 수는 있으나, 독립 논문 뼈대로 쓰기에는 `2611.31292`·`2106.04009`와의 겹침과 `none↔결함` 미해결 한계가 치명적임.)

---

## 후보 2: A171 — 영점 고정 동차망 ($f(\mathbf{0})\equiv \mathbf{0}$) + `none` 기준 로그-오즈비

### 1. Claude 반박에 대한 항목별 대응
1. **"arXiv 2211.08486이 핵심을 다룬다."** → **인정**
   - `https://arxiv.org/abs/2211.08486` 초록을 직접 읽어 확인했다. Geng et al.(PMLR 2024)은 이미지 분류에서 bias 제거로 스칼라 불변성을 얻고, **0-이미지(zero image)에서 표준 모델의 편향 오분류와 달리 공정한(균일한) 예측을 함을 정리로 이미 증명**했다. `1906.05478`(Mohan 2020)과 `2105.15098`(Liu 2021)까지 합치면 영편향/동차 CNN의 구조적 새로움은 거의 남지 않는다.
2. **"'불량 0개면 none' 한 줄로 대체된다."** → **인정**
   - `fr==0`(불량 0개) 빈 웨이퍼 58,327장의 오탐 방지만이 목표라면 `if n_fail == 0: return none` 1줄이 0.00% 오탐을 보장하면서도 `wmr131k_rzp`의 0.8702 Val Macro F1을 전혀 훼손하지 않는다. 신경망 전체에서 BN/LN과 bias를 걷어 내는 위험(최적화 불안정·성능 하락)을 감수할 명분이 없다.
3. **"0에서 고정돼도 불량 1개일 때의 오탐은 보장하지 못한다."** → **부분 인정**
   - 수학적으로 엄밀히 말하면, 양의 동차망 $f(\alpha x)=\alpha f(x)$와 양의 기준선 $b_{\text{none}}>0$ 조합은 $f$가 0 근방에서 연속이므로 분산 0 근방의 $\epsilon$-폭발(LayerNorm)을 피하고 극소 입력의 출력을 감쇠시키는 성질이 있긴 하다. **그러나** 이진 웨이퍼맵에서 불량 1개는 연속 $\alpha\to 0$이 아니라 진폭 1인 이산 스파이크이고, 1-die 입력에 대해 $f_c(x) < b_{\text{none}}$이 모든 시드·모든 위치에서 성립한다는 **수학적 보장은 실제로 없다**. 따라서 "불량 1개 오탐을 보장하지 못한다"는 지적은 실질적으로 맞다.
4. **"탈락시키자."** → **인정**

### 2. 1라운드 인용 URL 실접속 검증 및 가장 가까운 논문 2편 초록 재판정
- **URL 검증 결과**:
  - `https://arxiv.org/abs/1906.05478` → **일치**: *Robust and interpretable blind image denoising via bias-free convolutional neural networks*, Sreyas Mohan, Zahra Kadkhodaie, Eero P. Simoncelli, Carlos Fernandez-Granda (2019/ICLR 2020) `[초록]`
  - `https://arxiv.org/abs/2105.15098` → **일치**: *Zero-bias Deep Learning Enabled Quick and Reliable Abnormality Detection in IoT*, Yongxin Liu, Jian Wang, Jianqiang Li, Shuteng Niu, Houbing Song (2021) `[초록]`
  - `https://arxiv.org/abs/2110.05797` → **일치**: *Zero-bias Deep Neural Network for Quickest RF Signal Surveillance*, Yongxin Liu et al. (2021) `[초록]`
  - `https://arxiv.org/abs/2311.12840` → **일치**: *Wafer Map Defect Patterns Semi-Supervised Classification Using Latent Vector Representation*, Qiyu Wei, Wei Zhao, Xiaoyan Zheng, Zeng Zeng (2023) `[초록]`
  - `https://arxiv.org/abs/2211.08486` → **일치**: *Scalar Invariant Networks with Zero Bias*, Chuqin Geng, Xiaojie Xu, Haolin Ye, Xujie Si (2022/PMLR 2024) `[초록]`
- **가장 가까운 논문 2편 초록 기반 겹침 재판정**:
  1. **Geng et al. (2022/PMLR 2024), `arXiv:2211.08486`** `[초록]`: 이미지 분류에서 bias를 제거해 스칼라 불변성과 **zero image 예측의 공정성**을 직접 증명. **겹침**: 분류기에서의 zero-bias 구조와 0-입력 오분류 방지 핵심 전부. **남는 것**: `none` 단일 기준선 $b_{\text{none}}$ 1개만 붙이는 사소한 헤드 변형.
  2. **Mohan et al. (2019/ICLR 2020), `arXiv:1906.05478`** `[초록]`: Conv와 BatchNorm의 모든 bias·평균차감 제거로 잡음 수준 외삽 일반화 달성. **겹침**: BN/bias 제거를 통한 저신호/분포이동 일반화 메커니즘 전부.

### 3. 새 웹 검색어 (3회 이상, Claude 미검색어)
1. `"Scalar Invariant Networks with Zero Bias" arXiv 2211.08486 PMLR 2024` → NeurReps 2023 / PMLR Vol. 228 (2024) 출판 확인, zero-image 거동 정리가 논문의 핵심 기여 중 하나임을 재확인 `[검색 요약]`.
2. `"bias-free" OR "zero-bias" "log-odds" OR "empty input" OR "null input" classification out-of-distribution` → null/empty 입력 기준 로그-오즈 보정(PMI/CAD 계열)과 zero-bias 계층 조합이 OOD·보정 문헌에서 이미 널리 쓰임을 확인 `[검색 요약]`.
3. `"BatchNorm" OR "LayerNorm" failure sparse binary input zero image false positive deep learning` → 희소 이진·0 입력에서 LN의 $\epsilon$ 분산 폭발과 BN의 all-zero 채널 붕괴는 잘 알려진 실무 이슈이며, 입력층 정규화 제거·Masked LN·RMSNorm 등이 이미 표준 처방임을 확인 `[검색 요약]`.

### 4. 최종 점수 및 판정
- **최종 점수**: 새로움 **1** / 전제 **2** / 효과 **1** / 검증 **3**
- **최종 판정**: **탈락** (`2211.08486`·`1906.05478`·`2105.15098`과 핵심이 겹치고, `fr==0`은 1줄 규칙으로 대체되며, 표준 Val/Test Macro F1 이득이 없고 오히려 BN/bias 제거로 성능 하락 위험이 있음.)

---

## 후보 3: A175 — `638K` 비모수 $3\times 3$ $D_4$-패치 놀라움 사전

### 1. Claude 반박에 대한 항목별 대응
1. **"3x3 빈도표는 첫 합성곱 층이 배우는 국소 통계와 같다."** → **부분 인정**
   - 반박할 작은 지점: 첫 $3\times 3$ 합성곱 층은 5% 라벨(6,919장)에서만 학습되고 위치·불량률 불변인 반면, A175는 **638K 비라벨 전체**에서 `(반경 구간 × 크기 구간 × 불량률 구간)` 조건부 경험 확률을 비모수로 집계하므로 정보원(638K)과 조건부 문맥이 완전히 같지는 않다.
   - 인정할 큰 지점: 그럼에도 **수용영역이 $3\times 3$에 갇혀 있다**는 본질적 한계가 동일하다. $3\times 3$ 창 안에서는 3-die `Scratch` 조각과 `none`의 우연한 3-die 뭉침이 거의 구별되지 않으며(`문서_최신본.md`상 `Scratch`와 `none`을 가르는 핵심은 큰 덩어리 크기 20 vs 6과 길쭉함 5.5 vs 2.5), 결국 1층 특징 이상의 전역 기하를 만들지 못한다.
2. **"LBP 웨이퍼 분류 문헌과 다른 점이 '조건부 표'뿐이면 부품이다."** → **인정**
   - $3\times 3$ 이진 패치의 $D_4$ 궤도 빈도표는 정확히 회전 불변 LBP(RLBP) 히스토그램의 변형이며, 여기에 반경·크기·불량률 조건부 로그-빈도(`-log p`)를 씌워 CNN 입력 채널로 넣는 것은 **보조 전처리/입력 채널(부품)**이지 SCI(E) 논문의 독립 방법론 뼈대가 아니다.

### 2. 1라운드 인용 URL 실접속 검증 및 가장 가까운 논문 2편 초록 재판정
- **URL 검증 결과**:
  - `https://arxiv.org/abs/2106.08265` → **일치**: *Towards Total Recall in Industrial Anomaly Detection (PatchCore)*, Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler (2021/CVPR 2022) `[초록]`
  - Bruce & Tsotsos (2005) NeurIPS 해시 URL(`.../70afdf353bb857cfb7762a05e263fcfa-Abstract.html`) → **404 확인(접속 불가)**. 대신 실제 접속해 초록을 읽은 `PaDiM` (`https://arxiv.org/abs/2011.08785`)을 2번째 핵심 선행연구로 확정.
  - `https://arxiv.org/abs/2011.08785` → **일치**: *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*, Thomas Defard, Aleksandr Setkov, Angelique Loesch, Romaric Audigier (2020) `[초록]`
- **가장 가까운 논문 2편 초록 기반 겹침 재판정**:
  1. **Defard et al. (2020), `arXiv:2011.08785` (PaDiM)** `[초록]`: 이미지의 **위치별(조건부) 패치 확률분포**를 정상 데이터에서 모델링해 이상 점수를 산출. **겹침**: 공간 위치 조건부 패치 밀도/놀라움 지도로 결함을 국소화하는 핵심 원리 전부. **남는 것**: 사전학습 CNN 가우시안 대신 원시 이진 격자의 $3\times 3$ 이산 빈도표를 638K 비라벨에서 직접 세는 구현 차이뿐.
  2. **Roth et al. (2021/CVPR 2022), `arXiv:2106.08265` (PatchCore)** `[초록]`: 정상 패치 메모리 뱅크 기반 비모수 산업 이상탐지. **겹침**: 정상/대규모 풀의 패치 사전 기반 비모수 이상탐지 틀. **남는 것**: GPU 없는 이산 $k$-mer 빈도표와 CNN 보조 채널 결합이라는 경량 구현 차이뿐.

### 3. 새 웹 검색어 (3회 이상, Claude 미검색어)
1. `"3x3" binary pattern OR motif frequency table empirical probability anomaly detection texture image` → $3\times 3$ 이진 모티프(LBP) 경험 빈도표와 KL 발산/확률 기반 비지도 텍스처 이상탐지가 이미 고전 표준 기법임을 확인 `[검색 요약]`.
2. `"conditional" local binary pattern OR "spatial prior" log-likelihood map input channel CNN defect detection` → LBP 채널 및 배경 밀도 기반 로그-우도 지도를 CNN 다중 입력 채널로 결합하는 결함 탐지 파이프라인이 이미 일반화된 기법임을 확인 `[검색 요약]`.
3. `"wafer map" "unlabeled" empirical density OR "background" probability map defect classification WM-811K` → WM-811K 638K 비라벨에서 정확한 $3\times 3$ 조건부 이산 놀라움 사전을 직접 뽑아 CNN 채널로 넣은 논문은 못 찾았으나, 웨이퍼 공간 밀도 특징·LBP·비지도 패치 이상탐지 문헌과 강하게 인접 `[검색 요약]`.

### 4. 최종 점수 및 판정
- **최종 점수**: 새로움 **1** / 전제 **2** / 효과 **1** / 검증 **3**
- **최종 판정**: **부품** (뼈대 불가. 0-GPU로 10분 만에 반증해 볼 만한 값싼 보조 입력 채널이긴 하나, `PaDiM`/`PatchCore`/LBP+로그우도 채널 문헌과 핵심이 겹치고 $3\times 3$ 창이 `Scratch`의 전역 이어짐을 보지 못함.)

---

## 담당 3 종합 결론

1라운드에서 조건부 통과시켰던 A168, A171, A175를 2라운드에서 실제 URL 접속·초록 정독·추가 검색으로 재검증한 결과, **세 후보 모두 SCI(E) 논문의 독립 뼈대가 될 수 없다.**
- **A171**: `탈락` (`2211.08486` 선점 + `fr==0` 1줄 대체 + Val/Test 이득 0%p).
- **A168**, **A175**: `부품`으로 강등 (다른 뼈대 위에 보조 증강/보조 입력 채널로 얹어 볼 수는 있으나 단독 기여 불가).
- **내 담당에는 뼈대가 없다.**
