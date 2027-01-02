# 2라운드 반박 응답 및 재검증 (담당 1: Antigravity / Gemini Neon Medium)

- 담당 후보: `C146`, `C98`, `C142`, `C152`, `C4`
- 참고 문서: `공통_기준.md`, `문서_최신본.md`, `r1_claude.md`, `r2_claude_반박.md`, `r1_antigravity_1.md`
- **최종 결론**: **내 담당 5개 후보에는 순수 방법론 SCI(E) 기준을 통과하는 확실한 `뼈대 후보`가 없다.** (`C146`: 탈락, `C98`·`C142`·`C152`·`C4`: 부품)

---

## 0. 1라운드 인용 URL 실제 열람 검증 및 오기 정정

1라운드 `r1_antigravity_1.md`에 인용한 모든 arXiv/DOI URL을 실제로 열어 제목·저자·초록을 대조한 결과, **2건의 오류**를 발견해 정정한다.

| 인용 URL / DOI | 1라운드 표기 | 실제 열람 확인 결과 | 조치 |
|---|---|---|---|
| `https://arxiv.org/abs/2510.14581` | *Selective Labeling with False Discovery Rate Control (Conformal Labeling)* (Huang et al., 2025) | 실제 제목: **Provable Selective Auto-labeling with Reliability Guarantees** (Huipeng Huang, Wenbo Liao, Huajun Xi, Hao Zeng, Mengchen Zhao, Hongxin Wei) [초록] | **제목 정정** (본문 기법명이 Conformal Labeling) |
| `https://doi.org/10.1109/TSM.2014.2371175` | Wu et al. (2015), *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets* | **404 오류** (존재하지 않는 DOI). Crossref 실제 확인 DOI: **`https://doi.org/10.1109/TSM.2014.2364237`** (Ming-Ju Wu, Jyh-Shing R. Jang, Jui-Long Chen, 2015, IEEE TSM) | **DOI 정정** |
| `https://doi.org/10.1038/nmeth1113` | Käll et al. (2007), Percolator, Nature Methods | 일치: *Semi-supervised learning for peptide identification from shotgun proteomics datasets* (Lukas Käll 외, 2007) | 확인 완료 |
| `https://arxiv.org/abs/1404.5609` | Barber & Candès (2015), Knockoffs | 일치: *Controlling the false discovery rate via knockoffs* (Rina Foygel Barber, Emmanuel J. Candès) [초록] | 확인 완료 |
| `https://arxiv.org/abs/2505.21147` | Zhou et al. (2025), SemiCP | 일치: *Semi-Supervised Conformal Prediction With Unlabeled Nonconformity Score* (Xuanning Zhou 외) [초록] | 확인 완료 |
| `https://doi.org/10.1109/ACCESS.2024.3522180` | Jo & Kim (2025), WaFixMatch, IEEE Access | 일치: *Semi-Supervised Learning With Wafer-Specific Augmentations for Wafer Defect Classification* (Uk Jo, Seoung Bum Kim, 2025) | 확인 완료 |
| `https://arxiv.org/abs/2106.09708` | Cole et al. (2021), SPML | 일치: *Multi-Label Learning from Single Positive Labels* (Elijah Cole 외) [초록] | 확인 완료 |
| `https://arxiv.org/abs/2002.04672` | Yang et al. (2020), Object Detection as PU | 일치: *Object Detection as a Positive-Unlabeled Problem* (Yuewei Yang, Kevin J. Liang, Lawrence Carin) [초록] | 확인 완료 |
| `https://arxiv.org/abs/2410.10347` | Dekoninck et al. (2024), Routing & Cascading | 일치: *A Unified Approach to Routing and Cascading for LLMs* (Jasper Dekoninck, Maximilian Baader, Martin Vechev) [초록] | 확인 완료 |
| `https://arxiv.org/abs/2609.21866` | Chu & Chung (2026), Morphology-Aware Ambiguity Learning | 일치: *Morphology-Aware Ambiguity Learning for Wafer Defect Decision Support* (Seungjun Chu, Seokhyun Chung) [초록] | 확인 완료 |
| `https://arxiv.org/abs/1901.00976` | Kang et al. (2019), CAN | 일치: *Contrastive Adaptation Network for Unsupervised Domain Adaptation* (Guoliang Kang 외) [초록] | 확인 완료 |
| `https://doi.org/10.1109/TSM.2025.3610478` | Chou et al. (2025), DC-ADDA, IEEE TSM | 일치: *Adaptive Transfer Learning With Deformable Convolution for Wafer Defect Pattern Recognition* (Jia-Hong Chou, Fu-Kwun Wang, Hsuan-Kai Chen, 2025) | 확인 완료 |

---

## 1. C146 — 미끼 웨이퍼 (Target-Decoy Spatial-Permutation FDR Control)

### 1) Claude 반박에 대한 항목별 판정
1. **반경 보존 미끼에서도 Center(0.917)·Edge-Ring(0.943)·Near-full(0.938)·Random(0.754)은 살아남아 FDR≈100%로 의사라벨이 막힘 (`arXiv:2611.31292`)** → **인정**.
   - 반경 내 순열은 회전 대칭 및 밀도 클래스의 패턴을 파괴하지 못하므로 미끼가 영가설(null)이 아닌 진짜 결함이 된다. 반대로 전체 순열로 바꾸면 `none`의 가장자리 불량률(18.2% vs 중간 6.3%)이 깨져 `none`이 결함으로 오판된다. 클래스마다 다른 영모형을 수작업으로 짜야 하므로 통일된 원리가 무너진다.
2. **`none`은 반경 순열보다 뭉쳐 있어(AUC 0.78) Scratch에서는 거꾸로 FDR을 과소추정함 (양방향 오차)** → **인정**.
   - 실제 `none`의 국소 공간 자기상관이 미끼에서 사라지므로, Scratch에서는 미끼가 실제 `none`보다 깨끗해져 추정 FDR이 실제 `none→S` 오탐률보다 낮게 나온다. 회전 대칭 클래스의 과대추정과 Scratch의 과소추정이 동시에 발생한다.
3. **전제에 3점을 주고 D절에서 전제가 깨질 수 있다고 자인함 (12/12 과대평가)** → **인정**.
   - 1라운드에서 `none`의 공간 군집(AUC 0.78)과 회전 대칭 클래스의 미끼 생존 문제를 점수에 반영하지 못한 명백한 과대평가였다.
4. **빈 웨이퍼를 막아도 Macro F1은 그대로였다 (`문서_최신본.md` tab2)** → **부분 인정**.
   - Val/Test 분할에 빈 웨이퍼가 거의 없어 단순 추론 오탐 제거만으로는 Macro F1이 안 오른 것은 사실이다. 다만 C146이 겨냥한 것은 추론 오탐이 아니라 **비라벨 10만 장 의사라벨 학습 중 빈 웨이퍼 20.1%가 Scratch 의사라벨로 대량 유입되어 학습 자체가 붕괴하는 현상**의 차단이다.
5. **빈 웨이퍼 차단은 "불량률 2% 이하 제외" 한 줄로 된다** → **인정**.
   - `문서_최신본.md` tab2가 이미 제시한 단순 1줄 필터로 빈 웨이퍼 유입을 막을 수 있는데, 양방향 FDR 오차를 감수하며 미끼 시스템을 얹을 정당성이 사라진다.

### 2) 가장 가까운 논문 2편 초록 직접 확인 및 겹침 재판정
- **Freestone, Noble, & Keich (2024)**, *A semi-supervised framework for diverse multiple hypothesis testing scenarios (RESET)*, `https://arxiv.org/abs/2411.15771` [초록]: 데이터를 학습부와 추정부로 분할해 임의의 준지도 학습이 부가 정보를 활용하면서도 competition(target-decoy/knockoff) 기반 다중검정에서 유한표본 FDR을 엄밀히 제어하는 일반 프레임워크를 이미 제시했다.
- **Huang et al. (2025)**, *Provable Selective Auto-labeling with Reliability Guarantees (Conformal Labeling)*, `https://arxiv.org/abs/2510.14581` [초록]: 자동 생성 라벨 선택을 다중가설검정으로 정식화해 보정집합 기반 conformal p-value + 수정 BH 절차로 거짓 라벨 비율(FLR)을 유한표본 제어한다.
- **겹침 재판정**: "미끼/경쟁 기반 준지도 FDR 제어"의 일반 원리는 RESET(`2411.15771`)과, "의사라벨링의 다중검정 FDR 문턱 선택"은 Conformal Labeling(`2510.14581`)과 겹친다. 남은 차이인 "웨이퍼 공간 순열 미끼" 자체가 위 1)·2)번의 양방향 오차로 전제가 무너진다.

### 3) 새 웹 검색 (3회, Claude 제시 논문 외 신규 검색어)
1. `"RESET" "2411.15771" OR "false discovery rate" pseudo-label decoy OR knockoff semi-supervised` → RESET(`arXiv:2411.15771`) 확인.
2. `"target-decoy" OR "decoy" "pseudo-label" "distribution shift" OR "out-of-distribution" semi-supervised learning` → 단백체학 `SemiNovo` 및 분포 이동 하 decoy/부정대조 정규화 연구 확인.
3. `"spatial permutation" OR "null distribution" "semi-supervised" OR "pseudo-labeling" image OR defect classification` → 산업 결함 분할에서 부트스트랩/신뢰구간/공간 순열 영분포 기반 의사라벨 문턱 조정 문헌 확인.

### 4) 최종 점수 및 판정
- **점수**: 새로움 **1** / 전제 **1** / 효과 **1** / 검증 **3**
- **최종 판정**: **탈락**
- **1라운드에서 바뀐 이유**: `arXiv:2611.31292`로 반경 미끼의 회전대칭 클래스 붕괴(FDR≈100%)가 입증되고, `none` 군집으로 Scratch는 과소추정되는 양방향 오차 + RESET(`2411.15771`) 중첩 + 빈 웨이퍼는 2% 필터 한 줄로 대체 가능함이 확인되어 통과(12/12)에서 탈락으로 강등.

---

## 2. C98 — 세 값 라벨 (Detectability-Certified 3-Valued Labels)

### 1) Claude 반박에 대한 항목별 판정
1. **채점도 사람 라벨이라 "모른다"로 둔 지저분한 `none`을 Scratch라 부르면 오답이며, Scratch는 이미 오탐(48장)이 누락(21장)보다 많아 점수를 떨어뜨리는 쪽으로 민다. 점수 말고 무엇으로 이득을 보일 것인가?** → **인정**.
   - `문서_최신본.md` tab2의 실측치(Val Scratch 누락 21장 vs 오탐 48장, 그중 `none→S` 32장) 앞에서 부정 손실 마스킹(`?`)은 `none→S`를 더 늘리는 방향으로 작동한다.
   - "점수 말고 다른 이득"으로 생각할 수 있는 (a) 우성 결함에 가려진 열성 결함 검출은 WM-811K에 다중 라벨 정답이 없어 평가 불가(MixedWM38 전환 필요), (b) 배제 한계 기반 기권/불확실성 보고는 방법론 논문 뼈대가 아니라 운영 지표(부품) 수준이다. 즉 현재 WM-811K 설정에서는 이 반박에 정면으로 답할 수 없다.

### 2) 가장 가까운 논문 2편 초록 직접 확인 및 겹침 재판정
- **Cole et al. (2021)**, *Multi-Label Learning from Single Positive Labels (SPML)*, CVPR 2021, `https://arxiv.org/abs/2106.09708` [초록]: 이미지당 단일 양성 라벨만 있고 확정 음성이 없는 극단적 다중라벨 설정에서, 작은 객체의 탐지 난이도로 인한 거짓 음성을 다루며 기대 양성 수 제약 손실을 제안했다.
- **Yi et al. (2020)**, *Brain Metastasis Segmentation Network Trained with Robustness to Annotations with Multiple False Negatives*, MIDL 2020, `https://arxiv.org/abs/2001.09501` [초록]: 의사가 작은 병변을 더 자주 놓치는 크기 의존적 거짓 음성(size-based censorship)에 대해 엔트로피 정규화 기반 lopsided bootstrap 손실로 민감도를 17%→88% 회복했다.
- **겹침 재판정**: 크기/탐지 난이도 의존적 거짓 음성을 손실 함수로 완화하는 문제 설정은 `Yi et al.(2020)` 및 `Bekker & Davis(2018/2020)`의 SAR(Selected At Random) 성향 점수 $e(x)$ 기반 PU 학습과 겹친다. 다만 웨이퍼별 배경 불량률과 격자 크기로 **해석적 배제 한계**를 정적 계산해 `0`과 `?`를 분리하는 메커니즘 자체는 여전히 차별점이 있어 새로움 2점은 유지된다.

### 3) 새 웹 검색 (3회, Claude 제시 논문 외 신규 검색어)
1. `"observability" OR "detection probability" "positive-unlabeled" OR "missing negative" loss function machine learning` → uPU/nnPU 및 인스턴스별 탐지 성향 점수 $e(x)$ 가중 손실 문헌 확인.
2. `"lopsided bootstrap" "2001.09501" OR "missing labels" size-dependent OR detectability paper` → Yi et al. (MIDL 2020) 상세 확인.
3. `"negative label masking" OR "propensity-scored" "positive-unlabeled" Bekker Davis "SAR" OR "selected at random" paper` → Bekker & Davis (PMLR 2018, ECML-PKDD 2019, *Machine Learning* 2020 Survey) SAR PU 학습 확인.

### 4) 최종 점수 및 판정
- **점수**: 새로움 **2** / 전제 **2** / 효과 **1** / 검증 **3**
- **최종 판정**: **부품**
- **1라운드에서 바뀐 이유**: WM-811K Scratch는 오탐(48장)이 누락(21장)보다 커 부정 손실 마스킹이 점수를 악화시킬 방향이며, 점수 외 대체 이득을 WM-811K에서 입증할 수 없어 통과에서 부품(누락 우세·다중결함 환경용 손실 마스크)으로 강등.

---

## 3. C142 — 애매할수록 단순하게 (Inverted Cascade)

### 1) Claude 반박에 대한 항목별 판정
1. **`arXiv:2506.19573`과 구조가 같고 "단순함이 분산을 줄인다"는 이유만 남으며, 손특징 0.79 대 0.86도 불리하니 부품으로 내리자** → **인정**.
   - 심지어 `arXiv:2303.04437` 초록을 직접 읽어 보니 **남는다고 여겼던 "단순함이 분산을 줄인다"는 이유마저 이미 이론적으로 선점**되어 있었다.

### 2) 가장 가까운 논문 2편 초록 직접 확인 및 겹침 재판정
- **Wielinga & Heyninck (2025)**, *Interpretable Hybrid Machine Learning Models Using FOLD-R++ and Answer Set Programming*, `https://arxiv.org/abs/2506.19573` [초록]: 블랙박스 ML 분류기의 **불확실한 예측(uncertain predictions)을 선별적으로 논리 규칙(ASP/FOLD-R++)으로 교정**해 의료 5개 데이터셋에서 정확도와 F1을 유의하게 높였다. C142와 라우팅 방향 및 구조가 동일하다.
- **Ferry, Laberge, & Aïvodji (2023)**, *Learning Hybrid Interpretable Models: Theory, Taxonomy, and Methods (HybridCORELS)*, `https://arxiv.org/abs/2303.04437` [초록]: 게이팅으로 입력을 블랙박스와 해석 가능 단순 모델로 분배하는 하이브리드 모델의 PAC 일반화 이론을 제시하며, **"일부 입력을 단순 모델로 넘기는 것이 암묵적 정규화(분산 감소)로 작용해 단독 블랙박스보다 성능이 높아지는 최적점이 존재한다"**고 이미 정식화했다.
- **겹침 재판정**: 구조(`2506.19573`)와 편향-분산 정규화 근거(`2303.04437`)가 모두 선행연구와 직접 겹친다. 웨이퍼 영역의 손특징(0.79) 대 0.13M CNN(0.86) 격차까지 고려하면 독립 뼈대가 될 수 없다.

### 3) 새 웹 검색 (3회, Claude 제시 논문 외 신규 검색어)
1. `"fallback" OR "defer" "low confidence" "rule-based" OR "decision tree" OR "simple model" "neural network" classification paper` → SelectiveNet(ICML 2019), Learning to Defer(Mozannar & Sontag), NBDT(ICLR), 하이브리드 신경망-결정나무 폴백 문헌 확인.
2. `"bias-variance" "routing" OR "gating" "uncertain" OR "noisy" "simpler model" machine learning paper` → Jacobs (1997) *Bias/Variance Analyses of Mixtures-of-Experts*, *Robustness of Mixtures of Experts to Feature Noise* (ICML) 확인.
3. `"wafer map" "hybrid" "CNN" "handcrafted" OR "geometric" OR "rule" "low confidence" OR "uncertain" classification paper` → Chu & Chung (`arXiv:2609.21866`), Lee et al. (*Micromachines* 2025, Temperature Scaling + LIME), *Uncertainty-aware Feedback Loop Diagnosis* (arXiv 2026) 확인.

### 4) 최종 점수 및 판정
- **점수**: 새로움 **1** / 전제 **2** / 효과 **1** / 검증 **3**
- **최종 판정**: **부품**
- **1라운드에서 바뀐 이유**: `arXiv:2506.19573`의 불확실 예측→규칙 교정 구조뿐 아니라 `arXiv:2303.04437`의 단순 모델 라우팅=정규화(분산 감소) PAC 이론까지 초록 확인으로 직접 겹침이 드러나 통과에서 부품으로 강등.

---

## 4. C152 — 결함의 음운론 (Complementary Distribution Across Products)

### 1) Claude 반박에 대한 항목별 판정
1. **라벨 있는 제품 693종 중 9종이 절반이라 대부분 제품은 소표본이고 "안 만남"이 거의 다 우연이다. 귀무 기대값 없이는 쓸 수 없다** → **인정**.
   - 단순 "공존 0회" 기준은 소표본 제품에서 위양성 병합을 양산한다. 제품별 장수 $N_p$와 군집 빈도로 계산한 기대 공출현 수 $E_{ij}$ 대비 유의성 검정(충분한 표본 제품으로 제한)이 필수다.
2. **단일세포 batch 통합의 MNN, cannot-link 군집과 비교해 보라** → **부분 인정**.
   - 실제로 찾아 확인한 결과, MNN(`DOI: 10.1038/nbt.4091`)은 배치 간 상호 최근접 **유사성**으로 앵커를 잡으며 "같은 배치 내 공존 = 병합 금지"라는 음의 공출현 원리를 쓰지 않는다. BioBatchNet(2025)·MultiSC 등의 cannot-link도 사전 지식/라벨에서 제약을 얻는다. 따라서 **"도메인(제품) 내 비공존(상보 분포) 자체를 비지도 병합 증거로 쓴다"는 아이디어의 새로움(3점)은 실제로 살아 있다.**
3. **제품별로 라벨을 고른 방식이 다르다는 사실이 이 검정을 오염시키지 않는가?** → **인정 (결정적 전제 결함)**.
   - `문서_최신본.md`상 결함 비율은 die 500~800개에서 8.6%, 2,000~4,000개에서 76.5%이며 제품·lot 구간별로 라벨 선택 편향이 극심하다. 비라벨만 써도 제품마다 공정·장비가 달라 **서로 다른 결함이 서로 다른 제품에 따로 나타나는 현상**과 **같은 결함의 제품별 이형태(상보 분포)**를 비라벨 공출현표만으로는 구별할 수 없다. 라벨 제품으로 관문 1을 검증할 때도 제품별 선택 편향이 검정을 오염시킨다.

### 2) 가장 가까운 논문 2편 초록/메타 직접 확인 및 겹침 재판정
- **Haghverdi et al. (2018)**, *Batch effects in single-cell RNA-sequencing data are corrected by matching mutual nearest neighbors*, Nature Biotechnology, `https://doi.org/10.1038/nbt.4091` [검색 요약 + Crossref 확인]: 서로 다른 배치에서 상호 최근접 이웃을 찾아 배치 벡터를 보정하나, 배치 내 공존/비공존의 상보 분포를 병합 기준으로 삼지 않는다.
- **Kang et al. (2019)**, *Contrastive Adaptation Network for Unsupervised Domain Adaptation (CAN)*, CVPR 2019, `https://arxiv.org/abs/1901.00976` [초록] (및 **Chou et al. 2025**, DC-ADDA, `https://doi.org/10.1109/TSM.2025.3610478`): 타깃 군집화와 클래스 인식 도메인 불일치 최소화를 교대 학습하지만, 도메인 간 음의 공출현을 병합 신호로 쓰지 않는다.
- **겹침 재판정**: 5개 후보 중 **새로움은 가장 높다(3점)**. 그러나 새로움이 높은 것과 전제가 참인 것은 별개이며, 3)번의 제품별 공정/선택 편향 오염 때문에 단독 방법론으로 서기 어렵다.

### 3) 새 웹 검색 (3회, Claude 제시 논문 외 신규 검색어)
1. `"mutual nearest neighbors" batch correction single-cell Haghverdi 2018 OR "cannot-link" constrained clustering domain adaptation` → Haghverdi et al. (2018) 및 제약 군집 UDA 확인.
2. `"cannot-link" OR "negative co-occurrence" clustering "cross-domain" OR "multi-domain" OR "batch effect" paper` → BioBatchNet(bioRxiv 2025), MultiSC(*Briefings in Bioinformatics*), 미생물 공출현 네트워크의 배치 교란 연구 확인.
3. `"complementary distribution" OR "mutually exclusive across" "domains" OR "batches" unsupervised alignment OR clustering paper` → Co-regularized Alignment(NeurIPS), Implicit Class-Conditioned Alignment(PMLR), DANCE(Universal DA) 확인 (음의 공출현 기반 병합은 못 찾음).

### 4) 최종 점수 및 판정
- **점수**: 새로움 **3** / 전제 **1** / 효과 **1** / 검증 **2**
- **최종 판정**: **부품**
- **1라운드에서 바뀐 이유**: 새로움(3점)은 유지되나, 소표본 제품의 우연 비공존과 제품별 공정·라벨 선택 편향 오염으로 전제가 2→1점으로 하락해 단독 뼈대가 아닌 비지도 제품 적응의 보조 제약 부품으로 강등.

---

## 5. C4 — 문장 한 줄로 새 결함 가르치기 (Text → LLM Code → Small Classifier)

### 1) Claude 반박에 대한 항목별 판정
1. **문제를 "새 결함 이름이 생긴 날, 실제 결함 0~10장"으로 바꾸면 5%에서 이득 0이라는 반론은 맞지 않는다. 유일하게 예비 수치가 있다(+10.9%p). 이것이 C146보다 못한 이유를 대라.** → **인정 (1라운드 서열 오류 시인)**.
   - 1라운드에서 C146에 12/12를 준 것이 과대평가였고, 2라운드에서 C146이 탈락했으므로 C4가 C146보다 못하다는 판단은 틀렸다. 또한 문제 설정을 "새 결함 0~10장"으로 바꾸면 5% 라벨(6,919장)에서의 무이득 반론은 적용되지 않는다.
2. **"정의 문장 → LLM이 쓴 그리기 코드 → 작은 분류기"는 웨이퍼에서 못 찾았다. 죽일 선행연구가 있으면 찾아서 죽여라 (`ASME JMSE 146(7) 2024` 포함).** → **부분 인정 (웨이퍼 직격 완전 동일 논문은 없으나, 일반 CV + 웨이퍼 2편의 3중 포위로 순수 방법론 새로움은 1점)**.
   - 실제로 초록과 논문을 확인한 결과, C4의 세 축이 각각 이미 존재한다:
     - **축 1 (LLM이 실행 가능한 그림 코드를 짜서 시각 모델을 학습)**: **Sharma et al. (2024)**, *A Vision Check-up for Language Models*, `https://arxiv.org/abs/2401.01862` [초록] — LLM이 텍스트만으로 실행 코드를 생성해 이미지를 합성하고, 그 합성 이미지로 시각 표현 모델을 학습하는 파이프라인을 이미 실증했다.
     - **축 2 (합성 시뮬레이션 웨이퍼맵 사전학습 + 소수 실제 웨이퍼 few-shot 미세조정)**: **Kim, Yoon, & Kim (2024)**, *Few-Shot Classification of Wafer Bin Maps Using Transfer Learning and Ensemble Learning*, *ASME JMSE* Vol. 146(7), `https://doi.org/10.1115/1.4065255` [검색 요약 + Crossref 확인] — 시뮬레이션 웨이퍼맵 사전학습 + few-shot 미세조정이 메타학습을 이긴다는 것을 이미 웨이퍼 빈맵에서 보였다.
     - **축 3 (결함 정의 규칙 문장으로 훈련 없이 제로샷 웨이퍼 분류)**: **Cao & Tao (2026)**, *Zero-Shot Multi-Class Wafer Map Classification with Rule-Ordered Prompts for Large Multimodal Models*, `https://arxiv.org/abs/2610.35080` [초록] — 훈련 없이 규칙 프롬프트만으로 WM-811K 9,000장에서 **79.1% Macro / 81.3% Overall Accuracy**를 이미 달성했다.
   - 게다가 C4의 예비 수치(0장 76.2%, 10장 +10.9%p)는 **블라인드 LLM 코드가 아니라 WM-811K를 오래 본 사람·AI가 짠 손코드**이고, 대조군이 **사전학습 없는 약한 CNN(본 그림 수도 1.7배 적음)**이라 아직 유효한 증거로 인정할 수 없다.

### 2) 가장 가까운 논문 2편 초록 직접 확인 및 겹침 재판정
- **Sharma et al. (2024)**, *A Vision Check-up for Language Models*, `https://arxiv.org/abs/2401.01862` [초록]: LLM이 코드로 이미지를 생성·수정하고, 텍스트 모델이 생성한 합성 이미지로 시각 모델을 학습해 자연 영상의 의미 판별이 가능함을 보였다.
- **Cao & Tao (2026)**, *Zero-Shot Multi-Class Wafer Map Classification with Rule-Ordered Prompts for Large Multimodal Models*, `https://arxiv.org/abs/2610.35080` [초록]: 규칙 순서 프롬프트 + 연결요소 강조로 frozen LMM이 훈련 없이 WM-811K 79.1% Macro를 달성했다. (단, 0.13M 온프레미스 경량 CNN으로 컴파일하지는 않는다.)
- **겹침 재판정**: 순수 알고리즘 새로움은 `Sharma et al.(2024)` + `Kim et al.(2024)`의 조합이라 **1점**이다. 다만 **"거대 LMM을 팹에 배포할 수 없는 제약 하에, 결함 정의 문장 1줄을 0.13M 온프레미스 분류기로 즉시 컴파일하고 그 가치를 등가 라벨 장수로 정량화한다"**는 실용 문제 설정은 5개 담당 후보 중 가장 명확하다.

### 3) 새 웹 검색 (3회, Claude 제시 논문 외 신규 검색어)
1. `"Few-Shot Classification of Wafer Bin Maps Using Transfer Learning and Ensemble Learning" ASME 2024 simulated pretraining` → Kim, Yoon, & Kim (ASME JMSE 2024, `DOI: 10.1115/1.4065255`) 상세 확인.
2. `"LLM" "code generation" "synthetic" "image" OR "defect" classification "zero-shot" OR "few-shot" paper` → AttrSyn(LLM 속성 프롬프트+확산 제로샷), DefectDiffu(ECCV, 텍스트 가이드 결함 생성), DFMGAN(AAAI) 확인.
3. `"WaferCLIP" OR "5465005" OR "text-to-image" "wafer map" defect generation zero-shot few-shot paper` → WinCLIP 및 텍스트 가이드/StyleGAN/확산 기반 웨이퍼 합성 문헌 확인(SSRN 5465005 원문은 검색에서 직접 확인 못함).

### 4) 최종 점수 및 판정
- **점수**: 새로움 **1** / 전제 **3** / 효과 **2** / 검증 **3**
- **최종 판정**: **부품** *(순수 방법론 뼈대 불가. 단, "새 결함 0~10장 온프레미스 경량화" 응용 논문으로 기준을 낮춘다면 5개 중 가장 먼저 결정 실험을 돌려 볼 후보)*
- **1라운드에서 바뀐 이유**: 1라운드 `보류`에서 `부품`으로 유지·구체화 — C146보다 낮게 둔 1라운드 서열 오류는 시인하나, `arXiv:2401.01862` + `ASME JMSE 2024` + `arXiv:2610.35080`의 3중 포위로 단순 1회 코드 생성은 방법론 뼈대가 될 수 없음.

---

## 6. 최종 요약표 및 "뼈대 후보 없음" 판정 근거

| 후보 | 1라운드 판정 | 2라운드 최종 점수 (새/전/효/검) | 2라운드 최종 판정 | 1라운드 대비 변경 이유 (한 줄) |
|---|---|---:|---|---|
| **C146** | 통과 (3/3/3/3) | **1/1/1/3** | **탈락** | `2611.31292`로 반경 미끼의 회전대칭 클래스 붕괴 입증 + `none` 군집 양방향 오차 + RESET(`2411.15771`) 중첩 + 2% 필터 대체 가능. |
| **C98** | 통과 (2/3/2/3) | **2/2/1/3** | **부품** | WM-811K Scratch는 오탐(48)>누락(21)이라 음성 마스킹이 점수를 낮추는 방향이며, 대체 평가 지표도 WM-811K에 부재. |
| **C142** | 통과 (2/3/2/3) | **1/2/1/3** | **부품** | `2506.19573`(불확실→규칙)뿐 아니라 `2303.04437`(단순 모델 라우팅=정규화 PAC 이론)까지 초록으로 직접 겹침 확인. |
| **C152** | 통과 (3/2/2/2) | **3/1/1/2** | **부품** | 새로움 3점은 살아남았으나 소표본 제품의 우연 비공존과 제품별 공정·라벨 선택 편향 오염으로 단독 뼈대 불가. |
| **C4** | 보류 (1/2/2/2) | **1/3/2/3** | **부품** | 0~10장 설정 전환 시 실용성은 5개 중 최고이나 `2401.01862`+`ASME JMSE 2024`+`2610.35080` 3중 포위로 순수 방법론 뼈대 불가. |

### 왜 5개 중 어느 것도 `뼈대 후보`로 올리지 않았는가 (심사위원 최강 거절 문장 시험)
- **C4에 대한 거절 문장**: *"LLM 코드 생성 기반 합성 시각 학습(`2401.01862`)과 시뮬레이션 웨이퍼 few-shot 사전학습(`ASME JMSE 2024`)을 합친 엔지니어링 파이프라인에 불과하며, 훈련 없는 규칙 프롬프트(`2610.35080`)가 이미 79.1%를 냈다. 기존 +10.9%p 예비 수치도 블라인드 LLM이 아닌 수작업 코드와 약한 대조군 결과다."* → **현재 설계로는 방법론적 반박 불가.** (단, 블라인드 LLM 코드 + 실제 `none` 기반 자동 오류 정제 루프가 SSL+few-shot 최강 기준선을 이기는 결정 실험을 통과하면 응용 논문으로만 재고 가능.)
- **C152에 대한 거절 문장**: *"두 결함 군집이 같은 제품에서 안 만나는 이유는 '같은 결함의 이형태'가 아니라 '제품마다 공정·장비·라벨 선택이 달라 원래 다른 결함이 발생했기 때문'이다. 이를 구분할 식별 조건이 없다."* → **WM-811K의 제품별 결함률 편차(8.6% vs 76.5%) 앞에서 반박 불가.**
- **C98에 대한 거절 문장**: *"Scratch는 이미 오탐이 누락의 2배인데 지저분한 `none`의 부정 손실을 빼면 오탐이 더 늘어 Macro F1이 떨어질 것이다. 평가 지표 개선 없이 왜 써야 하는가?"* → **WM-811K 단일 라벨 평가 체계에서는 반박 불가.**
