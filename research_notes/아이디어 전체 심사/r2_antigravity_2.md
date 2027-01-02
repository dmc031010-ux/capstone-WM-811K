# 2라운드 반박 및 재검증 보고서 (`r2_antigravity_2`, 담당 2)

- **담당 후보**: `A4` (+ `C41`) 및 **대안 `S1`**, `A1` (+ `C15`), `A5`.
- **최종 결론**: **내 담당에는 논문 뼈대가 없다.** 1라운드에서 통과시켰던 3건(`A4`, `A1`, `A5`) 모두 정밀 반박과 초록 확인·수식 재검증 끝에 **탈락**으로 강등했고, Claude가 제시한 **대안 `S1`("가상 제품 옮기기")** 도 방향성 역전과 배경 불량 팽창 딜레마 때문에 **부품**에 그친다.

## 최종 판정 요약표

| 후보 | 1라운드 점수/판정 | 2라운드 최종 점수 (새로움/전제/효과/검증) | 최종 판정 | 1라운드에서 바뀐 이유 (한 줄) |
| :--- | :---: | :---: | :---: | :--- |
| **`A4`** (Boolean-OR RG 흐름) | `3/2/2/3` 통과 | **`1 / 1 / 1 / 3`** | **탈락** | 2×2 OR은 고전 windowing/MaxPool이고 1회 OR만으로 `none` 불량률이 10%→34%로 팽창하며, 34칸 맵에 Neural ODE는 이름 포장에 불과했다. |
| **대안 `S1`** (가상 제품 옮기기) | (2R 신규) | **`1 / 2 / 1 / 3`** | **부품** | 비라벨 제품이 라벨보다 die 수가 더 많아(중앙값 1,080 vs 776) OR 변환 방향이 거꾸로이고, 배경 팽창을 고치면 솎기 붕괴나 결함 이식 특허(`US10657638B2`)와 충돌한다. |
| **`A1`** (공간 마팅게일 베팅) | `2/2/2/3` 통과 | **`1 / 1 / 1 / 3`** | **탈락** | 이진 변수에서 베팅 인자 $1+\lambda(X_t-q_0)$는 우도비 $p_c/q_0$와 정확히 대수적 항등식(`Ren 2019` 중복)이며, 순서 없는 2D 맵에서 e-process의 조기 정지 장점이 무의미하다. |
| **`A5`** (반사실 지우개 최소수리) | `2/2/2/3` 통과 | **`1 / 1 / 1 / 3`** | **탈락** | 유일한 차별점인 '0으로 지우기'는 `none` 9.8% 불량률 때문에 빈 구멍을 만들어 전제가 깨지고, '배경 확률로 채우기'로 바꾸면 기존 정상 복원/반사실 이상탐지와 같아진다. |

---

## 1. 1라운드 인용 URL 실물 확인 및 정정

1라운드 `r1_antigravity_2.md`에 인용한 모든 URL을 실제로 열어 제목·저자·초록을 대조했다. arXiv URL 6건은 모두 제목·저자가 정확히 일치했고, 1라운드에서 직접 URL을 적지 못했던 `MFFP-Net`과 `f-AnoGAN`도 PubMed/DOI 실물 초록으로 보완 확인했다.

| 1R 인용 항목 | 실제 확인 URL | 제목·저자 일치 여부 | 확인 수준 |
| :--- | :--- | :--- | :---: |
| `A4` Hu et al. (2020/2022) RG-Flow | `https://arxiv.org/abs/2010.00029` | 일치 (*RG-Flow: A hierarchical and explainable flow model based on renormalization group and sparse prior*, Hong-Ye Hu, Dian Wu, Yi-Zhuang You, Bruno Olshausen, Yubei Chen) | **[초록]** |
| `A4` Chen et al. (2018) Neural ODE | `https://arxiv.org/abs/1806.07366` | 일치 (*Neural Ordinary Differential Equations*, Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud) | **[초록]** |
| `A4` Wei et al. (2023) WM-811K VAE SSL | `https://arxiv.org/abs/2311.12840` | 일치 (*Wafer Map Defect Patterns Semi-Supervised Classification Using Latent Vector Representation*, Qiyu Wei, Wei Zhao, Xiaoyan Zheng, Zeng Zeng) | **[초록]** |
| `A4` Chen et al. (2023) MFFP-Net | `https://doi.org/10.3389/fnins.2023.1202985` (`PMID: 37332866`) | **보완 정정**: 1R에서 논문 제목을 모델명으로 약칭했으나 정식 제목은 *Wafer defect recognition method based on multi-scale feature fusion* (Yu Chen, Meng Zhao, Zhenyu Xu, Kaiyue Li, Jing Ji, *Frontiers in Neuroscience*, 2023) | **[초록]** |
| `A1` Ramdas et al. (2023) SAVI | `https://arxiv.org/abs/2210.01948` | 일치 (*Game-theoretic statistics and safe anytime-valid inference*, Aaditya Ramdas, Peter Grünwald, Vladimir Vovk, Glenn Shafer) | **[초록]** |
| `A1` Ren et al. (2019) Likelihood Ratios | `https://arxiv.org/abs/1906.02845` | 일치 (*Likelihood Ratios for Out-of-Distribution Detection*, Jie Ren, Peter J. Liu, Emily Fertig, Jasper Snoek, Ryan Poplin, Mark A. DePristo, Joshua V. Dillon, Balaji Lakshminarayanan) | **[초록]** |
| `A1` Kim et al. (2016) IEEE TSM | 직접 URL 미확보 | 1R과 동일하게 KISTI/ResearchGate 요약 수준만 확인(정밀 검증 불가) | **[검색 요약]** |
| `A5` Zavrtanik et al. (2021) DRAEM | `https://arxiv.org/abs/2108.07610` | 일치 (*DRAEM -- A discriminatively trained reconstruction embedding for surface anomaly detection*, Vitjan Zavrtanik, Matej Kristan, Danijel Skočaj) | **[초록]** |
| `A5` Schlegl et al. (2019) f-AnoGAN | `https://doi.org/10.1016/j.media.2019.01.010` (`PMID: 30831356`) | **보완 확인**: *f-AnoGAN: Fast unsupervised anomaly detection with generative adversarial networks* (Medical Image Analysis, 2019) | **[초록]** |

---

## 2. 후보별 상세 반박 응답 및 재검증

### 후보 1. `A4` (+ `C41`: Boolean-OR 반군 RG 궤적 흐름) 및 대안 `S1` ("가상 제품 옮기기")

#### (1) Claude 반박에 대한 항목별 판정
1. **"2×2 OR은 2×2 max pooling과 같은 계산이고 windowing(US 2002/0156550)으로 알려져 있다."**
   - **인정.** 이진 맵에서 2×2 Boolean-OR은 수식 그대로 2×2 MaxPool이며, 반도체 수율 공학에서는 이웃 die를 super-die로 묶어 결함 밀도를 분석하는 windowing(Stapper 수율 모델, US 2002/0156550 Langford 외)으로 이미 확립된 고전 연산이다. 연산 자체의 새로움은 0이다.
2. **"불량률 10%가 34%가 되어 `none`이 `Random`처럼 보인다. '흐름이 클래스 지문'이라는 말은 밀도 변화를 보는 것에 그칠 수 있다."**
   - **인정.** 실제 계산으로 $1-(1-0.10)^4 = 0.3439$ (2회 OR이면 $1-0.90^{16}=0.8147$)가 되어, 단 1~2스텝 만에 `none`이 `Random`(중앙값 47.6%)·`Near-full`(88.5%) 밀도 구간으로 폭발한다. `문서_최신본.md`상 결함과 `none`을 가르는 핵심 단서인 "덩어리 모양"이 배경 팽창에 덮여 버릴 위험이 압도적이다.
3. **"Neural ODE는 1~2번밖에 못 합치는 작은 웨이퍼에 과하다."**
   - **인정.** 라벨 웨이퍼 긴 변 중앙값이 34칸(`문서_최신본.md`)이므로 2×2 OR은 기껏해야 1~2회(34→17→8)만 가능하다. 1~2개 이산 스텝에 연속 미분방정식(`Neural ODE`)을 씌우는 것은 전형적인 과잉 포장이다.
4. **"새로움 3점은 이름 덕분 아닌가?"**
   - **인정.** '재규격화군(RG) 궤적 흐름'이라는 물리 이름을 걷어 내면 "2×2 MaxPool 전후 특징 변화를 예측하는 자기지도 보조 손실"에 불과하다. 1라운드의 새로움 3점은 이름에 속은 과대평가였으므로 `1`점으로 내린다.

#### (2) 대안 `S1` ("가상 제품 옮기기") 집중 검토
Claude가 제안한 대안 `S1`(라벨 있는 작은 die 웨이퍼를 실제 타깃 제품—특히 라벨 없는 816종 중 die가 더 큰 제품—의 격자에 면적으로 겹쳐 OR로 재분할하고, 처음 보는 제품 분할에서 평가)에 대해 세 질문에 정직하게 답한다.

1. **S1이 A4보다 나은가? → 부분 인정 (A4보다 현실적이나, 데이터 방향성이 거꾸로다).**
   - Neural ODE 같은 과잉 포장을 버리고 실제 제품 격자 모양을 쓰는 점은 A4보다 낫다.
   - **그러나 `문서_최신본.md`의 숫자와 정면으로 부딪힌다**: 라벨 데이터의 die 수 중앙값은 **776개**(`1,200개 미만` 72.3%)인 반면, 비라벨 데이터의 die 수 중앙값은 **1,080개**(`1,200개 미만` 53.6%, 긴 변 96칸 초과도 라벨 0.6% vs 비라벨 5.3%)다. 즉 **라벨 없는 제품들은 전반적으로 라벨 있는 제품보다 die가 더 작고(die 수가 더 많고) 격자가 더 촘촘하다!**
   - 면적 OR 합치기는 "작은 die(많은 die) → 큰 die(적은 die)" 단방향으로만 작동하므로, **라벨 있는 776-die 제품에서 비라벨 1,080+ die 제품으로는 옮길 수 없다.** 반대로 라벨 있는 고해상도 제품(`2,000~4,000` die)을 소스로 써야 하는데, 그 구간은 결함 비율이 **76.5%** 로 극단 편향되어 있고 5% 라벨 전체에 `Scratch`가 48장뿐이라 고해상도 소스 표본 자체가 턱없이 부족하다.
2. **배경 불량이 부풀어 오르는 문제를 어떻게 고칠 것인가? → 고치려 하면 금지/실패 영역으로 빠진다.**
   - 면적 $k$배 큰 die로 OR 투영하면 배경 불량률 10%가 $1-0.9^k$로 부풀어 오른다. 이를 막는 길은 두 가지뿐이다:
     - (a) OR 투영 전 불량을 $1/k$로 무작위 솎기(thinning): `문서_최신본.md` tab2 실측대로 불량을 절반만 솎아도 **`Scratch`의 76~86%가 `none`으로 망가진다.**
     - (b) 결함 덩어리만 분리해 타깃 제품의 실제 `none`에 이식: 이는 `공통_기준.md` 및 1라운드에서 이미 걸린 **`W2 결함 이식(US10657638B2)` 특허 청구항**과 정확히 겹친다.
   - 즉 배경 불량 팽창을 물리적으로 깨끗하게 해결할 통로가 막혀 있다.
3. **처음 보는 격자 0.847 vs 무작위 0.886 (여지 약 4%p)은 충분한가? → 부품으로는 쓸 수 있으나 논문 뼈대로는 부족하다.**
   - 4%p 자체는 실험으로 개선을 보일 여지가 있지만, (1) 단방향 변환 제약(대부분의 고해상도 비라벨 제품에 적용 불가), (2) 배경 불량 팽창 딜레마, (3) 기존 `windowing/super-die` 및 `re-gridding` 기법과의 인접성을 고려하면, `S1`은 단독 SCI(E) 방법론 뼈대가 아니라 **"고해상도→저해상도 교차-격자 증강 부품"** 수준이다.

#### (3) 가장 가까운 논문 2편 초록 기반 겹침 재판정
1. **Hu et al. (2020/2022), `RG-Flow` (`https://arxiv.org/abs/2010.00029`, [초록])**: RG 영감의 계층적 흐름 모델로 이미지 스케일별 정보를 분리·생성하며 $O(\log L)$ 인페인팅을 달성한다. `A4`가 스케일 축을 따라 표현 흐름을 배운다는 개념적 뼈대와 겹치며, `A4`가 남긴 것은 "생성용 가역 흐름 대신 이진 웨이퍼 2×2 OR에 판별적 흐름을 쓴다"는 적용 변형뿐이다.
2. **Chen et al. (2023), `MFFP-Net` (`https://doi.org/10.3389/fnins.2023.1202985`, [초록])**: WM-811K에서 다중 스케일 특징 융합으로 이질적 결함 스케일과 해상도 손실을 보완해 96.71% 정확도를 보고한다. 단순 다중 스케일 표현만으로는 웨이퍼 문헌에서도 이미 흔한 축이며, `S1` 역시 기존 `re-gridding/resampling` + `windowing`(US 2002/0156550) 조합과 겹친다.

#### (4) 2라운드 신규 웹 검색 (4회)
- `"die size" OR "resolution" "wafer map" "domain generalization" OR "unseen" defect classification` → 리사이즈 왜곡, 도메인 불변 학습, 오픈셋(One-Class SVM/불확실성), 합성 증강(AdaBalGAN) 계열 확인.
- `"super-die" OR "windowing" "wafer map" CNN OR "deep learning" defect classification` → Stapper windowing / super-die 블록 집계는 수율 분석 고전 기법이며, 딥러닝 결합은 주로 다중 스케일 CNN/혼합 결함 분리 파이프라인으로 존재.
- `"wafer map" "cross-product" OR "unseen layout" OR "die size invariant" defect classification IEEE OR arxiv` → 규칙 프롬프트 LMM zero-shot, STN/변환 불변 CNN, ViT, LithoNet 계열 확인.
- `"wafer map" "re-gridding" OR "resampling" OR "cross-product" "die size" "augmentation" OR "transfer"` → 제품 간 격자 차이는 보간 리샘플링·전이학습·GAN 증강으로 다루며, 실제 타깃 제품 격자 위 면적 OR 재분할 + 배경 보정 단독 논문은 못 찾음(검색어: 위 4개).

#### (5) 최종 점수 및 판정
- **`A4`**: **`1 / 1 / 1 / 3` → 탈락**.
- **대안 `S1`**: **`1 / 2 / 1 / 3` → 부품**. *(심사위원 거절 문장: "면적 OR 재분할은 고전 windowing/MaxPool 리샘플링에 불과하며, 배경 불량이 $1-(1-p)^k$로 폭증하는 결함을 해결하지 못했고 비라벨 대부분을 차지하는 더 작은 die 제품으로는 적용조차 불가능하다." — 이에 대한 원리적 답이 없으므로 뼈대가 아니다.)*

---

### 후보 2. `A1` (+ `C15`: 공간 마팅게일 베팅 분류기)

#### (1) Claude 반박에 대한 항목별 판정
1. **"비라벨과 `none`에 맞춘 자기회귀 우도비는 Ren 2019와 같고, 클래스별 베팅은 결국 클래스별 우도비 분류기다."**
   - **인정 (결정적 치명타).** 수식을 직접 전개해 보면 변명의 여지가 없다. 이진 변수 $X_t \in \{0, 1\}$ 에서 베팅 항은
     $$1 + \lambda_t^{(c)}(X_{<t})\big(X_t - q_0(X_t=1\mid X_{<t})\big)$$
     인데, $p_c(X_t=1\mid X_{<t}) := q_0 + \lambda_t^{(c)} q_0(1-q_0) \in (0,1)$ 로 치환하면
     - $X_t = 1$ 일 때: $1 + \lambda_t^{(c)}(1-q_0) = \frac{p_c(1\mid X_{<t})}{q_0(1\mid X_{<t})}$,
     - $X_t = 0$ 일 때: $1 - \lambda_t^{(c)}q_0 = \frac{1 - p_c(1\mid X_{<t})}{1 - q_0(1\mid X_{<t})} = \frac{p_c(0\mid X_{<t})}{q_0(0\mid X_{<t})}$.
     즉 **이진 웨이퍼맵에서 공간 마팅게일 베팅 $M_T^{(c)}(X)$ 는 대수적으로 정확히 자기회귀 우도비 $\frac{p_c(X)}{q_0(X)}$ 와 100% 항등식이다!** '마팅게일 베팅'은 파라미터화 표기만 바꾼 것일 뿐, 원리는 `Ren et al. (2019)` 우도비의 다중 클래스 확장과 완전히 같다.
2. **"이 프로젝트의 우도 분류는 68.0%, EM 뒤 59.9%로 이미 졌다."**
   - **부분 인정.** 기존 실패는 생성형 우도 분류였으므로, `A1`처럼 $\lambda_t^{(c)}$ 를 교차엔트로피로 판별 학습하면 68.0%보다는 높을 것이다. 그러나 판별적으로 학습하는 순간 $q_0$ 는 고정된 배경 오프셋일 뿐이고, 2D 웨이퍼를 1D 순서 $X_{<t}$ 로 강제 직렬화해야 하므로 2D CNN(`0.870`)을 이길 구조적 이유가 사라진다.
3. **"순서가 없는 데이터에서 언제든 멈출 수 있다는 e-process의 장점은 쓸 데가 없다. 남는 것이 있는가?"**
   - **인정.** `Ramdas et al. (2023)` 초록을 직접 확인한 결과 SAVI/e-process의 존재 이유는 시계열·스트리밍에서의 임의 시점 조기 정지(anytime-valid optional stopping)다. 순서가 없는 정적 2D 웨이퍼 1장에 임의의 래스터 순서를 매겨 e-process를 돌리는 것은 회전 대칭만 훼손한다. 남는 것은 고작 `none`으로 학습한 배경 확률 $q_0$ 잔차 입력(`부품`)뿐이다.

#### (2) 가장 가까운 논문 2편 초록 기반 겹침 재판정
1. **Ren et al. (2019), `Likelihood Ratios for Out-of-Distribution Detection` (`https://arxiv.org/abs/1906.02845`, [초록])**: 깊은 생성 모델의 우도가 배경 통계에 지배되는 문제를 지적하고, 배경 모델과의 우도비로 이를 보정한다. 이진 변수에서 `A1`의 베팅 곱이 정확히 우도비와 항등식이므로 **핵심 원리가 전면 중복**된다.
2. **Ramdas et al. (2023), `Game-theoretic statistics and safe anytime-valid inference` (`https://arxiv.org/abs/2210.01948`, [초록])**: 비음수 마팅게일(e-process)을 베팅 게임의 부(wealth)로 정식화해 임의 정지 시점 유효성을 보장한다. (추가 확인: **Pandeva et al., 2022, `E-C2ST`, `https://arxiv.org/abs/2210.13027`, [초록]** 도 이미 딥러닝 분류기 기반 e-value 순차 검정을 제안함.) `A1`은 이 틀을 순서가 없는 정적 2D 분류에 억지로 끼워 맞춘 셈이다.

#### (3) 2라운드 신규 웹 검색 (3회)
- `"testing by betting" OR "e-value" "multiclass" OR "classifier" neural network arxiv` → `E-C2ST` (`arXiv:2210.13027`, 초록 확인), `Semi-Supervised Hypothesis Testing by Betting on Predictions` (`arXiv:2605.28533`), `Multi-Armed Sequential Hypothesis Testing by Betting` (`arXiv:2603.17925`) 등 신경망·다중 가설 베팅 문헌 확인.
- `"PixelCNN" OR "autoregressive" "wafer map" OR "wafer bin map" defect OR anomaly` → 웨이퍼맵 자기회귀 밀도 모델은 주로 데이터 증강/이상탐지 보조 문맥으로 논의되며, CNN/ViT 분류기 대비 주류가 아님.
- `"spatial martingale" OR "spatial e-value" OR "likelihood ratio" "defect" binary image classification` → 공간 마팅게일은 2D 랜덤필드 여과 이론과 순차 패치 검사(고해상도 스캔 조기 정지) 개념으로 논의되며, 정적 소형 이진 맵 9클래스 분류 논문은 못 찾음(검색어: 위 3개).

#### (4) 최종 점수 및 판정
- **`A1`**: **`1 / 1 / 1 / 3` → 탈락**. (이진 변수 우도비 항등식으로 `Ren 2019`와 핵심 중복 + 순서 없는 2D 맵에서 e-process 오용.)

---

### 후보 3. `A5` (반사실 지우개 최소수리 분류기)

#### (1) Claude 반박에 대한 항목별 판정
1. **"`none`의 약 10%가 불량이라 지운 자리가 구멍이 된다는 약점을 네가 인정했다. '0으로 지우기' 대신 '배경 확률로 다시 채우기'면 풀리지만, 그러면 정상 복원 이상탐지와 같아지지 않는가?"**
   - **인정.** `A5`가 기존 복원 기반 이상탐지 및 반사실 설명과 구별된다고 내세웠던 유일한 지점이 *"픽셀을 새로 그려 넣지 않고 기존 불량만 `0`으로 지우는 하드 제약($0\le M\le X$)"* 이었다.
   - 하지만 `문서_최신본.md`대로 `none`은 깨끗한 백지가 아니라 불량률 9.8%(가장자리 18.2%)이므로, `Loc`/`Edge-Ring`/`Center` 영역을 `0`으로 지우면 정상 배경 한가운데에 인위적인 `0%` 빈 구멍이 뚫려 $\mathcal{E}_{none}$ 가 이를 비정상으로 판정하는 전제 붕괴가 일어난다.
   - 반대로 그 구멍을 정상 배경 확률로 다시 채우면(inpainting/restoration), 아래 초록과 검색에서 확인한 기존 정상 복원·에너지 기반 반사실 복원 이상탐지와 원리가 완전히 같아진다. 즉 **전제를 지키면 새로움이 사라지고, 새로움을 지키면 전제가 깨지는 진퇴양난**이다.

#### (2) 가장 가까운 논문 2편 초록 기반 겹침 재판정
1. **Zavrtanik et al. (2021), `DRAEM` (`https://arxiv.org/abs/2108.07610`, [초록])**: 이상 이미지와 정상 복원본의 결합 표현을 학습하고 픽셀 단위 이상 마스크와 판별 경계를 동시에 출력한다. `A5`에서 빈 구멍 문제를 고쳐 정상 복원으로 바꾸는 순간, 합성 이상 대신 소량 실제 라벨을 쓴다는 차이 외에 복원+마스크+판별 구조가 강하게 겹친다.
2. **Schlegl et al. (2019), `f-AnoGAN` (`https://doi.org/10.1016/j.media.2019.01.010`, `PMID: 30831356`, [초록])**: 정상 데이터만으로 생성 모델을 학습하고 테스트 이미지를 정상 잠재 공간에 투영해 재구성 잔차와 판별기 특징 잔차로 이상과 병변 영역을 검출한다. `A5`의 `none` 다양체 투영 수리 비용과 핵심 발상이 겹친다.

#### (3) 2라운드 신규 웹 검색 (3회)
- `"counterfactual" "inpainting" OR "erasure" "defect classification" OR "anomaly classification" multiclass arxiv` → *See What's Wrong: Visual Counterfactual Explanations for Anomaly Detection via Energy-Guided Restoration* (정상 에너지 기반 복원 반사실), *InTra* (인페인팅 트랜스포머 이상탐지), *Seeing Is Not Believing: Counterfactual Lesion Erasure...* (병변 반사실 삭제), *DefectFill* 등 확인. **에너지 기반 정상 복원 반사실이 이미 일반 CV에 존재함.**
- `"normal manifold" "minimal perturbation" OR "minimal mask" anomaly detection OR classification arxiv` → 정상 다양체로의 최소 섭동/투영 거리와 최소 마스크 최적화 기반 이상탐지·귀속 연구가 광범위하게 존재함 확인.
- `"f-AnoGAN: Fast unsupervised anomaly detection with generative adversarial networks" Schlegl 2019 doi OR pubmed` → 정식 서지(DOI/PMID) 및 초록 직접 확보.

#### (4) 최종 점수 및 판정
- **`A5`**: **`1 / 1 / 1 / 3` → 탈락**. (0-삭제 제약의 빈 구멍 전제 붕괴 + 배경 복원 수정 시 기존 에너지 기반 정상 복원/반사실 이상탐지와 원리 중복.)

---

## 3. 담당 2 최종 정리

- **뼈대 후보: 없음 (0건).**
- **부품: 1건 (`대안 S1` — 고해상도→저해상도 가상 제품 격자 증강, 단 방향성·배경 팽창 한계 명확).**
- **탈락: 3건 (`A4`, `A1`, `A5`).**
- 1라운드에서 '물리·통계 수식의 그럴듯함'에 끌려 `A4`, `A1`, `A5`를 통과시켰으나, 2라운드에서 (1) `A1`의 이진 베팅 = 우도비 대수적 항등식, (2) `A4`/`S1`의 OR 배경 불량 팽창과 비라벨-라벨 die 수 방향 역전, (3) `A5`의 빈 구멍 vs 정상 복원 중복 딜레마를 정면으로 확인했다. 담당 2 후보군에서는 억지로 뼈대를 살리지 않고 여기서 깔끔하게 접는 것이 정직한 결론이다.
