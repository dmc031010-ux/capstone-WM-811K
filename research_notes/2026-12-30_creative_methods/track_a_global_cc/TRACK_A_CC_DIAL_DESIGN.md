# Track A 설계서: 전역 8-연결성분 기반 End-to-End 신경망 모듈 (`CC-DIAL`)

> **작성일**: 2026-12-30  
> **근거 데이터**: [PROBE_RESULTS.md](../debate_opus56/PROBE_RESULTS.md), [wafer_map_data.md](../../../.agents/skills/wafer-map-knowledge/references/wafer_map_data.md), [experiment_pitfalls.md](../../../.agents/skills/wafer-map-knowledge/references/experiment_pitfalls.md)  
> **목적**: `0.13M wmr131k_rzp` CNN이 경계 웨이퍼에서 놓치는 **정확한 전역 8-연결성분 크기·형상 위상**(`ctrl_geom`: HardAUC `0.6135`, AnyFP95 `-9.7`, Scratch FP `-4.0`, 3/3승)을 GNN/PointNet/RZP/CCP-net/Persistent Homology/Superpixel Pooling과 중복되지 않는 단일 원리로 End-to-End 신경망 내부에 주입.  
> **현재 상태**: 설계 + 웹 선행연구(Gate 1) 감사 + CPU 스모크 검증 계획 완료 (**GPU 미실행**, `AGENTS.md` 5절·`HANDOFF.md` 준수).

---

## 1. 문제 진단: 왜 `wmr131k_rzp`는 못하고, 왜 단순 `ctrl_geom` 결합도 안 되는가?

### 1.1 `wmr131k_rzp`의 구조적 표현 한계 (Minsky–Papert 연결성 병목)
- `WMRBody` (`wafer/models.py`)는 `96×96 → 48 → 24 → 12 → 6` 4단계 `3×3 Conv + AvgPool2d(2)`와 최종 `6×6` 3구역 풀링(`RadialZonePool2d`)으로 구성된다.
- 국소 수용영역과 반복 `AvgPool2d(2)`는 **1-die 폭 얇은 곡선(`Scratch`)을 주변 정상 die와 평균내어 흐리게 만들고**, **1-die 간격으로 끊어진 두 덩어리**와 **이어진 한 덩어리**를 구분하지 못한다.
- `RZP`는 **웨이퍼 좌표 기준 동심 고리(어디에 있는가?)**만 집계할 뿐, **위상 동치류(같은 8-연결성분인가?)**를 전혀 보지 못한다.
  - 예: 중간 고리(`0.45 ≤ r < 0.75`)에 불량 20개가 있을 때, 흩어진 1-die 잡음 20개(`none`)와 이어진 20-die `Scratch`의 구역 평균은 동일하다.

### 1.2 반대로 단순 `ctrl_geom`(이진 8-CC 스칼라) 결합의 3가지 한계
1. **선행연구 중복(Gate 1 탈락)**: 이진 8-연결성분 통계(`area, aspect_ratio`)를 CNN 임베딩에 단순 결합하는 방식은 WM-811K 하이브리드 분류 연구에 이미 널리 존재한다.
2. **이진 가중치의 경직성(`none` 가장자리 잡음 18.2%)**: `none`도 맨 가장자리 불량률이 18.2%로 높다(`wafer_map_data.md`). 가장자리 잡음 덩어리가 우연히 안쪽 점과 1칸 닿으면 이진 8-CC는 거대한 1개 성분으로 병합해 오탐을 만든다.
3. **최대 1개 성분(`argmax`) 및 직선 가정의 한계**:
   - 가장자리 잡음 덩어리(25 die) + 안쪽 선명한 `Scratch`(18 die)가 공존할 때 최대 성분만 보면 `Scratch`를 놓친다.
   - 휜 곡선 `Scratch`나 `Donut`/`Edge-Ring`은 단순 PCA 길쭉함($\sqrt{\lambda_1/\lambda_2}$)이 1에 가까워져 신호가 약해진다.
   - 단순 이진 형상은 **1,507장의 닮은 `none`(크기 $\ge 14$, 길쭉함 $\ge 3.75$)**과 진짜 `Scratch`의 국소 결(ridge 일관성) 차이를 구별하지 못한다.

---

## 2. 제안 방법론: `CC-DIAL` (Component-Coupled Differentiable Inertia & Alignment Layer)

> **단일 핵심 원리**: Stage-1(`48×48`) 특징맵 위에 **정확한 전역 8-연결성분 동치분할 $\Pi(M)$**을 구성하되, (1) **CNN이 학습한 연속 양측도(Learned Positive Die Measure) $w_g(p)$**로 각 연결성분의 정확한 2차 공간 관성텐서 $\Sigma_{k,g}$를 미분 가능하게 계산하고, (2) **전역 성분 관성텐서 $\Sigma_{k,g}$와 국소 CNN 특징 기울기 구조텐서 $J_{k,g}$의 $O(2)$-불변 텐서 축약(Tensor Contraction) $\mathcal{A}_{k,g}$**을 추출하여, **빈 웨이퍼 구조적 영(Zero) 보장 + 영초기화 잔차 게이트**로 `wmr131k_rzp`에 주입한다.

### 2.1 정확한 수식 (6단계, 완전 미분 가능, $O(HW \log HW)$)

입력 $x \in \{0, 0.5, 1\}^{1\times 96\times 96}$와 `WMRBody` Stage-1 출력 $F = h_1 \in \mathbb{R}^{24\times 48\times 48}$ (`AvgPool`로 1-die 선이 뭉개지기 직전 해상도)에 대해:

#### Step 1. 파라미터 없는 정확한 전역 8-연결성분 동치분할 $\Pi(M)$
- 불량 마스크 $M = \text{MaxPool}_{2\times 2}(\mathbb{I}[x > 0.75]) \in \{0,1\}^{48\times 48}$, 유효 웨이퍼 마스크 $V = \text{MaxPool}_{2\times 2}(\mathbb{I}[x > 0.25]) \in \{0,1\}^{48\times 48}$ (`PROBE_RESULTS.md`의 `ctrl_geom`과 동일 해상도·마스크 정의).
- **순수 PyTorch Shiloach–Vishkin 포인터 점핑(Hook-and-Compress)**:
  - 주의: `probe_novel_10_gpu.py`의 `28`회 `max_pool2d(3,1,1)`은 둘레가 $\sim 140$px인 `Edge-Ring`이나 긴 곡선 `Scratch`를 중간에 절단할 위험이 있다.
  - 대신 $O(\log(HW)) \le 10$회 반복의 Hook-and-Compress 포인터 점핑을 사용하면 **경로 길이 2,304의 나선형 성분도 100% 정확하게** 단일 동치류 $C_k \in \Pi(M)$로 묶인다(정수 ID 자체는 특징으로 절대 쓰지 않으며 동치 분할 키로만 사용 → **완전 $D_4$-등변**).

#### Step 2. CNN 학습 양측도(Learned Positive Die Measure) $w_g(p)$
- `1×1` Conv 하나로 $G=8$개의 비음(non-negative) die 밀도 측도 필드를 예측한다(파라미터 `24×8 = 192`개):
  $$w_g(p) = M(p) \cdot \text{softplus}\big(\text{Conv}_{1\times 1}^{(w)}(F)_g(p)\big) \ge 0, \qquad g = 1, \dots, G.$$
- **핵심 효과**: 고정 이진 마스크(`regionprops`)와 달리, `h1`이 웨이퍼 가장자리 잡음(`18.2%` rim)인지 내부 선명한 선인지 문맥을 보고 특정 헤드 $g$에서 가장자리 잡음 die의 질량을 $w_g(p)\approx 0$으로 낮출 수 있다. 역전파 기울기가 성분 모멘트 전체를 통과해 `s1_c1, s1_c2`로 직접 흐른다.

#### Step 3. 성분별 학습 0·1·2차 공간 모멘트 (`scatter_add_`, 파이썬 루프 0)
웨이퍼 원 반경으로 정규화된 대칭 격자 좌표 $u(p)=(y_p, x_p)\in[-1,1]^2$에 대해, 각 성분 $C_k$와 헤드 $g$의 질량·무게중심·2×2 공간 관성(공분산) 텐서를 단일 벡터화 `scatter_add_`로 계산한다:
$$m_{k,g} = \sum_{p \in C_k} w_g(p), \qquad \mu_{k,g} = \frac{\sum_{p \in C_k} w_g(p)\, u(p)}{m_{k,g} + \varepsilon} \in \mathbb{R}^2$$
$$\Sigma_{k,g} = \frac{\sum_{p \in C_k} w_g(p)\, (u(p)-\mu_{k,g})(u(p)-\mu_{k,g})^\top}{m_{k,g} + \varepsilon} \in \mathbb{R}^{2\times 2}.$$

#### Step 4. 전역 성분 관성텐서 $\Sigma_{k,g}$ × 국소 CNN 기울기 구조텐서 $J_{k,g}$ 축약 (**핵심 독창 항**)
- 별도 `1×1` Conv로 투영한 $G$개 스칼라 채널 $\tilde{F}_g = \text{Conv}_{1\times 1}^{(s)}(F)_g$에 고정 대칭 중심차분 커널(`[-0.5, 0, 0.5]`, 파라미터 0개, **완전 $D_4$-등변**)을 적용해 국소 공간 기울기 $\nabla \tilde{F}_g(p) = (\partial_y \tilde{F}_g(p), \partial_x \tilde{F}_g(p))^\top$를 구한다.
- 성분 $C_k$ 내부의 학습 가중 평균 국소 구조텐서:
  $$J_{k,g} = \frac{\sum_{p \in C_k} w_g(p)\, \nabla \tilde{F}_g(p)\nabla \tilde{F}_g(p)^\top}{m_{k,g} + \varepsilon} \in \mathbb{R}^{2\times 2}.$$
- **전역-국소 텐서 축약(Global-Local Tensor Contraction)**:
  $$\mathcal{A}_{k,g} = \frac{\text{tr}(\Sigma_{k,g}\, J_{k,g})}{\text{tr}(\Sigma_{k,g})\,\text{tr}(J_{k,g}) + \varepsilon} \in [0, 1].$$
- **물리적·기하적 의미**:
  - 임의의 회전·반사 $R \in O(2)$에 대해 $\Sigma \mapsto R\Sigma R^\top, J \mapsto R J R^\top \implies \text{tr}(R\Sigma R^\top R J R^\top) = \text{tr}(\Sigma J)$ (**엄밀한 $O(2)$ 불변량**).
  - 진짜 1-die `Scratch`에서는 전역 성분 주축($\Sigma_{k,g}$)과 국소 횡단 특징 기울기($J_{k,g}$)가 일관되게 직교/정렬되어 $\mathcal{A}_{k,g}$가 극단값(0 또는 1 근처)으로 쏠린다.
  - 반면 우연히 길쭉하게 이어진 **닮은 `none` 1,507장**은 국소 기울기 방향이 들쭉날쭉해 등방적($J \propto I \implies \mathcal{A}_{k,g} \approx 0.5$)으로 남는다.

#### Step 5. 성분별 엄밀 $O(2)/D_4$-불변 7차원 위상 벡터 $\psi_{k,g}$
고유값 분해(`eigvalsh`) 없이 대칭 $2\times 2$ 행렬의 닫힌 판별식 $\Delta_{k,g} = \sqrt{(\Sigma_{yy}-\Sigma_{xx})^2 + 4\Sigma_{yx}^2 + \varepsilon}$와 행렬식 $D_{k,g} = \max(\Sigma_{yy}\Sigma_{xx}-\Sigma_{yx}^2, 0)$만으로 100% 수치안정·미분 가능하게 계산한다:

| # | 수식 | 기하·위상 의미 | 크기/회전 성질 |
| :-: | :--- | :--- | :--- |
| 1 | $r^{\text{rel}}_{k,g} = \dfrac{m_{k,g}}{\sum_{k'} m_{k',g} + \varepsilon}$ | **상대 성분 지배율** (전체 불량 질량 대비 비중) | **die 크기·스케일 완전 불변**, $O(2)$ 불변 |
| 2 | $\log\!\big(1 + m_{k,g} / \sqrt{N_V}\big)$ | 웨이퍼 직경 정규화 성분 질량 | $O(2)$ 불변 |
| 3 | $\|\mu_{k,g}\|_2$ | 성분 무게중심의 반경 위치 | $O(2)$ 불변 |
| 4 | $\log\!\big(1 + \text{tr}(\Sigma_{k,g})\big)$ | 성분의 전역 공간 퍼짐(회전반경²) | $O(2)$ 불변 |
| 5 | $e_{k,g} = \dfrac{\Delta_{k,g}}{\text{tr}(\Sigma_{k,g}) + \varepsilon}$ | **정확한 전역 길쭉함(이방성)** $\in [0, 1)$ | **스케일 불변**, $O(2)$ 불변 |
| 6 | $c_{k,g} = \dfrac{\mu_{k,g}^\top \Sigma_{k,g} \mu_{k,g}}{\|\mu_{k,g}\|^2 \text{tr}(\Sigma_{k,g}) + \varepsilon}$ | **반경-접선 정렬도** (`Edge-Ring/Loc` 접선 $\approx 0$ vs 반경 `Scratch` $\approx 1$) | **스케일 불변**, $O(2)$ 불변 |
| 7 | $\mathcal{A}_{k,g} = \dfrac{\text{tr}(\Sigma_{k,g} J_{k,g})}{\text{tr}(\Sigma_{k,g})\text{tr}(J_{k,g}) + \varepsilon}$ | **전역 관성 × 국소 CNN 기울기 정렬 축약** | **스케일 불변**, $O(2)$ 불변 |

*(선택 보조 불변량 8: **속빔/충진율(Hollowness)** $\log(1 + \sqrt{D_{k,g} + \varepsilon} / (m_{k,g}/N_V + \varepsilon))$ — 휜 `Scratch`·`Donut`·`Edge-Ring`을 속이 찬 `Loc`/`Center`와 분리. 7D 기본형과 8D 확장형을 단일 변수로 비교 가능.)*

#### Step 6. 빈 웨이퍼 구조적 영(Zero) 보장 주입 (2가지 단일-축 배치 비교)
성분 $k$의 $7G = 56$차원 불변 벡터 $\psi_k$를 소형 공유 MLP $\Phi(\psi_k) \in \mathbb{R}^{d_c}$ (`d_c=24`, 파라미터 `~2K`, **bias=0** 또는 활성 게이트 $a_k = 1 - \exp(-\bar{m}_k/\tau)$ 곱셈)로 인코딩한다.

- **배치 변형 `M1` (`CC-DIAL-Mid`: Stage-1 픽셀 위상 리프팅 — 주력 후보)**:
  - 각 불량 픽셀 $p \in C_k$에 자신이 속한 전역 연결성분의 인코딩 $a_k \Phi(\psi_k)$를 되돌려 올려 `h1`에 영초기화 잔차 주입:
    $$h_1^{\text{out}}(p) = h_1(p) + \gamma \cdot M(p) \cdot \big(a_{C(p)} \cdot W_{\text{lift}} \Phi(\psi_{C(p)})\big), \qquad \gamma_{\text{init}} = 0.$$
  - **장점**: `AvgPool(48→24→12→6)` 직전에 각 불량 die가 자신이 "거대하고 길쭉하며 국소 기울기가 일관된 20-die Scratch의 일부인지, 1-die 잡음인지"를 태그받는다. 이후 `s2 → s3 → s4 → RZP`는 그대로 유지되므로 **기존 `diegrid SymTwin` 체크포인트를 `gamma=0`으로 무손실 초기화**할 수 있고, 공간 위치(중심/중간/가장자리)와 전역 위상을 함께 추론한다!
- **배치 변형 `M2` (`CC-DIAL-Late`: 성분 집합 리드아웃 — 대조 후보)**:
  - 모든 활성 성분 $k=1\dots K$에 대해 게이트된 Max + Mean 집합 리드아웃:
    $$z_{\text{cc}} = \Big[\max_k(a_k \Phi(\psi_k)),\; \frac{\sum_k a_k \Phi(\psi_k)}{\sum_k a_k + 1}\Big]$$
    을 `LayerNorm(z_rzp)` **뒤**에 영초기화 잔차 주입: $\hat{z} = \text{LayerNorm}(z_{\text{rzp}}) + \gamma \cdot W_{\text{out}} z_{\text{cc}}$.
  - **장점**: `LayerNorm(36)` 저신호 증폭 특이점(요약 §5.1)을 완전히 회피하며, `argmax` 1개 성분이 아닌 모든 성분의 경쟁(예: 가장자리 잡음 25-die + 내부 `Scratch` 18-die)을 동시에 본다.

**추가 파라미터 규모**: `wmr131k_rzp` (`131,033`) 대비 **`+2.5K ~ +4.5K` (`+2~3%`, 총 `~135K`)** 초경량.

---

## 3. 웹 선행연구 감사 (Gate 1 엄격 심사)

> **감사 기준**: `RZP 구역 풀링 새로움 점검.md`와 `FINAL_CONSENSUS.md`의 엄격 원칙 적용 — **일반 비전/ML 판정을 우선**하며, "못 찾았다 ≠ 없다" 한계를 명시.

### 3.1 선행연구와 겹쳐서 선제 기각한 후보들 (중복 회피 기록)

| 기각한 후보 발상 | 확인된 직접 선행연구 | 기각 사유 |
| :--- | :--- | :--- |
| 이진 8-CC 통계 + CNN 결합 | Wu et al. (2015) 및 다수 WM-811K 하이브리드 논문 | 비미분 수작업 특징 결합, Gate 1 중복 |
| 성분별 0차 특징 평균 풀링·언풀링 | Superpixel Pooling / SSN (CVPR 2018), CAST, OCRNet | 0차 평균은 크기·길쭉함을 소실 + 일반 비전 중복 |
| 연결성분 마스크/분할 셀프어텐션 | Mask2Former (`2112.01527`), Soft-Masked Attn (`2206.00182`), SPFormer (`2401.02931`), ASC (`2508`), DHVT (`2511.00931`) | 슈퍼픽셀/연결성분 토큰화·마스크 어텐션과 직접 중복 |
| 다중 팽창 반경 연결성분($\Pi_0, \Pi_1, \dots$) | Ko & Koo (`2209.08945`, ESWA 2023), TopoLoss (NeurIPS 2019), Betti Matching (ICML 2023), Diff-ECC | 0차원 지속 호몰로지($H_0$) / 면적 입도분석(AP, Dalla Mura 2010)과 중복 |
| MST / 최대병목경로 특징 전파 | Learnable Tree Filter (NeurIPS 2019 / CVPR 2020), Tree-Energy Loss | 학습 가능 트리 필터와 직접 중복 |
| 웨이퍼 GNN / PointNet / 구역 풀링 | PolarGNet (2026), DiffPool, DGN, CCP-net (2018), LPN (2020) | 사용자 명시 제외 + 선행연구 중복 |

### 3.2 `CC-DIAL`에 가장 가까운 선행연구 대조표

| 선행연구 | `CC-DIAL`과 같은 점 | `CC-DIAL`과 결정적으로 다른 점 |
| :--- | :--- | :--- |
| **Spatial Moment Pooling (`SMP`, `arXiv:2209.14583`)** | CNN 특징맵에서 미분 가능 고차 모멘트 풀링 | 전체 이미지 **특징값 분포**의 분산·왜도만 계산. **연결성분 분할 없음**, **2D 좌표 관성텐서 없음**, **기울기 구조텐서 축약 없음** |
| **Second-Order / Covariance Pooling (`1703.06817`, `1707.06772`)** | CNN 내부 2차 공분산 층 | 채널×채널($C\times C$) 전역 특징 공분산. 연결성분별 $2\times 2$ 공간 관성텐서 및 국소-전역 텐서 축약 없음 |
| **Cov2Pose (CVPR 2022)** | CNN 히트맵에서 미분 가능 공간 공분산 계산 | 단일 객체 전체 히트맵의 6-DoF 자세 추정용. 가변 개수 정확 8-연결성분 동치분할 $\Pi(M)$ 및 국소 구조텐서 축약 없음 |
| **Structure Tensor CNN (`2411.10497`, `2404.15608`)** | 방향·이방성 표현에 구조텐서 활용 | 국소 패치/박스 방향 회귀용. **전역 연결성분 공간 관성텐서 $\Sigma_{k,g}$와의 $O(2)$-불변 축약 $\text{tr}(\Sigma J)$** 없음 |
| **Kornia CCL / Diff-Minkowski / Diff-ECC** | GPU 연결성분 또는 미분 가능 위상 지표 | 이진 CCL은 역전파 불가; Diff-ECC/Minkowski는 전체 등위집합 곡선이며 **성분별 CNN 학습 측도 관성텐서 + 국소 기울기 축약** 구조 아님 |
| **WM-811K TDA (Ko & Koo, `2209.08945`)** | WM-811K에서 0D 연결성분 위상 활용 | 점군 기반 지속 호몰로지 바코드 → 별도 MLP. End-to-End CNN 특징맵과 결합된 미분 가능 성분 관성/구조텐서 리프팅 아님 |

### 3.3 Gate 1 정직 판정 및 방어 조건
- **조사 범위 한계**: 공개 웹 및 arXiv 중심 감사이며, IEEE Xplore / Scopus / KIPRIS / CNKI 전문 DB는 미조회.
- **새로움 강도**: 개별 부품(이진 `regionprops` 관성텐서, 국소 구조텐서, `scatter_add`)은 고전 기하/비전에 존재하나, **"정확한 전역 연결성분 동치분할 $\Pi(M)$ 위에서 CNN 학습 양측도 2차 공간 관성텐서 $\Sigma_{k,g}$와 국소 CNN 기울기 구조텐서 $J_{k,g}$의 $O(2)$-불변 축약 $\mathcal{A}_{k,g}$을 계산해 End-to-End로 CNN 특징맵에 리프팅하는 층"** 자체는 일반 비전·웨이퍼 문헌 모두에서 직접 중복을 찾지 못했다.
- **필수 방어(Ablation 의무)**: "단순 파라미터 증가"나 "고정 `regionprops` 결합" 지적을 원천 차단하기 위해 아래 3개 **동일 파라미터 대조군(`C1, C2, C3`)**을 반드시 이겨야 한다.

---

## 4. `/wafer-map-knowledge` 함정 대조 점검표

| `experiment_pitfalls.md` / `wafer_map_data.md` 주의점 | `CC-DIAL`의 구조적 대응 |
| :--- | :--- |
| **빈 웨이퍼(`fr==0`, 비라벨 58,328장) 붕괴 & `LayerNorm` 특이점** | `M==0`일 때 $w_g\equiv 0, a_k\equiv 0 \implies \Delta h_1 \equiv \mathbf{0}, z_{\text{cc}} \equiv \mathbf{0}$ (구조적 완전 영). `M2`는 `LayerNorm` 뒤에 주입. CPU 테스트에서 `b0` 오탐 직접 검증 |
| **`none`은 무작위가 아님 (`AUC 0.78`, 닮은 `none` 1,507장, rim 18.2%)** | "큰 성분=결함" 가정 일절 없음. 학습 양측도 $w_g$가 rim 잡음을 감쇠하고, $\mathcal{A}_{k,g}$가 국소 선형 일관성으로 닮은 `none`을 분리 |
| **96×96 리사이즈 & die 수 지름길(Small `<1200` vs Large `>=1200`)** | 7개 불변량 중 5개(`rel_mass`, `centroid_r`, `elongation`, `radial_align`, `grad_align`)가 픽셀 스케일 완전 불변. 평가 시 Small/Large 층화(Large에서 `Near-full` 제외) 필수 보고 |
| **회전·반사(`D4`) 비등변성 분산 (`+0.65pp`)** | 8-CC 동치분할, 대칭 좌표, 중심차분, 7개 불변량 전부 **엄밀 $O(2)/D_4$ 불변** (`<1e-5` CPU 단위테스트 검증) |
| **약한 기준선 / 시드 1개 / 학습량 불일치 금지** | 최강 레시피(`60ep, AdamW lr=1.5e-3, warmcos, pow=0.35, rot+hflip`)의 `wmr131k_rzp` (`No-SSL R0` 및 `diegrid SymTwin R1`)와 3시드(`0,1,2`) + 통과 시 신규 시드(`3,4`) 비교 |
| **단일 변수 통제 & `Test` 잠금** | `M1/M2`와 `C1/C2/C3` 모두 동일 백본·동일 레시피·유사 파라미터(`~135K`). **1단계는 `Val`로만 판정, `Test`는 2단계 최종 확인 전까지 미접촉** |
| **공유 코드 보호 & `strict=False` 점검** | 기존 `wmr131k_rzp` 기본 동작 불변. 신규 아키텍처 이름(`wmr131k_rzp_ccdial_mid`, `..._late`, `..._c1/c2/c3`)과 독립 출력 폴더 분리. 체크포인트 로딩 시 `missing`/`unexpected` 개수 명시 확인 |

---

## 5. CPU 스모크 검증 계획 (1단계 GPU 진입 전 필수 관문, GPU 0% 사용)

> **목표**: Track B의 GPU 작업과 전혀 충돌하지 않도록 **순수 CPU**(`FreeRAM - 3GB` 여유 확인 후 단일 프로세스, 예상 피크 RAM `< 0.8 GB`)에서 수학적 정확성·미분 가능성·대칭성·체크포인트 호환성을 100% 검증한다.

### 5.1 구현 예정 모듈 (공유 코드 무침습)
- 신규 파일: `wafer/cc_dial.py` (기존 `wafer/models.py` 프리셋/체크포인트에 영향 없음; 필요 시 `build_model`에 신규 arch 키만 추가)
- 검증 스크립트: `scripts/verify_cc_dial_cpu.py`

### 5.2 CPU 단위 테스트 6개 항목 (전부 PASS 필수)

| 번호 | 테스트 항목 | 검증 방법 | 통과 기준 |
| :-: | :--- | :--- | :--- |
| **T1** | **정확 전역 8-CC 동치성** | 순수 PyTorch Shiloach–Vishkin CCL vs `scipy.ndimage.label(structure=ones(3,3))` 비교: ① 빈 웨이퍼, ② 대각 1px `Scratch`, ③ 풀 `Edge-Ring`, ④ 길이 200+ 나선(serpentine), ⑤ 캐시 실제 웨이퍼 100장 | 분할 동형률 **`100.00%`** (성분 개수·픽셀 집합 완전 일치) |
| **T2** | **엄밀 $D_4$ 등변/불변성** | 무작위 특징맵 $F$ + 실제 웨이퍼 16장에 $D_4$ 8종 변환($0^\circ,90^\circ,180^\circ,270^\circ$ × 좌우반전) 적용 후 `CC-DIAL` 출력 비교 | `M1` 등변 오차 `< 1e-5`, `M2` 불변 오차 `< 1e-5` |
| **T3** | **빈 웨이퍼(`fr==0`) 영출력 안전성** | `x = 0.5 * valid_circle` (불량 0개) 입력 시 $\Delta h_1$, $z_{\text{cc}}$, NaN/Inf 여부 점검 + `gamma=0`일 때 `wmr131k_rzp`와 로짓 일치 검증 | `\|\|delta_h1\|\|_max == 0.0`, `\|\|z_cc\|\|_max == 0.0`, NaN/Inf `0`건 |
| **T4** | **End-to-End 기울기 흐름 & 수치 안정성** | `B=8` (빈 웨이퍼 1장 + 단일 1px 점 1장 + 6장 혼합) 순전파 → CE 손실 → `loss.backward()` | `loss` 유한, `CC-DIAL` 전 파라미터(`w_conv, s_conv, mlp, gamma`) 및 `WMRBody.s1_c1`에 **non-zero finite gradient** 존재 (`gamma`를 0.1로 설정한 스모크 포함) |
| **T5** | **`diegrid SymTwin` 가중치 호환성** | `wmr131k_rzp_diegrid_best.pt`를 `strict=False`로 로드 | `unexpected == 0`, `missing`이 정확히 `cc_dial.*` 키 집합과 일치; `gamma=0` 시 기준 체크포인트와 출력 로짓 오차 `< 1e-6` |
| **T6** | **속도 & 피크 RAM 계측** | `B=64` CPU 10회 반복 순/역전파 시간 및 `tracemalloc`/OS 피크 RAM 측정 | 피크 RAM `< 1.0 GB`, 배치당 CCL 오버헤드 측정·기록 |

---

## 6. 이후 GPU 실험 로드맵 (사전 등록 합격선, Track B와 GPU 비충돌 원칙)

> **실행 전제**: 반드시 `AGENTS.md` 5절 런치 체크(`python.exe` 미실행 + `HANDOFF.md` 비어 있음) 확인 후, `HANDOFF.md`에 항목을 등록하고 1개 GPU 작업만 순차 실행.

### 6.1 1단계: `No-SSL` 최강 레시피 동일 파라미터 5자 대조 (`frac=0.05`, `60ep`, `seeds 0,1,2`, `Val` 전용)
| 코드 | 모델 | 검증 질문 |
| :--- | :--- | :--- |
| `B0` | `wmr131k_rzp` (`131K`) | 최강 기준선 (`Val 0.8573`) |
| `C1` | `CC-DIAL-Global` (전역 단일 성분, 동일 파라미터) | 이득이 추가 파라미터/전역 모멘트(`SMP`)가 아닌 **정확 8-CC 분할**에서 오는가? |
| `C2` | `CC-DIAL-Static` ($w_g\equiv M$ 이진 고정, $\mathcal{A}_{k,g}$ 제거) | **End-to-End 학습 측도 + 텐서 축약**이 고정 이진 `regionprops`보다 나은가? |
| `C3` | `CC-DIAL-0thOrder` (성분 0차 평균 풀링 리프팅, 동일 파라미터) | **2차 관성·정렬**이 기존 Superpixel 0차 풀링보다 나은가? |
| **`M1` / `M2`** | **`CC-DIAL-Mid` / `CC-DIAL-Late`** (`~135K`) | **제안 방법 (Mid 픽셀 리프팅 vs Late 집합 리드아웃)** |

- **사전 등록 1단계 통과선 (미달 시 즉시 Discard)**:
  1. `M1` 또는 `M2`가 `Val Macro F1`에서 **`B0` 대비 평균 `>= +0.50%p` AND `3/3` 시드 승리**,
  2. 동시에 3개 대조군 **`C1`, `C2`, `C3` 각각의 평균을 모두 상회**,
  3. `Val` 빈 웨이퍼(`fr==0`) 오탐 `b0` 악화 없음, `Val Scratch F1` 유지 또는 상승 (`S→none + none→S` 총오류 감소).

### 6.2 2단계: `diegrid SymTwin (R1)` 전이 + 신규 시드(`3, 4`) 확정 + 층화 분석
- 1단계 통과 변형만 `R1` 체크포인트(`Val 0.8702 / Test 0.8772`) 위에 `gamma=0` 초기화로 5시드(`0,1,2,3,4`) 평가 후 **최초로 `Test` 공개**, Small(`<1200`) vs Large(`>=1200`, `Near-full` 제외) 층화 및 MLflow 동기화(`sync_mlflow.py`) 수행.
