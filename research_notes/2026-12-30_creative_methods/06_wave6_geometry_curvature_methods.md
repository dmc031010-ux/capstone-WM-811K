# WM-811K 6차(Wave 6) 곡률·위상·기하측도론 신규 방법론 탐색 (2026-12-30)

> **기준**: Wave 1~5에서 다루지 않은 **대수위상 단순복합체(Hodge 1-Form Decomposition)**, **리만/최적수송 곡률 흐름(Ollivier-Ricci Curvature & Surgery)**, **기하측도론(Varifold First Variation & Preiss Rectifiability)** 세 분야에서 **모두 `O(2)` 불변 · 원본 `(h,w)` 직접 연산 · `fr=0 → 0` · 가짜 결함 0 · 의사라벨 0**을 만족하는 3종을 도출한다.  
> *(추가로 실용적 `Medium` 신규성 보조안 1종: 시노그램/극좌표 `BBP` 특이값 임계화 함께 기록.)*

---

## 1. Wave 6 핵심 후보 Top 3

### 🔷 Wave 6-1: **이산 호지-헬름홀츠 1-형식 분해 분류기**
(*Discrete Simplicial Hodge Decomposition on the Failed-Die 2-Complex*)

> **발상의 출처**: 대수위상·네트워크 이론(**Discrete Hodge Theory / Combinatorial Laplacians**, Lim, *SIAM Review* 2020).

#### Wave 5에서 버렸던 `Helmholtz-Hodge`를 완전히 다르게 되살린다
스칼라 이미지 $X$ 의 기울기 $\nabla X$ 는 항등적으로 curl-free지만, **불량 die로 만든 단순 2-복합체 $K_X = (V, E, T)$** (정점=불량 die, 간선=이웃 쌍, 삼각형=3-클리크) 위의 **간선 흐름(1-form) $f(u,v) = -f(v,u)$** 은 서로 완전히 직교하는 세 부분공간으로 정확히 분해된다:

$$C^1(K_X) = \underbrace{\mathrm{im}(\delta_0)}_{\text{Gradient (1D 열린 사슬)}} \;\oplus\; \underbrace{\mathrm{im}(\delta_1^*)}_{\text{Curl (2D 삼각형으로 찬 덩어리)}} \;\oplus\; \underbrace{\ker(\Delta_1)}_{\text{Harmonic (속 빈 전역 고리)}}$$

#### 클래스별 직교 부분공간 에너지 지문 (방위각 단위 흐름 $f_\theta(u,v) = (\vec{v}-\vec{u})\cdot \hat{e}_\theta$ 병행)
| 클래스 | Gradient $\mathrm{im}(\delta_0)$ | Curl $\mathrm{im}(\delta_1^*)$ | Harmonic $\ker(\Delta_1)$ |
|---| :---: | :---: | :---: |
| **`Scratch` (얇은 1D 열린 선)** | **≈ 100%** (삼각형·고리 0!) | ≈ 0 | ≈ 0 |
| **`Loc` / `Edge-Loc` (2D 채워진 덩어리)** | 낮음 | **지배적** (3-클리크 조밀) | ≈ 0 |
| **`Donut` / `Edge-Ring` (속 빈 원환)** | 낮음 | 낮음 | **지배적!** (원판 중심을 감싸는 조화 1-형식) |
| **`Random` / `Near-full`** | 낮음 | 매우 높음 | ≈ 0 (내부가 삼각형으로 메워짐) |
| **`none` 먼지** | 미세(단편 쌍) | 극소 | 0 |
| **`fr == 0` 빈 웨이퍼** | **0** | **0** | **0** |

- **부분 파손 `Donut` / `Edge-Ring` 보완**: 이진 $\beta_1$ 과 달리, **연속 거리-가중 방위각 흐름 $f_\theta$** 를 호지 부분공간에 투영하면 `1~2 die`가 끊긴 원환에서도 전역 순환 성분이 강하게 남는다.
- **선행연구 위험**: **낮음** (`Hodge` 1-form은 주로 교통·인용·랭킹 그래프와 `CW Networks(2021)`에 쓰임; **반도체 웨이퍼 불량 단순복합체** 직접 적용 전례 없음).
- **현실적 위험**: `Scratch`가 `2-die`로 두꺼워지면 3-클리크가 생겨 Curl 에너지가 급상승 → 반드시 `소형 20×20` / `굵은 2-die Scratch`에서의 Gradient vs Curl 비율 확인 필요!
- **최소 반증 실험(CPU 3분, 학습 0회)**: `fail_ratio` 동일 조건 `Scratch / Loc / Donut / Edge-Ring / none` 각 200장에 대해 `(E_grad, E_curl, E_harm)` 정규화 비율의 AUROC 측정.

---

### 🔷 Wave 6-2 (Wave 6 최강 무기): **올리비에-리치 곡률 분포 & 리치-플로우 먼지-다리 절단 분류기**
(*Discrete Ollivier-Ricci Curvature & Flow-Surgery Classification*)

> **발상의 출처**: 리만 기하·최적수송(**Ollivier-Ricci Curvature**, 2009) × 페렐만 기하 위상(**Ricci Flow with Surgery**, Fields Medal 2006).

#### 핵심 정의
원본 `(h, w)` 불량 die 그래프의 모든 이웃 간선 $e=(u,v)$ 에 대해 두 정점의 이웃 분포 $\mu_u, \mu_v$ 사이의 1-Wasserstein 거리를 구한다:
$$\kappa_{\text{OR}}(u,v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u,v)}$$

#### 곡률 **부호($+, 0, -$)** 만으로 갈라지는 웨이퍼 결함 기하
| 구조 / 클래스 | 올리비에-리치 곡률 $\kappa_{\text{OR}}$ | 기하적 의미 |
|---|---|---|
| **`Loc` / `Edge-Loc` / `Center` (2D 볼록 덩어리)** | **강한 양수 ($\kappa_{\text{OR}} > 0$)** | 구면(Sphere-like), 이웃이 크게 겹침 |
| **`Scratch` (얇은 1D 선 / 필라멘트)** | **$\kappa_{\text{OR}} \approx 0$** | 평평한 1D 유클리드 선 |
| **`Scratch ↔ none 먼지` 연결 다리(bridge)!** | **강한 음수 ($\kappa_{\text{OR}} \ll 0$)** | 쌍곡 안장점(Hyperbolic bottleneck)! |
| **`Donut` / `Edge-Ring` (원환)** | **균일한 $\kappa_{\text{OR}} \approx 0$** + 일정한 반경 편향 | 1D 닫힌 원통형 밴드 |
| **`none` 먼지** | 고립 쌍·불규칙 음수 다리 | 연속된 $\kappa \approx 0$ 장거리 체인 부재 |
| **`fr == 0` 빈 웨이퍼** | **간선 집합 $\emptyset$ → 항등 `0`** | 오탐 불가 |

#### **진짜 필살기 — `2~3`스텝 이산 리치 플로우(먼지 다리 자동 절단!)**
$$w_e^{(t+1)} = w_e^{(t)} \cdot \big(1 - \eta\,\kappa_{\text{OR}}^{(t)}(e)\big)$$
- **먼지 다리($\kappa_{\text{OR}} \ll 0$)** 는 가중치가 폭발적으로 늘어나 **자동으로 끊어지며(`Surgery`!)**, `Scratch`가 배경 `none` 먼지에서 깨끗하게 분리된다!
- **`Loc` 덩어리($\kappa_{\text{OR}} > 0$)** 는 둥근 공으로 수축하고, **`1-die Scratch`($\kappa_{\text{OR}} \approx 0$)** 는 원형 그대로 생존한다!
- **연산 속도**: 불량 die 하나당 이웃이 `4~12`개뿐이라 $W_1$ 은 초소형(`10×10`) → **CPU에서 웨이퍼당 수 ms**!
- **선행연구 위험**: **낮음** (커뮤니티 탐지 *Ni et al., Sci. Rep. 2019* 및 GNN over-squashing *Topping et al., ICLR 2022* 외, **2D 반도체 웨이퍼 결함 분리·먼지 다리 절단 적용 전례 없음**).
- **최소 반증 실험(CPU 5분, 학습 0회)**: `fail_ratio` 동일 조건 `Scratch / Loc / Donut / Edge-Ring / none` 각 150장(`Small < 1200` 포함)에서 `(mean, std, q10, q50, q90)` 곡률 분포 및 2-step 리치 플로우 절단 후 최대 잔존 컴포넌트 길이/이방성 AUROC 측정.

---

### 🔷 Wave 6-3: **배리폴드(Varifold) 1차 변분(평균곡률) & 프라이스 정류가능성 분류기**
(*Discrete Unoriented Varifold First-Variation & Preiss Rectifiability Classifier*)

> **발상의 출처**: 기하측도론(**Geometric Measure Theory — Varifolds & Federer-Preiss Rectifiability Theorem**, *Annals of Math.* 1987; 비눗방울 최소곡면 이론!).

#### 핵심 발상
불량 die 점집합을 **그래스만 다발(Grassmannian bundle) $\mathbb{D}^2 \times \mathbb{RP}^1$** (위치 $\times$ 무방향 접선 $\theta_d \in [0, \pi)$) 위의 **배리폴드 측도** $V_X = \sum_{d \in F} m_d\,\delta_{(x_d, \theta_d)}$ 로 끌어올린 뒤, 두 가지 **스케일·회전 불변 GMT 불변량**을 측정한다:

1. **1차 변분(First Variation / 일반화 평균곡률) $\delta V_X$**:
   - **직선 `Scratch`**: 내부에서는 **$\delta V_X \approx 0$** (장력이 서로 상쇄되어 **양 끝점 2곳에서만 잡아당김!**).
   - **원환 `Donut` / `Edge-Ring`**: 모든 불량 die에서 **$\delta V_X$ 가 정확히 원점 방향($-\hat{r}$)으로 일정 크기 $1/R$!**
   - **`Loc` / `none` 먼지**: 내부·외부 구분 없이 무질서하게 발산·요동.
2. **프라이스 다중 스케일 정류가능성 비율(Preiss Rectifiability Ratio)**:
   - 정규화 반지름 $\rho$ 에서 **1D 밀도** $\Theta_1(\rho) = \frac{\mu(B_\rho)}{2\rho}$ 와 **2D 밀도** $\Theta_2(\rho) = \frac{\mu(B_\rho)}{\pi\rho^2}$ 의 스케일 기울기를 비교:
     - **1-정류가능(`Scratch` / `Donut` / `Edge-Ring`)**: $\rho$ 가 줄어도 **$\Theta_1(\rho)$ 가 양의 상수로 안정 유지** + $\mathbb{RP}^1$ 접선 분산 급감!
     - **2-정류가능(`Loc` / `Edge-Loc`) / 먼지(`none`)**: $\rho \downarrow$ 에서 $\Theta_1(\rho) \propto \rho \to 0$ 으로 붕괴하고 $\Theta_2(\rho)$ 만 유지!

- **`Wave 5-1`(Causal Set)과의 명확한 분업**: `5-1`은 *직선형* 단선 `Scratch`에 최강이고, `6-3`은 **임의로 *휘어진* `Scratch`(끝점 2곳 $\delta V$) vs `Donut`/`Edge-Ring`(전 구간 일정 방사형 $\delta V = -1/R\,\hat{r}$)** 구분에 최강!
- **선행연구 위험**: **낮음** (장기 메쉬 매칭 *Charon & Trouvé, SIIMS 2013* 외 2D 이산 웨이퍼 결함 분류 전례 없음).
- **최소 반증 실험(CPU 5분, 학습 0회)**: `Scratch / Donut / Edge-Ring / Loc / none` 각 150장에서 $\Theta_1(\rho_1)/\Theta_1(\rho_2)$, 접선 분산, 방사형 평균곡률 일관성 $|\langle \delta V \cdot \hat{r}\rangle|/\langle\|\delta V\|\rangle$ AUROC 측정.

---

### 📌 보조 기록 (`Medium` 신규성, 구현 초경량): **Wave 6-4. `none`-기준 BBP 특이값 임계화 (Polar/Sinogram RMT)**
- `none 5,895장` 평균 극좌표/시노그램 잔차 행렬의 **실측 Marchenko-Pastur 상단 경계 $\lambda_+^{(h,w)}$** 로 특이값을 정규화 → `none`은 벌크 내부($\le 1.0$), **`Edge-Ring`/`Donut`/`Center`**(극좌표 랭크 1) 및 **`Scratch`**(시노그램 랭크 1)는 **BBP 상전이 스파이크($>1.0$)** 로 돌출! (`fr=0 → 0`).
- **정직한 등급**: `RMT(BBP)` + `Polar/Radon` 결합이라 **`Medium` 신규성**. 독립 논문감보다는 **고효율 물리 기준선(baseline)** 으로 기록.

---

## 2. 스스로 기각한 Wave 6 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| `Physarum` 점균류 관망 적응 동역학 | 비선형 저항망 반복 갱신 → `Wave 3-2`(칼데론 DtN)와 중복 + 임의 급식점 쌍 선택 의존 |
| `Christoffel-Darboux` / 대수 다항식 소실 이데알 | `Lasserre & Pauwels (2019)` 기발표 + 고전 기하 모멘트/Zernike 인접 (`Medium` 이하) |
| 그래픽/아핀 매트로이드(Matroid) 랭크 | 그래픽 랭크는 $\beta_0$, 아핀 랭크는 먼지 3개로 즉시 `3`으로 붕괴 |
| `Jarzynski` / `Crooks` 비평형 요동정리 | 단일 정적 웨이퍼에 물리 열앙상블이 없어 `Wave 2-3` 열적 이완/EBM 이상탐지로 환원 |
| 공간 생존분석(Competing-Risks Hazard) | 기존 공간 점과정·위험도 모형과 중복 |

---

## 3. 전체 6개 Wave · 18개(+1 보조) 후보 최종 현황 (자체 기각 ~36종)

> **아이디어 생성량 한계 도달 알림**: 물리학·수학의 거의 모든 핵심 패러다임(게임이론적 통계, 재규격화군/동역학계, 희소 그래프/고분자, 역문제/EIT, 순서론/부분순서, 등각기하, 양자중력, 대편차/핵생성, 대수위상/Hodge, 리만 곡률 흐름, 기하측도론/Varifold)을 한 바퀴씩 완전히 쓸었다.

### 최우선 CPU 반증 벤치마크 추천 **7-대장** (전부 학습 0회 · 읽기 전용 · 총 ~25분)
| 순위 | 코드 | 분야 | 핵심 수학적 불변량 | 선행연구 위험 |
| :---: | :---: | :--- | :--- | :---: |
| 1 | **`5-1`** | 양자중력 | 인과-집합 광원뿔 차원 $d_{\text{MM}}(\theta, \tau)$ | **사실상 0** |
| 2 | **`6-2`** | 리만 기하/OT | 올리비에-리치 곡률 $\kappa_{\text{OR}}$ & 먼지-다리 절단 플로우 | **낮음** |
| 3 | **`3-1`** | 고분자/희소 그래프 | 반역추적 WLC 스펙트럼 (+Tropical 극한) & $\oint d\theta$ | **낮음** |
| 4 | **`4-2`** | 확률 등각기하 | SLE$_\kappa$ 슬릿 사상 확산도 $\hat{\kappa}$ | **매우 낮음** |
| 5 | **`6-1`** | 대수위상 | 단순복합체 Hodge `grad / curl / harmonic` 분해 | **낮음** |
| 6 | **`6-3`** | 기하측도론 | 배리폴드 $\delta V$ 평균곡률 & 프라이스 $\Theta_1/\Theta_2$ 정류가능성 | **낮음** |
| 7 | **`3-2`** | 역문제/EIT | 이중 칼데론 DtN 경계 임피던스 $\Delta\Lambda^{\text{ins/cond}}$ | **낮음** |

*(데이터 자산형 확장 후보: `5-3` Boolean-OR 쿠프만/EDMD, `4-1` $O(2)$ 포함 포셋 Hasse-DAG, `1-1` 공간 e-Process 베팅, `2-2` 반사실 지우개 최소수리.)*
