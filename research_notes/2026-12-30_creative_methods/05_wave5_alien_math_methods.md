# WM-811K 5차(Wave 5) 이계(異界) 수학·물리 신규 방법론 탐색 (2026-12-30)

> **기준**: Wave 1~4에서조차 잘 쓰지 않았던 **양자중력(Causal Set Theory)**, **재료과학/대편차이론(Allen-Cahn 핵생성 최소작용)**, **동역학계 선형 연산자론(Boolean-OR Koopman/EDMD)** 세 분야에서 **유사도 0에 가까운 단일 원리 3종**을 도출한다.  
> **정직한 자체 검열 원칙**: 가짜 양자 용어나 고전 CV 기법의 이름 바꾸기(베리 위상, 아벨리안 모래더미, Eikonal 스켈레톤, GF(2) 패리티, Alpha-shape/TDA 등)는 모두 기각표에 보낸다.

---

## 1. Wave 5 파격 후보 Top 3

### 🪐 Wave 5-1 (전체 15개 중 독창성 최상위): **인과-집합(Causal Set) 알렉산드로프 광원뿔 차원 스펙트럼 분류기**
(*Discrete Causal-Set / Alexandrov Light-Cone Interval Classifier*)

> **발상의 출처**: 양자중력 이론(**Causal Set Theory**, Bombelli-Lee-Meyer-Sorkin 1987; **Myrheim-Meyer 시공 차원 추정기**, 1978).

#### 핵심 발상: 유클리드 공간을 버리고, **임시 "시간축 $\theta$" 위의 *로렌츠 광원뿔 부분순서*** 로 웨이퍼를 읽는다
원본 `(h, w)` 격자의 불량 die 집합 $F$ 에 대해 임의 각도 $\theta \in [0, \pi)$ 를 시간축 $t_\theta = x\cos\theta + y\sin\theta$, 수직축 $s_\theta = -x\sin\theta + y\cos\theta$ 로 두고, 광속 $c$ 광원뿔 부분순서를 정의한다:

$$d_i \prec_{\theta, c} d_j \iff t_\theta(d_j) - t_\theta(d_i) > \frac{1}{c}\,\big|s_\theta(d_j) - s_\theta(d_i)\big|$$

각 각도 $\theta$ (및 곡선형 `Scratch` 대응용 국소 지평선 $\Delta t \le \tau_{\max}$) 에서 두 가지 양자중력 관측량을 계산한다:
1. **순서율(Ordering fraction)** $r(\theta) = \frac{2\,\#\{(i,j): d_i \prec_{\theta,c} d_j\}}{|F|(|F|-1)}$ → **Myrheim-Meyer 유효 시공 차원** $d_{\text{MM}}(\theta)$ (1D 직선 체인 → **$d_{\text{MM}} = 1.0$**, 2D 포아송 먼지 → **$d_{\text{MM}} = 2.0$**!).
2. **알렉산드로프 다이아몬드 간격 분포** $N_k(\theta) = \#\{(i,j) : |\{m : d_i \prec m \prec d_j\}| = k\}$.

#### 왜 소형·단선·먼지 섞인 `Scratch`에 기적처럼 맞는가?
- **`Scratch` (1-die 틈 + 짙은 먼지 속에서도!)**: 광원뿔 다이아몬드는 **연결된 간선이 없어도 여러 die 틈을 자동으로 뛰어넘는다!** 시간축 $\theta$ 가 결함 방향 $\theta^*$ 와 맞는 순간, `Scratch` 위 불량들이 단일 전순서 체인(causal chain)으로 정렬되어 **$d_{\text{MM}}(\theta^*)$ 가 급락($2.0 \to 1.0$)하고 $r(\theta^*)$ 에 날카로운 스파이크**가 뜬다.
- **`Loc` / `Edge-Loc` / `none` 먼지 (`AUC 0.78` 군집 포함)**: 등방적 2D 분포 → 모든 $\theta$ 에서 $r(\theta)$ 평탄, $d_{\text{MM}}(\theta) \approx 2.0$!
- **`Donut` / `Edge-Ring`**: 내부가 빈 원환 → 각도 등방적이지만 **알렉산드로프 다이아몬드 내부 공동(hollow-core)에 의한 고유한 $N_k$ 분포**!
- **`fr == 0` 빈 웨이퍼**: 사건 0개 → **항등 `0`!**
- **정확한 `O(2)` 불변성**: $\theta \in [0, \pi)$ 곡선의 원형 고조파(`|F_m|`), 최솟값/최댓값/이방성 비율은 **증강·TTA 없이 100% `O(2)` 불변!**

- **선행연구 위험**: **사실상 0** (양자중력 외 산업 결함 분류·웨이퍼맵 적용 전례 전무).
- **현실적 위험**: 크게 휘어진(90° 호) `Scratch`는 단일 직선 시간축 $\theta$ 에 한 번에 담기지 않음 → 반드시 **국소 지평선 $\tau_{\max}$** (예: 웨이퍼 지름의 25~40%) 버전과 전역 버전 비교 필요. `|F|`가 클 때 $O(|F|^2)$ 연산 → `max 256` 표본화 또는 비트연산으로 `ms` 단위 해결.
- **최소 반증 실험(CPU 3분, 학습 0회)**: `fail_ratio` 동일 조건의 `Scratch / Loc / Donut / Edge-Ring / none` 각 200장(`Small < 1200` 분리!)에 대해 $\min_\theta d_{\text{MM}}(\theta, \tau)$ 및 $\max_\theta r(\theta) - \mathrm{mean}_\theta r(\theta)$ AUROC 측정.

---

### 🪐 Wave 5-2 (공정 물리학의 정면 역산): **역-핵생성 최소작용 분류기**
(*Inverse Reaction-Diffusion / Freidlin-Wentzell Critical-Nucleation Seed Classifier*)

> **발상의 출처**: 재료과학 상전이(Allen-Cahn 방정식) × 대편차이론(**Freidlin-Wentzell Minimum Action Path**).

#### 결함의 재정의: *"어떤 *가장 낮은 차원의 초기 씨앗(Critical Seed)* 이 공정 시간 동안 자라나 $X$ 를 만들었는가?"*
반도체 웨이퍼 불량은 실제로 물리 공정 중 **씨앗 핵생성 → 성장**의 결과물이다:

| 클래스 | 최소작용 초기 씨앗(Seed)의 위상·동역학 |
|---|---|
| **`none`** | **초임계 씨앗 `0`개** (모든 국소 요동이 임계 반경 $R_c$ 미만) |
| **`Center`** | **원점 `0D` 점 씨앗 `1`개** → 등방 확산 |
| **`Loc` / `Edge-Loc`** | **비원점 `0D` 점 씨앗 `1`개** (내부 vs $\partial\Omega$ 고정) |
| **`Edge-Ring`** | **내부 씨앗 `0`개** (오직 원주 경계 $\partial\Omega$ 유입 조건!) |
| **`Donut`** | **원환 `1D` 고리 씨앗 `1`개** (반경 $r_0$) |
| **`Scratch`** | **질주하는 `0D` 이동 점광원 `1`개** (관성 속도 $\vec{v}(t)$ — **`1-die` 틈도 탄도 관성으로 관통!**) |
| **`Random` / `Near-full`** | 희소 씨앗으로 환원 불가 (**전역 균일 핵생성**) |

- **Wave 2-2(반사실 지우개)와의 결정적 차이**: Wave 2-2는 `X`에서 마스크를 *지워* `none`으로 수리하지만, Wave 5-2는 `0`에서 **단일 물리 반응-확산 순전파 법칙의 최소 씨앗 차원·경계 조건·탄도 속도 $\vec{v}$** 로 `X`의 *탄생 기원*을 역산한다.
- **선행연구 위험**: **매우 낮음** (`PINN` 일반 기법은 있으나, 웨이퍼 9클래스를 **핵생성 씨앗 차원·경계/탄도 동역학 분류**로 정식화한 선례 없음).
- **현실적 위험 (가장 냉정하게)**: 15개 후보 중 **미분 가능 역최적화 구현 난도가 가장 높고** 해의 다중성(degeneracy) 위험이 있음. **먼저 단순한 탐욕/해석적 "등방 확산 vs 탄도 이동 씨앗" 잔차 비교로 5분 반증**한 뒤에만 구현한다.

---

### 🪐 Wave 5-3 (`638K` 비라벨 × 닫힌-형식 선형 연산자론!): **Boolean-OR 쿠프만(Koopman/EDMD) 스펙트럼 분류기**
(*Boolean-OR Semigroup Koopman Operator Classifier*)

> **발상의 출처**: 비선형 동역학계·유체역학(**Koopman Operator**, 1931; **Extended Dynamic Mode Decomposition, EDMD**, Williams et al. 2015).

#### Wave 2-1(RG 궤적 흐름)의 **비학습 · 닫힌 형식(Closed-Form) 승격판!**
`Wave 2-1`은 신경망 `Neural ODE`로 `dz/dτ = g_φ(z)`를 학습해야 했지만, **Koopman 연산자론**은 **비선형 `Boolean-OR` die-병합 반군 $\mathcal{T}_{\Delta\tau}$** 의 동역학을 **고차원 관측량 공간 $\Psi(X) \in \mathbb{R}^D$ 위에서 *단 하나의 선형 행렬* $\mathcal{K}_{\Delta\tau}$ 로 정확히 선형화**한다!

$$\mathcal{K}_{\Delta\tau} = \arg\min_{K} \sum_{X \in \mathcal{U}_{638\text{K}}} \big\|\Psi(\mathcal{T}_{\Delta\tau}(X)) - K\,\Psi(X)\big\|_2^2 \quad (\text{Ridge 닫힌 해, 역전파 0!})$$

*(단, $\Psi(X)$ 는 `fail_ratio`, 반경 고리 밀도, 다중 스케일 연결성/비등방 모멘트, 국소 최대 덩어리 등 수십~수백 차원 관측량 사전 — 선택적으로 경량 자기지도/랜덤 푸리에 특징 병행.)*

#### 고유값 $\lambda_j$ · 고유함수 $\varphi_j(X) = \langle v_j, \Psi(X)\rangle$ 가 뜯어내는 스케일 동역학
- **고정점 고유모드 ($\lambda \approx 1$)**: `fr=0` 빈 웨이퍼, `Near-full`, `Edge-Ring`/`Donut` 반경 불변성!
- **등방 포아송 팽창 모드**: `0D` `none` 먼지 (`p' = 1 - (1-p)^k`)!
- **1D 이방성 지속 모드**: `Scratch` (`k`배 병합에도 방향성·길이가 보존되는 특이 고유모드)!
- **추론 비용**: **단 1회 행렬곱** (GPU 불필요, **역전파 0회, 가짜 결함 0개, 의사라벨 0개**!).
- **추가 확장**: `Boolean-OR` 성기게 만들기뿐 아니라 **형태학적 팽창(dilation) 반군** $\mathcal{D}_r$ 과 **이중 쿠프만 연산자**로 확장 가능!

- **선행연구 위험**: **낮음** (`Koopman/EDMD`는 시간-시계열 유체·제어 분야 기법 — **이산 웨이퍼맵 `638K`의 공간적 `Boolean-OR` 스케일링 반군에 EDMD를 적용**한 선례는 확인한 범위에서 없음).
- **현실적 위험**: 고정 관측량 $\Psi(X)$ 를 잘못 고르면 단순 다항식 `1-(1-p)^k`만 근사할 위험 → **반드시 `fail_ratio` 통제 후 잔차 고유모드 $\varphi_j(X)$ 의 선형 분리도**를 먼저 잰다!
- **최소 반증 실험(CPU 5분, 학습 = Ridge 1회!)**: 비라벨 2만 장의 `(X, T_{×2}(X))`로 $\mathcal{K}$ 를 닫힌 형식으로 구하고, **단순 `fail_ratio` + `Ψ(X)` 직접 입력 대비 쿠프만 고유투영 $\varphi_j(X)$ 가 추가 분리도를 주는지** 측정.

---

## 2. 스스로 기각한 Wave 5 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| 베리 위상 / 아하로노프-봄 위상 / 브라운 회절 | 회절 강도는 단순 파워 스펙트럼(위상 폐기), 베리 위상은 실질 근거 없는 유사 양자 명명 |
| Eikonal 파면 / Medial Axis(Blum Shock Graph) | 고전 CV 스켈레톤(1967) 중복 |
| Helmholtz-Hodge 벡터장 분해 | 이진 스칼라장의 기울기 $\nabla X$는 항등적으로 curl-free |
| 블라인드 사분면 Peer-Prediction 합의 | 짧은 한 사분면 `Scratch` 미검출 + `Noise2Self`/분할 자기예측 인접 |
| 탄성 네트워크(ENM) 진동 모드 | `Wave 3-1` / 그래프 라플라시안 스펙트럼 차원과 중복 |
| `GF(2)` XOR 영공간/패리티 코딩 | 먼지 die 1개 반전으로 패리티 100% 붕괴 (잡음 취약) |
| 아벨리안 모래더미(Abelian Sandpile) 눈사태 | 정수 반올림이 달린 이산 푸아송 응답 → `Wave 3-2` 칼데론 DtN과 중복 |
| Alpha-Shape / Voronoi 빈 원 필터레이션 | `TDA` / Čech 지속 호몰로지(1983) 중복 |
| 비대칭 $L_0^-/L_0^+$ 최소 편집 반사실 거리 | `L0` 반사실/XAI(`Cohen et al. 2019`류) 인접 — 별도 보조 지표로는 유용 |
| `Max-Plus` 열대(Tropical) 대수 경로 | **기각 아님 — `Wave 3-1`의 $\gamma \to \infty$ 영온도 극한(확장판)** 으로 통합 관리! |

---

## 3. 전체 5개 Wave · 15개 후보 최종 현황 (자체 기각 30+종)

| Wave | 코드 | 방법론 | 가장 독창적 한 줄 무기 | 선행연구 위험 | 반증 비용 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **5** | **5-1** | **인과-집합(Causal Set) 광원뿔 차원** | 틈 건너뛰는 로렌츠 다이아몬드 + $d_{\text{MM}}: 2\to 1$ 붕괴 | **사실상 0** | **CPU ~3분** |
| **5** | **5-2** | 역-핵생성 최소작용 씨앗 분류기 | `0D`/경계/`1D` 탄도 속도 기원 역산 | 매우 낮음 | CPU ~5분(간이) |
| **5** | **5-3** | **Boolean-OR 쿠프만(EDMD) 연산자** | `638K` 닫힌 형식 선형화, 역전파 `0` | **낮음** | **CPU ~5분** |
| **4** | **4-2** | **SLE$_\kappa$ 등각 슬릿 확산도** | 보편 상수 $\kappa$: 균열 `0` vs 먼지 `6` | **매우 낮음** | **CPU ~5분** |
| **4** | **4-1** | **$O(2)$ 포함 부분순서 Hasse-DAG** | `fr=0 58K`=$\bot$, 성숙한 `superset`으로 역추론 | **낮음** | **CPU ~5분** |
| **4** | 4-3 | `none`-백색화 바이코히런스 | 위상 결합으로 `none AUC 0.78` 소거 | 중 | CPU ~3분 |
| **3** | **3-1** | **반역추적 웜라이크 체인 (+Tropical 극한)** | 먼지 허브 회피 + 감김수 $\oint d\theta$ + `O(2)` | **낮음** | **CPU ~3분** |
| **3** | **3-2** | **이중 칼데론 DtN 경계 임피던스** | 전 `(h,w)` → 단일 $M\times M$ 원환, 1-die 균열 | **낮음** | **CPU ~5분** |
| **3** | 3-3 | 공선 네마틱 쿠라모토 동기화 | 강자성 잠김 vs 덩어리 좌절 | 중 (`AKOrN`) | CPU ~5분 |
| **2** | 2-1 | Boolean-OR 반군 RG 궤적 흐름 | `5-3`의 비선형 신경 ODE 버전 | 낮음 | CPU/GPU ~10분 |
| **2** | 2-2 | 반사실 지우개 최소수리 분류기 | `none 5,895장` 수리 다양체 + 공짜 마스크 | 낮음~중하 | CPU/GPU ~10분 |
| **2** | 2-3 | 네마틱/등방 열적 상전이 | 방향성 임계 온도 | 중 (`CRF`) | 보류 |
| **1** | 1-1 | 공간 e-Process 베팅 분류기 | `Ville` 오탐 상한 + 공짜 `D4` 평균 | 낮음~중하 | GPU ~5분 |
| **1** | 1-2 | Boolean-OR 원상 잠재 증인 | 정상 die `0` 하드 증명서 | 중 | CPU 몇 분 |
| **1** | 1-3 | 실제 `none` OR-중첩 블라인드 분리 | `X = B ∨ D` 정확한 배경 라벨 | 중상 | 보류 |

---

## 4. 즉시 검증 추천: **5-대장 초고속 CPU 반증 벤치마크 (~15분, 학습 0회)**

선행연구 위험이 가장 낮으면서 수식이 서로 완전히 직교하는 **5개 대표 선수**를 숨긴 학습셋(`fail_ratio` 매칭, Val/Test 완전 격리)에서 나란히 찔러본다:

1. **`5-1` 인과-집합 광원뿔 차원** ($d_{\text{MM}}(\theta), r(\theta)$) — 양자중력
2. **`3-1` 반역추적 웜라이크 체인 (+ Tropical 극한)** ($\lambda_L(\gamma), \oint d\theta$) — 고분자/희소 그래프
3. **`4-2` SLE$_\kappa$ 등각 슬릿 확산도** ($\hat{\kappa}$) — 확률 등각기하
4. **`3-2` 이중 칼데론 DtN 경계 임피던스** ($\Delta\Lambda^{\text{ins}}, \Delta\Lambda^{\text{cond}}$) — 역문제/EIT
5. **`5-3` Boolean-OR 쿠프만(EDMD)** ($\varphi_j(X)$ on `638K`) — 동역학계 연산자론

*(단 한 줄의 저장소 코드도 수정하지 않고 스크래치 폴더에서 읽기 전용으로 실행 가능.)*
