# WM-811K 3차(Wave 3) 패러다임 파괴형 신규 방법론 탐색 (2026-12-30)

> **기준**: Wave 1(게임이론적 통계·관측 다면체)과 Wave 2(RG 흐름·반사실 수리)에서조차 유지했던 마지막 암묵적 전제 — **"픽셀/특징맵 공간의 CNN 합성곱으로 본다"** — 마저 완전히 버린다.  
> 수학·물리학의 **역문제(Calderón EIT)**, **희소 그래프 스펙트럼/고분자 물리(Non-Backtracking Worm-Like Chain)**, **비선형 동역학/액정 상전이(Collinear Nematic XY-Spin)**에서 **전혀 다른 연산자**로 웨이퍼를 표현·분류한다.  
> **공통 원칙**: 합성 가짜 결함 0개, 의사라벨 0개, 원본 `(h, w)` 격자 직접 연산, `fr=0` 빈 웨이퍼에서 항등 `0`, 정확한 `O(2)` 회전·반전 불변성(또는 순환 등변성).

---

## 1. Wave 3 파격 후보 Top 3

### 🏆 Wave 3-1 (전체 3개 Wave 통틀어 가장 날카로움): **반역추적 웜라이크 체인 전이 연산자 스펙트럼** (*Non-Backtracking Worm-Like-Chain Transfer Operator*)

> **발상의 출처**: 희소 네트워크 스펙트럼 구출(**Hashimoto Non-Backtracking Matrix**, Krzakala et al., PNAS 2013) × 고분자 물리(**Worm-Like Chain / Kratky-Porod 굽힘 강성**).

#### 왜 기존 CNN·일반 그래프 라플라시안이 `none` 먼지 속 `Scratch`를 놓치는가?
희소 그래프에 배경 먼지(`none`)가 섞여 있으면, 일반 인접행렬 $A$와 라플라시안 $L$의 고유벡터는 **고차수 먼지 뭉치(hub/dust cluster)에 국소화(localization)** 되어 얇고 긴 1D 선(`Scratch`)에 맹목이 된다.  
기존 Hashimoto 행렬은 이 문제를 풀지만, 열린 선(`Scratch`)은 닫힌 사이클이 없어 그대로 쓰면 **nilpotent(고유값 0)** 로 소멸한다.

#### 핵심 연산자 (CNN 0, 가짜 결함 0, 의사라벨 0)
원본 `(h, w)` 격자의 불량 die 사이 방향성 간선 $e = (u \to v)$ (1-die 틈을 건너뛰는 거리 $r \le 2$ 간선 포함)를 상태로 두고, **역추적 금지($w \ne u$) + 굽힘 강성(turning stiffness) $\gamma \ge 0$** 전이 연산자를 정의한다:

$$T_\gamma\big((u\!\to\!v),\;(v\!\to\!w)\big) = \mathbf{1}[w \ne u] \cdot \exp\!\Big(\gamma \cos\angle(\vec{uv}, \vec{vw}) - \eta \|\vec{vw}\|\Big)$$

*(*개선 옵션*: 열린 `Scratch`의 경계 소멸을 막기 위해 **끝점 반사/양방향 결합** 또는 유한 길이 $L$ 경로 가중합 **Lyapunov 성장률 $\lambda_L(\gamma) = \frac{1}{L}\log(\mathbf{1}^\top T_\gamma^L \mathbf{1})$** 을 함께 사용.)*

#### 강성 $\gamma \in [0, \gamma_{\max}]$ 스윕만으로 나타나는 클래스별 상전이 지문
| 클래스 | 등방($\gamma=0$) | 강직($\gamma \gg 0$) | 주 고유벡터 $\psi_1(\gamma)$ 의 위상 지표 |
|---|---|---|---|
| **`none` (군집 포함)** | 소규모 생존 | **지수적 붕괴** ($\lambda(\gamma)/\lambda(0) \downarrow\downarrow$) | 무작위 방위각, 감김수 `0` |
| **`Loc` / `Edge-Loc`** | **강하게 생존** (2D 덩어리) | **급격히 붕괴** (꺾임 없인 탈출 불가) | 국소 영역 집중, $\langle r \rangle$ (중앙 vs 가장자리) |
| **`Scratch` (끊긴 곡선 포함!)** | 먼지에 묻힘 | **강직 구간에서 우세 생존!** (곡률은 $\frac{1}{2}\kappa^2$만 약하게 감점) | **주 고유벡터가 곧 `Scratch` die 추출!** 열린 궤적(감김수 $\oint d\theta \approx 0$) |
| **`Donut` / `Edge-Ring`** | 강하게 생존 | **이론적 최댓값 생존!** (닫힌 원형 고리 → 끝점 손실 0) | **위상 감김수 $\oint d\theta = \pm 2\pi$** + $\langle r \rangle$ 로 `Donut`/`Edge-Ring` 구분 |
| **`fr == 0` 빈 웨이퍼** | **항등 `0`** | **항등 `0`** | 간선 집합 $\emptyset$ → 원리적으로 오탐 불가 |

- **추가 강점**:
  - **100% 정확한 `O(2)` 회전·반전 불변성** + **die 수 정규화 반경 $r \in [0,1]$ 기반 크기 불변성**.
  - 학습형 확장: 고정 $\cos\Delta\theta$ 대신 **작은 $SE(2)$-불변 커널 $K_\theta(\Delta\theta, \|\vec{vw}\|, r_v)$** 로 만들면, 수동 설계 없이 단 몇천 파라미터의 신경 스펙트럼 분류기가 된다.
  - 희소 행렬 `power iteration`으로 **CPU에서 웨이퍼당 수 ms 이내**.
- **냉정한 위험 & 선행연구 경계**:
  - 부품: `Hashimoto non-backtracking matrix`(2013), `Directed Line Graph NN`(Chen et al., ICLR 2019), `Perceptual grouping / curvature continuity`(고전 CV).
  - **남는 독창성**: **굽힘 강성 $\gamma$ 스윕에 따른 반역추적 고분자 전이 연산자의 스펙트럼 상전이 + 위상 감김수($\oint d\theta$)** 로 이산 결함 맵(`Scratch` vs `Loc` vs `none` 먼지 vs 폐곡선)을 분류하는 구조. *(투고 전 직접 검색 필수.)*
  - **핵심 반증 위험**: (1) `Scratch`가 짧고 먼지가 짙을 때 유한 길이 Lyapunov 성장률에서도 `none`보다 높게 남는가? (2) `2-die` 굵은 `Scratch`가 `Loc` 덩어리처럼 꺾일 때도 직진 성분이 충분히 우세한가?
- **최소 반증 실험(CPU 3분, 학습 0회)**:
  - 숨긴 학습셋에서 **`fail_ratio`를 맞춘** `Scratch / Loc / Edge-Loc / Donut / Edge-Ring / none` 각 200장에 대해 $\lambda_L(\gamma)/\lambda_L(0)$ ($\gamma=0,2,4,8$)와 감김수 $\oint d\theta$, 평균 반경 $\langle r \rangle$ 을 계산해 클래스별 AUROC/AUPRC 측정.

---

### 🏆 Wave 3-2 (관측 물리 역문제의 완전한 뒤집기): **이중 칼데론 경계 임피던스 연산자** (*Dual Calderón / DtN Boundary Impedance Operator*)

> **발상의 출처**: 수학적 물리학·의료영상 역문제(**Electrical Impedance Tomography / Calderón Problem**, 1980) 및 전력망 **Kron Reduction**.

#### 핵심 발상의 역전
기존 EIT는 "경계 전압을 재서 내부 전도도를 *복원*"한다. 여기서는 방향을 정반대로 뒤집어, **이미 알고 있는 원본 `(h, w)` 이진 결함 맵을 전도도 매질로 보고 *경계 간 저항(임피던스) 행렬 $\Lambda_X$* 로 사상**한다.

원본 유효 die 그래프 라플라시안 $L_X$ 를 테두리 경계 die 집합 $B$ 와 내부 die 집합 $I$ 로 분할하면(Schur complement):
$$\Lambda_X = L_{BB} - L_{BI} L_{II}^{-1} L_{IB}, \qquad \Delta\Lambda_X = \Lambda_X - \Lambda_0$$

**이중 전도도 대조(Dual Insulating + Conducting Mode)**:
1. **절연 균열 모드($\sigma_{\text{fail}} = \epsilon \ll 1,\; \sigma_{\text{good}} = 1$)**: `Scratch`가 원판을 가르는 **1-die 얇은 절연 벽**이 되어, 반대편 호 사이의 저항이 **폭발적으로 상승**! *(소형 `20×20` 웨이퍼의 `1-die` 선도 전류 차단력 100% — CNN 풀링 뭉개짐이 원리적으로 없음!)*
2. **전도성 필라멘트 모드($\sigma_{\text{fail}} = 1/\epsilon \gg 1,\; \sigma_{\text{good}} = 1$)**: `Scratch`가 **1-die 단락(short) 도선**으로 작동 — 작은 1-die 틈이 있어도 정전용량/소프트 커플링으로 **선 방향을 따라 전류가 쏠림**!

#### 왜 모든 제품 격자 `(h, w)`가 *단 하나의 좌표계*로 자동 정렬되는가?
- 테두리 경계 $B$ 를 등각 전극 $M$개(예: $M=32$ 또는 $64$)로 사영하면, **`15×15` 웨이퍼든 `96×96` 웨이퍼든 정확히 동일한 $M \times M$ 원환 행렬 $\big(\Delta\Lambda_X^{\text{ins}},\;\Delta\Lambda_X^{\text{cond}}\big)$** 이 된다!
- **웨이퍼 회전 = $S^1 \times S^1$ 토러스 위의 정확한 순환 이동(cyclic shift)!**
- **`none` / `Random` 먼지**: 동일 불량률에서도 **Maxwell-Garnett 유효 매질 이론**을 따라 등방적 저항 변화만 유발.
- **`Edge-Ring`**: 대각선($\theta_i \approx \theta_j$) 전체의 균일한 접촉 저항 증가.
- **`Donut`**: 둘레 전류는 보존되고 내부 관통 현(chord, $|\theta_i - \theta_j| \approx \pi$)만 등방 차단.
- **`Center`**: 최장 현($\theta_j \approx \theta_i + \pi$)에 선택적 집중.
- **`Loc` / `Edge-Loc`**: 단일 각도 섹터의 국소 그림자.
- **`fr == 0` 빈 웨이퍼**: $\Delta\Lambda_X = \Lambda_0 - \Lambda_0 \equiv \mathbf{0}$ **항등 `0`!**

- **냉정한 위험 & 선행연구 경계**:
  - Calderón/EIT(1980), 전력망 `Kron reduction`, 그래프 `effective resistance`는 확립된 수학 도구. **이것을 알려진 이산 결함 맵의 크기-불변·1-die 민감 분류 연산자로 전환(특히 절연/전도 이중 모드)** 한 웨이퍼/비전 선행연구는 확인한 범위에서 없음(투고 전 직접 검색 필수).
  - **치명 위험**: (1) 실제 `Scratch`가 테두리에서 멀고 틈이 많으면 절연 균열 모드의 전류 우회로 신호가 약해짐, (2) 원판 중심 부근의 짧은 `Scratch`는 테두리 전극까지의 거리가 멀어 감쇠됨(해결책: 스크리닝된 헬름홀츠 항 + 전도 모드 병행, 또는 경계 외 내부 프로브 격자 추가 시 차별성 희석 주의).
- **최소 반증 실험(CPU 5분, 학습 0회)**:
  - `M=32` 전극 `ΔΛ_ins, ΔΛ_cond`를 `Scratch/Loc/Edge-Loc/Donut/Edge-Ring/Center/none` 각 150장(특히 **`Small < 1200` 별도 확인**)에 계산해 단순 선형 분류기/로지스틱 회귀 AUC 확인. *(CNN 없이 순수 물리 임피던스 행렬만으로 `Small Scratch vs Loc vs none`이 얼마나 갈리는가?)*

---

### ⚖️ Wave 3-3 (예비 — 선행연구 인접도 명시): **공선 네마틱 쿠라모토 위상 동기화** (*Collinear Nematic XY-Spin Phase Locking*)

> **발상의 출처**: 비선형 동역학·액정 물리(Kuramoto 모델, XY 스핀 좌절 현상).

- **핵심**: 각 불량 die $d$ 에 무방향 나침반(네마틱 디렉터, $\phi_d \in [0, \pi)$)을 부여하고, 다음 공선(collinear) 결합 동역학을 $K$스텝 전개한다:
  $$\dot{\phi}_d = \sum_{d' \in \mathcal{N}(d)} w_{dd'}\,\sin\!\big(2(\phi_{d'} - \phi_d)\big)\,\cos\!\big(2(\phi_d - \alpha_{dd'})\big)$$
- **창발하는 상(Phase) 구분**:
  - **`Scratch`**: 긴 막대처럼 자발적 **강자성 네마틱 잠김** ($S \approx 1$, 반경 대비 자유 각도).
  - **`Edge-Ring` / `Donut`**: 원주 접선 방향 잠김 ($S \approx 1$, $\cos 2(\phi_d - \theta_d^{\text{pos}}) \approx -1$, 감김수 $w=+1$).
  - **`Loc` / `Edge-Loc`**: 등방 2D 덩어리가 공선 항을 **좌절(frustration)** 시켜 $S \approx 0$.
  - **`none` 먼지 / `Random`**: 무질서 상자성 상($S \approx 0$).
  - **`fr == 0`**: `0` 스핀 → 항등 `0`.
- **정직한 선행연구 경고**: `Tensor Voting`(Medioni et al. 2000) 및 **`AKOrN` (Artificial Kuramoto Oscillatory Neurons, Miyato et al., ICLR 2025)** 와 진동자/방향 그룹핑 계열이 인접! 단독 신방법론 주장은 Wave 3-1·3-2보다 방어가 약하므로 **예비 카드**로 둔다.

---

## 2. 스스로 기각한 Wave 3 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| `gzip` / 신경망 압축기 기반 분류 | `Jiang et al. (ACL 2023)` 등 보편 압축 분류 선행연구 중복 |
| 형태학적 개폐/granulometry / 지속 호몰로지(`TDA`) | 고전 수리형태학·`TDA` 중복 + 끊긴 `Donut`에서 `β₁=1` 붕괴 |
| Fisher Score 벡터 (on `none` 에너지) | `Fisher Vector (1999/2010)` 및 `GradNorm (NeurIPS 2021)` 중복 |
| `MaxEnt` / Ising 2점·3점 누적량 잔차 | 신경과학/물리 `MaxEnt` 이상탐지(Schneidman 2006) 중복 |
| CMP/로봇팔 원호(circular-arc) 좌표계 차트 MoE | 일반화 허프 변환(Generalized Hough) + 좌표계 MoE로 보여 Gate 1 방어 취약 |
| `Lot`/재측정 `33,043`쌍 변화 분포 학습 | `r2_claude.md` 실측 `AUC 0.509`로 변화가 거의 무작위임이 이미 반증됨 |
| Prototypical / Relation / Matching Net | 희소 클래스 `48장`에 대한 표준 메트릭 학습과 중복 |
| `LOT` (선형 최적수송) 임베딩 | `Wang et al. (2013)` 등 선형 최적수송 중복 |

---

## 3. 전체 3개 Wave 최종 통합 순위 (신규성 × 문제 적합성 × 반증 비용)

| 통합 순위 | Wave | 방법론 | 가장 큰 무기 | 선행연구 위험 | 반증 비용 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **1** | **3-1** | **반역추적 웜라이크 체인 전이 연산자 스펙트럼** | `none` 먼지 속 `1D Scratch` 스펙트럼 구출 + 감김수 위상 구분 + `O(2)` 불변 + `fr=0 → 0` | **낮음** | **CPU ~3분 (학습 0)** |
| **2** | **3-2** | **이중 칼데론 경계 임피던스 연산자 ($\Delta\Lambda_X$)** | 전 `(h,w)` → 단일 $M\times M$ 원환 정렬 + 소형 1-die 균열 저항 폭증 + `fr=0 → 0` | **낮음** | **CPU ~5분 (학습 0)** |
| **3** | **2-1** | **Boolean-OR 반군 RG 궤적 흐름** | `638K` 비라벨 궤적 무료 활용 + `Small/Large` 단일 궤적 통합 | **낮음** | CPU/GPU ~10분 |
| **4** | **1-1** | **공간 마팅게일 베팅 분류기 (e-Process)** | `none 5,895장` 활용 + `Ville` 유한표본 오탐 상한 + 무료 `D4` 평균 | 낮음~중하 | GPU ~5분 |
| 5 | 2-2 | 반사실 지우개 최소수리 분류기 | `none 5,895장` 수리 다양체 + 공짜 세그멘테이션 마스크 | 낮음~중하 | CPU/GPU ~10분 |
| 6 | 3-3 | 공선 네마틱 쿠라모토 위상 동기화 | 틈 건너뛰는 강자성 위상 잠김 vs 덩어리 좌절 | 중 (`AKOrN`, Tensor Voting) | CPU ~5분 |
| 7 | 1-2 | Boolean-OR 원상 잠재 증인 다면체 | 정상 die `0` 하드 증명서 활용 | 중 | CPU 몇 분 |
| 8 | 2-3 | 네마틱/등방 열적 상전이 응답 | 방향성 생존 임계 온도 | 중 (CRF 인접) | 보류 |
| 9 | 1-3 | 실제 `none` OR-중첩 블라인드 분리 | `X = B ∨ D` 정확한 분리 라벨 | 중상 (PU/MIL) | 보류 |

---

## 4. 추천 실행 전략 (단 한 번의 가장 빠른 CPU 3종 반증)

모두 **기존 저장소 코드 무수정 · Val/Test 미접촉 · 숨긴 학습셋 읽기 전용**으로 10~15분 안에 1~3위(`Wave 3-1`, `Wave 3-2`, `Wave 2-1`)를 나란히 찔러볼 수 있다.

1. **`Wave 3-1` (CPU ~3분)**: `fail_ratio` 매칭 `Scratch / Loc / Donut / Edge-Ring / none`에서 $\lambda_L(\gamma)/\lambda_L(0)$ + 감김수 $\oint d\theta$ 분리 AUROC 확인.
2. **`Wave 3-2` (CPU ~5분)**: `M=32` `ΔΛ_ins, ΔΛ_cond`의 `Small < 1200` `Scratch vs Loc vs none` 분리 AUROC 확인.
3. **`Wave 2-1` (CPU ~5분)**: `fail_ratio` 매칭 표본에서 `OR ×2` 변화량 벡터의 클래스 분리도 확인.

**중단 규칙**: 3개 중 `fail_ratio` 통제 하에서도 실제로 클래스 분리 신호를 내는 **최대 1개**만 골라 (a) 정식 웹/학술 선행연구 검증(Gate 1)과 (b) `0.13M` `R0/R1` 정면 비교 프로토타입(Gate 2)으로 진행한다. 모두 약하면 탐색을 마감하고 기존 실증 자산으로 정리한다.
