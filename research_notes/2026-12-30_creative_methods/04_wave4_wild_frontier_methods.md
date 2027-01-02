# WM-811K 4차(Wave 4) 초파격 프론티어 신규 방법론 탐색 (2026-12-30)

> **기준**: Wave 3에서조차 유지했던 마지막 암묵적 전제 — **"웨이퍼 1장을 독립된 객체로 보고, 사람이 미리 고른 단일 국소 물리 연산자만 씌운다"** — 마저 해체한다.  
> 이번에는 **순서론/반사실 부분순서(Inclusion Poset)**, **확률 등각기하(Schramm-Loewner Evolution, SLE$_\kappa$)**, **천체물리/중력파 위상 결합(Bicoherence)** 세 개의 완전히 다른 세계에서 **기존 9개와 겹치지 않는 3종**을 도출한다.

---

## 1. Wave 4 초파격 후보 Top 3

### 🌌 Wave 4-1 (전체 12개 중 `638K` 자산 활용도 1위): **$O(2)$-몫 포함 부분순서(Inclusion Poset) 도달확률 분류기**
(*$O(2)$-Quotiented Monotone Inclusion Poset / Hasse-DAG Classifier*)

> **발상의 출처**: 순서론·조합론(**Boolean Lattice / Hasse Diagram & Möbius Inversion**) × WM-811K 실측 **불량 누적 비대칭성(`r2_claude.md`: `33,043`쌍 중 `98.8%` 단조 누적!)**.

#### 기존 `label_prop` / 메트릭 학습이 실패한 이유
- 기존 `label_prop`(Iscen et al., CVPR 2019)은 특징 공간의 **대칭(undirected) kNN 그래프**를 쓴다. 그래서 희미한 `Scratch`(`fr=0.02`)와 `none` 먼지(`fr=0.02`)가 서로 양방향으로 뒤섞이고, `58,328`장의 빈 웨이퍼(`fr=0`)는 잡음 덩어리로 방치된다.

#### 핵심 재정의: **단조 물리 포함 관계의 유향 DAG $(\mathcal{U}, \subseteq_{O(2)})$**
웨이퍼 두 장 $X, Y$ 사이에 **$O(2)$ 정렬(회전·반전) 후 부분집합 포함 관계**가 성립할 때만 단방향 간선을 연결한다:
$$X \preceq_{O(2)} Y \iff \max_{g \in O(2)} \frac{|X \cap g(Y)|}{|X|} \ge 1 - \epsilon \quad \text{및} \quad |X| < |Y|$$

- **최하단 원소($\bot$)**: **`58,328`장의 `fr == 0` 빈 웨이퍼 전체!** ($\emptyset \preceq X\;\forall X$)
- **최상단 원소($\top$)**: `Near-full` (`fr ≈ 1`).
- **결정적 마법 — "위쪽 원뿔(Upper Cone)로 아래쪽 미약한 결함을 판정한다"**:
  - **희미한 `Scratch` (`fr = 0.02`)**: 픽셀 거리(Jaccard/코사인)로는 `none`과 비슷하지만, **그 위쪽 원뿔($X \preceq Y$)** 에는 **명확하고 성숙한 `Scratch` (`fr = 0.08–0.15`)** 들이 정렬되어 앉아 있다! 반면 `none` 먼지의 위쪽 원뿔은 무작위/등방적 `none` 및 모든 클래스에 균일하게 퍼져 특이성이 없다.
  - **`Donut` / `Center` / `Edge-Ring`**: 각각 자신의 성숙한 상위 원뿔을 가진다.
  - 추론 시 단일 모델 제약이 필요하면: 이 Hasse-DAG의 상향/하향 도달확률 분포 $p^{\uparrow}(c \mid X)$ 를 **`0.13M` 학생 모델의 타깃**으로 증류(또는 `Order Cone` 손실로 임베딩)해 **1-forward**로 실행한다.

#### 냉정한 위험 & 선행연구 경계
- **가까운 선행연구**: `Label Propagation`(Iscen et al., CVPR 2019 — 대칭 그래프), `Order Embeddings`(Vendrov et al., ICLR 2016 — 지도 계층 콘 임베딩).
- **남는 독창성**: **실제 `638K` 비라벨 웨이퍼의 $O(2)$-불변 물리적 부분집합 포함 DAG**($\bot = \{\text{fr}=0\}$ 포함, `98.8%` 실측 단조 누적 근거!)를 구성해 **성숙한 상위 원뿔(`superset`)로부터 희미한 소수 결함(`subset`)을 역추론**하는 발상. *(투고 전 직접 검색 필수.)*
- **핵심 반증 위험**: (1) 실제 `Scratch`는 위치·곡률이 매 웨이퍼마다 달라서, $O(2)$ 정렬만으로 *다른 제품/위치의 성숙한 `Scratch`*에 깔끔하게 포함되지 않을 수 있음(해결책: `O(2)` 대신 `SE(2)` 강체 이동+회전, 혹은 반경 보존 정렬). (2) 희소 집합 $X$ (`fr=0.01`)는 **밀도가 높은 `Near-full` / `Random` 웨이퍼 아무거나에 공짜로 포함**되는 **상위 포화 지름길**이 있음 → 반드시 **밀도비 $|Y|/|X|$ 제한 또는 특이도(lift) 보정**이 필요!
- **최소 반증 실험(CPU 3~5분, 학습 0회)**:
  - 숨긴 학습셋에서 `fr ≤ 0.04`인 희미한 `Scratch` 100장과 동일 `fr`의 `none` 100장을 뽑고, **`|Y|/|X| ∈ [1.5, 4.0]` 범위의 성숙한 클래스별 후보**에 대한 $O(2)$-정렬 포함률 $\max_{g} |X \cap g(Y)|/|X|$ 의 **대칭 Jaccard/코사인 대비 추가 분리도(AUROC)** 를 측정한다.

---

### 🌌 Wave 4-2 (수학적 파격성·선행연구 안전성 1위): **슈람-뢰브너 진화(SLE$_\kappa$) 구동함수 확산도 분류기**
(*Discrete Conformal Slit-Map / SLE$_\kappa$ Diffusivity Signature*)

> **발상의 출처**: 2D 통계물리·확률 등각기하(**Schramm-Loewner Evolution**, Schramm 2000; Smirnov 2001, **Fields Medal 2010**).

#### 결함의 재정의: **위상·기하가 아니라 "등각 슬릿 진화의 *보편 확산도 $\kappa$*"**
복잡하게 휘거나 울퉁불퉁한 2D 곡선/경계를 **리만 사상(Schwarz-Christoffel / Zipper Slit-Map)** 으로 상반평면 $\mathbb{H}$ 에 순차적으로 펼쳐 내면, 곡선의 모든 복잡한 기하가 **단 1차원의 실수 구동함수(driving function) $U_t \in \mathbb{R}$** 로 압축된다.  
통계물리학의 대정리에 따르면 **어떤 격자 모양·크기(`(h, w)`)·회전이든 상관없이** 확산도 $\kappa = \lim \mathrm{Var}(U_t)/t$ 가 기전의 **보편 상수(Universality Class)** 를 결정한다:

| 결함 / 물리 기전 | 이론적 SLE$_\kappa$ 확산도 | 구동함수 $U_t$ 의 거동 |
|---|---|---|
| **결정론적 기계 균열 (`Scratch`)** | **$\kappa \to 0$** | 매끄럽고 탄도적(ballistic), 브라운 잡음 최소 |
| **거친/꺾인 자기회피 균열** | **$\kappa = 8/3$** | 약한 확산 |
| **2D 임계 퍼콜레이션 경계 (`Loc` / `Edge-Loc` / `none` 먼지 군집)** | **$\kappa = 6$** | 강한 브라운 확산 ($U_t \sim \sqrt{6}B_t$) |
| **공간충전 벌크 (`Random` / `Near-full`)** | **$\kappa \ge 8$** | 초확산·충전 |

#### 구현 핵심 (초경량 등각 재귀, CNN 0)
주어진 대표 곡선 점열 $z_0, z_1, \dots, z_L \in \mathbb{H}$ 에 대해 고전적 **Zipper 슬릿 사상**을 역순 적용해 구동함수 증분 $\Delta U_k, \Delta t_k$ 를 닫힌 식으로 추출:
$$f_k(z) = \sqrt{(z - U_k)^2 + 4\Delta t_k} + U_k, \qquad \hat{\kappa} = \frac{\mathrm{median}(\Delta U_k^2 / \Delta t_k)}{\text{scale}},\quad \hat{\mu} = \text{드리프트 곡률}$$

- **압도적 장점**: **원본 `(h, w)` 격자 크기·회전·반전 완전 불변**, 가짜 결함 0, 의사라벨 0, `fr=0 → 0`. **반도체 웨이퍼 및 산업 결함 분류 문헌에서 SLE$_\kappa$ 활용 선행연구 사실상 전무(Gate 1 최강 안전성).**
- **핵심 반증 위험 (가장 냉정하게!)**:
  1. **유한 길이 한계**: 소형 웨이퍼(`20×20`)의 `Scratch`는 `8–15`개 die뿐이라, 점근 확산도 $\kappa$ 로 수렴하기 전에 끝나버릴 수 있음 → **유한 길이 `Var(ΔU/√Δt)` 및 드리프트/자기상관**이 실제로 `Scratch` vs `Loc` vs `none`을 가르는지 확인 필수.
  2. **곡선 추출 선행 오류**: 먼지(`none`)가 섞여 있을 때 `Scratch` 슬릿 곡선을 먼저 뽑는 단계가 흔들리면, `SLE`가 결국 앞단 곡선 추출기에 종속됨! (대안: **다중 최적 탐색 경로(K-shortest low-gap paths)** 의 $\hat{\kappa}$ 분포 최솟값 $\min_p \hat{\kappa}(p)$ 사용 — `Scratch`가 숨은 경로 하나만 $\hat{\kappa} \approx 0$ 이면 즉시 검출!)
- **최소 반증 실험(CPU 5분, 학습 0회)**:
  - `fail_ratio`를 맞춘 `Scratch / Loc / Edge-Loc / none` 각 150장(`Small < 1200` 분리 측정!)에서 최장/최소 갭 경로에 Zipper 슬릿 사상을 적용해 $\hat{\kappa}$ 분포의 AUROC 측정.

---

### 🌌 Wave 4-3 (신호대잡음비·구현 단순성 1위): **`none`-백색화 원시격자 위상결합 분류기**
(*`none`-Whitened Native-Disk Fourier Bispectrum / Bicoherence*)

> **발상의 출처**: 천체물리·중력파 검출(**LIGO 비가우스 위상결합 / 3-파 공명 탐지**).

#### 왜 `2-점` 상관관계(파워 스펙트럼 / CNN 초기 필터 / `none AUC 0.78`)는 실패하는가?
- 파워 스펙트럼 $|\hat{X}(\mathbf{k})|^2$ 은 **푸리에 위상 $\phi(\mathbf{k}) = \arg\hat{X}(\mathbf{k})$ 를 통째로 버린다!**
- **`none`이 아무리 강한 가장자리 기울기·등방적 국소 군집(`AUC 0.78`)을 가져도**, 무작위 위상으로 흩어진 배경 잡음은 **삼파 위상 결합(3-wave phase coupling)** 이 `0`에 수렴한다.

#### 핵심 연산자: **정규화 바이코히런스(Bicoherence) $b^2(\mathbf{k}_1, \mathbf{k}_2) \in [0, 1]$**
리사이즈 없이 **원본 `(h, w)` 격자 그대로** 2D FFT $\hat{X}(\mathbf{k})$ (선택적으로 `5,895장` 실제 `none` 평균 파워 스펙트럼으로 **백색화** $\hat{X}_w = \hat{X}/\sqrt{S_{none}}$) 후 삼중 상관 계산:
$$B(\mathbf{k}_1, \mathbf{k}_2) = \hat{X}(\mathbf{k}_1)\,\hat{X}(\mathbf{k}_2)\,\hat{X}^*(\mathbf{k}_1 + \mathbf{k}_2), \qquad b^2(\mathbf{k}_1, \mathbf{k}_2) = \frac{\big|\langle B(\mathbf{k}_1, \mathbf{k}_2)\rangle_{\text{ring}}\big|^2}{\langle|\hat{X}(\mathbf{k}_1)\hat{X}(\mathbf{k}_2)|^2\rangle\;\langle|\hat{X}(\mathbf{k}_1+\mathbf{k}_2)|^2\rangle}$$

| 클래스 | 바이코히런스 $b^2(\mathbf{k}_1, \mathbf{k}_2)$ 지문 |
|---|---|
| **`none` (강한 `AUC 0.78` 군집·기울기 포함!)** | 위상 비상관 → **백색화 후 전 대역 $b^2 \approx 0$** |
| **얇은 `1-die` `Scratch` (소형 웨이퍼 포함!)** | 직선/완만한 곡선 = 푸리에 공간 능선(ridge)의 위상 동기화 → **공선 주파수 쌍($\mathbf{k}_1 \parallel \mathbf{k}_2$)에서 날카로운 $b^2$ 피크!** |
| **`Donut` / `Edge-Ring`** | 각도 대칭 → **순수 $m=0$ 반경 주파수 삼중쌍에서만 결합** |
| **`Loc` / `Edge-Loc`** | 국소 등방 펄스 → **전 각도($\angle(\mathbf{k}_1,\mathbf{k}_2)$)에 넓고 균일하게 퍼진 위상 결합** |
| **`fr == 0` 빈 웨이퍼** | **항등 `0`** (전 주파수 0) |

- **추가 강점**:
  - **이동(shift) 완전 불변**, 방위각 평균·푸리에-베셀 변환 시 **정확한 `O(2)` 불변**!
  - **원본 `(h, w)` 격자 직접 FFT**라 `96×96` 리사이즈로 인한 `1-die Scratch` 뭉개짐(`fewdie_test.txt`)이 원리적으로 없음!
- **냉정한 선행연구 점검 (정직 등급: `중`)**:
  - `Fourier Bispectrum / G-Bispectrum`(Kakarala 1992/2012, Kondor 2007, `Bispectral Neural Networks`, Sanborn et al. 2022)은 **수학적으로 이미 확립된 이론**.
  - **남는 신규성**: **웨이퍼맵의 `none AUC 0.78` 색 잡음(colored dust) 제거를 위한 `none`-백색화 + 원시 격자 공선 바이코히런스**. 단독 최상위 이론 논문은 약하지만, **실증 신호가 터지면 기존 CNN의 맹점을 정면으로 찌르는 최고 효율 무기**(또는 Wave 3-1/4-2와의 결합 없이도 독립 베이스라인)가 됨!
- **최소 반증 실험(CPU 3분, 학습 0회)**:
  - 숨긴 학습셋에서 `fail_ratio`를 맞춘 `Scratch / Loc / Donut / Edge-Ring / none` 각 200장에 대해 원본 `(h, w)` FFT 공선(`|Δθ|<15°`) 대 비공선(`60°<|Δθ|<90°`) 바이코히런스 비율의 AUROC 측정.

---

## 2. 스스로 기각한 Wave 4 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| 표면 코드 MWPM / 안정자 신드롬 디코딩 | 불량 die가 곧 체인이라 듀얼 경계는 오일러 지표·호몰로지로 환원 |
| 시간 반전 음향 에코(Wave Time-Reversal) | 정적 매질에서는 Wave 3-2(칼데론 DtN 경계 임피던스)와 실질적 중복 |
| 블라인드 코디네이트 통신 게임(Lewis Signaling) | 국소 패치 집합 인코더로 축소되면 `Bag-of-Visual-Words` / `MIL`과 중복 |
| Reeb 그래프 / 오일러 지표 변환(`ECT`) | `Turner et al. (2014)` `ECT` / `PHT`와 수식 중복 |
| Cops & Robbers 추격전 회피 시간 | 1D 선 vs 폐곡선 구분의 느린 대리 지표 + 먼지로 연결성 쉽게 붕괴 |
| 하이퍼디멘셔널 컴퓨팅(`HDC`/`VSA`) | 엣지 AI 웨이퍼 논문에서 이미 저성능 선례 존재 |
| 웨이블릿 산란 변환(Wavelet Scattering) | `Mallat (2012)` 및 일반 산업 텍스처 분류 선행연구 중복 |
| 광학/복소 상관 필터(VanderLugt) | 고전 신호처리 템플릿 매칭 중복 |

---

## 3. 전체 4개 Wave · 12개 후보 최종 메타 지도

| Tier | 코드 | 방법론 | 깨버린 전제 | 선행연구 위험 | 반증 비용 |
| :---: | :---: | :--- | :--- | :---: | :--- |
| **S (최우선 반증)** | **3-1** | **반역추적 웜라이크 체인 전이 연산자** | CNN·일반 그래프 라플라시안(먼지 허브 국소화) | **낮음** | **CPU ~3분** |
| **S (최우선 반증)** | **4-2** | **SLE$_\kappa$ 등각 슬릿 확산도** | 유클리드 격자·고정 스케일 특징 | **매우 낮음** | **CPU ~5분** |
| **S (최우선 반증)** | **3-2** | **이중 칼데론 DtN 경계 임피던스** | 픽셀 리사이즈·서로 다른 `(h,w)` 분리 | **낮음** | **CPU ~5분** |
| **A (데이터 자산형)** | **4-1** | **$O(2)$ 포함 부분순서(Hasse-DAG)** | 단일 웨이퍼 독립성 + 대칭 `label_prop` | **낮음** | **CPU ~5분** |
| **A (데이터 자산형)** | **2-1** | **Boolean-OR 반군 RG 궤적 흐름** | 정적 이미지 + `f(T(X))=f(X)` 불변 가정 | **낮음** | CPU/GPU ~10분 |
| **A (데이터 자산형)** | **1-1** | **공간 e-Process 베팅 분류기** | 오탐 상한 없는 점수 + `none` 무작위 가정 | 낮음~중하 | GPU ~5분 |
| **B (신호 검증용)** | **4-3** | **`none`-백색화 원시격자 바이코히런스** | 2-점 상관관계·위상 폐기 | 중 (`G-Bispectrum`) | **CPU ~3분** |
| **B (보조)** | 2-2 | 반사실 지우개 최소수리 분류기 | "닮은 클래스 찾기" 패러다임 | 낮음~중하 | CPU/GPU ~10분 |
| **C (예비)** | 3-3 | 공선 네마틱 쿠라모토 동기화 | 정적 필터 | 중 (`AKOrN`) | CPU ~5분 |
| **C (보류)** | 1-2 | Boolean-OR 원상 잠재 증인 | 불량 die=꽉 찬 사각형 가정 | 중 | CPU 몇 분 |
| **C (보류)** | 2-3 | 네마틱/등방 열적 상전이 | 정적 형상 | 중 (`CRF`) | 보류 |
| **C (보류)** | 1-3 | 실제 `none` OR-중첩 블라인드 분리 | 픽셀 마스크 필요 가정 | 중상 (`PU/MIL`) | 보류 |

---

## 4. 이제 아이디어는 충분하다 — 냉정한 멈춤 선(Stop Generating, Start Falsifying)

12개 후보(기각 20종 포함 총 32개 검토)로 **아이디어 공간은 이미 포화 수준**에 도달했다.  
다음 10~20분의 CPU 읽기 전용 실험 **단 한 번**으로 **Tier S 3종(`3-1`, `4-2`, `3-2`) + `4-1` + `4-3`** 의 `fail_ratio` 통제 클래스 분리도를 나란히 측정하면, 책상 위 추측이 아니라 **실제 데이터 숫자로 살아남는 후보만** 즉시 가려낼 수 있다.
