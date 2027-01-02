# WM-811K 7차(Wave 7) 공격-내성·찢어짐 특이점·다중좌표 얽힘 신규 방법론 탐색 (2026-12-30)

> **기준**: Wave 1~6에서 한 번도 쓰지 않은 **복잡계 네트워크 공격-내성 이론(Albert-Jeong-Barabási, *Nature* 2000 / Menger 연결도)**, **비선형 편미분방정식·최적수송 정칙성(Brenier Monge-Ampère / Caffarelli Tearing Locus)**, **양자정보 이분 얽힘 엔트로피(Cross-Chart Schmidt Separability)** 세 축에서 **모두 `O(2)` 불변 · `fr=0 → 0` · 가짜 결함 0 · 의사라벨 0 · 초고속 CPU 반증 가능** 후보 3종(+ 보조 1종)을 도출한다.

---

## 1. Wave 7 핵심 후보 Top 3 (+ 보조 1종)

### ⚡ Wave 7-1 (속도·해석력·독창성 밸런스 최상): **표적 vs 무작위 공격-내성 & 멘거(`κ=1/2`) 절단 스펙트럼**
(*Targeted-vs-Random Percolation Attack & Menger Connectivity Signature*)

> **발상의 출처**: 복잡계 네트워크 이론(**Error and Attack Tolerance of Complex Networks**, Albert, Jeong & Barabási, *Nature* 2000) × 그래프 이론 **멘거 정리(Menger's Theorem: 정점 연결도 $\kappa$)**.

#### 핵심 발상: *"이 결함을 몇 개의 불량 die만 지워도 두 동강 나는가?"*
원본 `(h, w)` 불량 die 그래프 $G_X$ (1-die 틈 허용 반경 $r \le \sqrt{2}$ 또는 $2$ 병행)에 대해 두 가지 정반대의 파괴 곡선을 잰다:
1. **무작위 제거(Random Error)**: 제거 비율 $p \in [0, 1]$ 에 따른 최대 연결 요소 비율 $\mathrm{LCC}(p)/|F|$ 및 파편 수 증가율.
2. **표적 제거(Targeted Attack)**: 단절점(articulation point) / 매개 중심성(betweenness) 최상위 `k`개 die를 제거했을 때 $\mathrm{LCC}$ 붕괴 낙폭.

#### 멘거 정점 연결도($\kappa=1$ vs $\kappa=2$ vs $\kappa\ge 3$)가 만드는 완벽한 4분할
| 클래스 | 초기 $\mathrm{LCC}/|F|$ | **1-die 표적 절단** ($\kappa=1$) | **2-die 표적 절단** ($\kappa=2$) | $\mathrm{AUC}_{\text{rand}} - \mathrm{AUC}_{\text{attack}}$ |
|---| :---: | :---: | :---: | :---: |
| **`Scratch` (1D 사슬)** | 높음 | **즉시 반토막! (단절점 비율 ≈ 1)** | 완전 분쇄 | **최댓값** |
| **`Donut` / `Edge-Ring` (2-연결 고리)** | 매우 높음 | **거의 무손상 (~99% 유지!)** | **2개 절단 시 급락!** | **중간 (특유의 2-step 계단!)** |
| **`Loc` / `Edge-Loc` / `Center` (2D 덩어리)** | 매우 높음 | 무손상 | 무손상 (**$\kappa \ge 3$ 완만 하락**) | **작음** |
| **`none` 먼지** | **처음부터 붕괴** ($\ll 1$) | 미세 변화 | 미세 변화 | **≈ 0** |
| **`fr == 0` 빈 웨이퍼** | **0** | **0** | **0** | **0** |

- **장점**: **Tarjan 단절점 + BFS만으로 웨이퍼당 `< 1 ms`!** 가짜 결함 0, 의사라벨 0, **100% 정확한 `O(2)` 불변**, 원본 `(h, w)` 격자 직접 연산.
- **선행연구 위험**: **낮음** (`Error & Attack Tolerance`는 전력망·인터넷·전염병 네트워크 과학 이론 — **2D 반도체 웨이퍼 결함 분류** 적용 전례 미확인).
- **현실적 위험**: (1) `2-die` 굵은 `Scratch`에서는 `κ`가 `1 → 2`로 올라감 → **반경-1(이웃 블록) 표적 제거 곡선**을 함께 써서 2D `Loc`과 분리. (2) 끊어진 `Scratch`의 경우 초기 `LCC/|F|`가 작아질 수 있음 → 거리 허용 반경 `r ∈ {1, √2, 2}` 다중 스케일 측정.
- **최소 반증 실험(CPU 2분, 학습 0회)**: `fail_ratio` 동일 조건 `Scratch / Donut / Edge-Ring / Loc / none` 각 200장에서 `(LCC_0, cut_vertex_ratio, ΔLCC_1, ΔLCC_2, AUC_rand - AUC_attack)` AUROC 측정.

---

### ⚡ Wave 7-2 (Wave 1~6 전체의 맹점 정면 돌파): **브레니에(Brenier) 몬주-앙페르 전위 *찢어짐 특이점* 분류기**
(*Semi-Discrete Optimal-Transport Hessian & Caffarelli Tearing Locus Classifier*)

> **발상의 출처**: 비선형 편미분방정식·최적수송 정칙성 이론(**Brenier's Theorem**, 1991; **Caffarelli's Regularity & Tearing Singularity Theory**, 1992).

#### Wave 1~6의 *단 하나의 공통 맹점*을 뒤집는다
Wave 1~6의 거의 모든 기하 연산자는 **"불량 die(`1`)"만 봤다.**  
여기서는 반대로 **깨끗한 균일 원판 전체 $\rho_0 = \frac{1}{\pi}\mathbf{1}_{\mathbb{D}^2}$** 를 결함 측도 $\mu_X = \frac{1}{|F|}\sum_{d\in F}\delta_{x_d}$ 로 밀어 넣는 **유일한 볼록 브레니에 전위 $\psi_X$** ($T_X = \nabla\psi_X$, 2D **Laguerre 파워 다이어그램**)를 풀고, **원판이 어디서 어떻게 찢어지는가(정칙성 붕괴)** 를 읽는다!

- **`none` / `Random` / `Near-full`**: $\psi_X(x) \approx \frac{1}{2}\|x\|^2$ (**항등 사상**, $\nabla^2\psi_X \approx I$, 찢어짐 `0`).
- **`Center` / `Loc` / `Edge-Loc`**: 매끄러운 등방 수축 (**$\lambda_2/\lambda_1 \approx 1$**, 원판 내부 찢어짐선 없음, 무게중심 이동만 발생).
- **`Scratch` (얇은 1D 곡선)**: **2D 원판 전체가 1D 곡선 위로 붕괴** → **전위 헤시안 랭크-1 퇴화($\lambda_2/\lambda_1 \to 0$)** + 결함선을 따라 원판이 두 조각으로 **깔끔하게 찢어짐(1D Tearing Singularity)**.
- **`Donut` / `Edge-Ring`**: 원점 `(0, 0)`에서 **원판 한가운데에 구멍이 뚫리는 방사형 특이점** (원형 찢어짐 + 등방 발산).
- **`fr == 0`**: 항등 전위 기준 **편차 `≡ 0`**.

- **선형 최적수송(`LOT`, Wang et al. 2013)과의 차이**: `LOT`는 변위 벡터 $T(x)-x$를 선형 임베딩할 뿐이지만, Wave 7-2는 **비선형 `det(∇²ψ)` 붕괴, 헤시안 고유값비 $\lambda_2/\lambda_1$, 및 Caffarelli 찢어짐 경계(Laguerre 세포 종횡비·불연속 점프)** 를 분류 불변량으로 삼는다.
- **선행연구 위험**: **낮음~중하** (투고 전 `semi-discrete OT` + `defect classification` 직접 검색 필수).
- **최소 반증 실험(CPU 5~8분, 학습 0회)**: `Sinkhorn / entropic Brenier` 근사로 원판 격자 → 불량 die 사상 $\psi_X$ 를 계산해 `(mean/q90 Hessian ratio λ₂/λ₁, max displacement discontinuity)` 의 `Scratch / Donut / Loc / none` AUROC 측정.

---

### ⚡ Wave 7-3 (가장 우아한 2×2 대수적 분리표): **다중 좌표계 이분 슈미트 얽힘 엔트로피 분류기**
(*Cross-Chart Bipartite Schmidt Entanglement Separability Signature*)

> **발상의 출처**: 양자정보이론(**Bipartite Schmidt Decomposition / Entanglement Area Law**, Hastings 2007).

#### 핵심 발상: *"어느 좌표계에서 웨이퍼 파동함수 $\Psi_X = (X - \mu_{\text{none}})/\|\cdot\|$ 가 **곱상태(얽힘 `0`)** 로 쪼개지는가?"*
1. 회전 직교 좌표계 $\theta \in [0, \pi)$ 마다 특이값 분포 $p_k(\theta) = \sigma_k^2 / \sum \sigma_j^2$ 의 **von Neumann 얽힘 엔트로피** $S_{\text{cart}}(\theta) = -\sum p_k \log p_k$ 계산.
2. 원점 극좌표 $(r, \theta)$ 에서의 얽힘 $S_{\text{polar}}$ 계산.
3. 오프센터 극좌표 $\min_{x_0, y_0} S_{\text{polar}}(x_0, y_0)$ 계산.

#### 놀라운 2×2 분리표 (파라미터 `0` · 닫힌 형식 SVD · `fr=0 → 0`)
| 클래스 | **직교 최솟값** $\min_\theta S_{\text{cart}}$ | **직교 이방성** $\max - \min S_{\text{cart}}$ | **원점 극좌표** $S_{\text{polar}}$ | **이동 극좌표** $\min S_{\text{polar}}$ |
|---| :---: | :---: | :---: | :---: |
| **`Scratch` (직선)** | **≈ 0** (곱상태!) | **매우 큼!** ($\theta^*$서만 붕괴) | 높음 | 높음 |
| **`Loc` / `Edge-Loc`** | **≈ 0** (전 각도!) | **≈ 0** | 높음 | **≈ 0** |
| **`Center`** | **≈ 0** (전 각도!) | **≈ 0** | **≈ 0** | **≈ 0** |
| **`Donut` / `Edge-Ring`** | **높음** (얽힘!) | **≈ 0** | **≈ 0!** | **≈ 0** |
| **`none` (`AUC 0.78` 군집 포함)** | **높음** (부피 법칙) | **≈ 0** | 높음 | 높음 |
| **`fr == 0` 빈 웨이퍼** | **0** | **0** | **0** | **0** |

- **선행연구 위험**: **낮음~중하** (`SVD`/`MPS`는 일반 기법이지만, **`none`-중심화 파동함수의 직교·극·이동극 3좌표계 동시 분리가능성 위상표**는 깔끔하고 신선함).
- **최소 반증 실험(CPU 2분, 학습 0회)**: `Scratch / Loc / Center / Donut / Edge-Ring / none` 각 200장(`Small < 1200` 포함)에 대해 4개 엔트로피 지표 AUROC 측정.

---

### 📌 보조 기록 (`Medium` 신규성): **Wave 7-4. 푸앵카레-호프 위상결함 전하 계수**
- 스무딩된 구조 텐서 디렉터장의 **위상 전하(Poincaré Index)** 계수: `Center` = `+1` 방사형 aster, `Donut`/`Edge-Ring` = `+1` 접선형 vortex, `Scratch` = 양 끝 `+1/2` 혜성 쌍, `none` = 소멸하는 `±1/2` 플라스마.
- **정직한 등급**: **지문 인식(`Kawagoe & Tojo 1984` Poincaré Index)** 의 고전적 원리와 동일 → 신규성은 `Medium`.

---

## 2. 스스로 기각한 Wave 7 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| 사영 쌍대성(Point-Line Duality / Plücker) | 직선 검출 허프/라돈 변환과 수식 동치 |
| Braess's Paradox 통행게임 | 무방향 2D 결함 맵에 자연스러운 방향성 통행료 구조 부재 |
| Bethe-Peierls 자유에너지 | 이징 MRF Belief Propagation과 중복 |
| 결정학 Patterson 함수 / 3점 위상 | `Wave 4-3`(바이코히런스)과 사실상 중복 |

---

## 3. 전체 7개 Wave · 21개(+2 보조) 후보 요약 — **최종 통합 CPU 반증 리스트**

이론 생성은 이제 **21개 핵심 후보(+2 보조, 자체 기각 ~40종)** 에 도달했다.  
다음 **학습 `0`회 · 읽기 전용 · CPU 총 ~25~30분** 1회 배치 스크립트로 서로 완전히 직교하는 **최정예 9개 연산자**의 `fail_ratio` 통제 클래스 분리도를 실측할 수 있다:

| 번호 | 코드 | 연산자 | 출처 분야 | CPU 추정 |
| :---: | :---: | :--- | :--- | :---: |
| 1 | **`7-1`** | 표적 vs 무작위 공격-내성 & 멘거 `κ=1/2` | 복잡계 네트워크 | ~2분 |
| 2 | **`7-3`** | 다중 좌표계 이분 슈미트 얽힘 엔트로피 | 양자정보 | ~2분 |
| 3 | **`5-1`** | 인과-집합 알렉산드로프 광원뿔 차원 $d_{\text{MM}}$ | 양자중력 | ~3분 |
| 4 | **`3-1`** | 반역추적 WLC 전이 연산자 (+Tropical 극한) | 고분자/희소 그래프 | ~3분 |
| 5 | **`6-1`** | 단순복합체 Hodge `grad/curl/harmonic` | 대수위상 | ~3분 |
| 6 | **`4-2`** | SLE$_\kappa$ 등각 슬릿 확산도 | 확률 등각기하 | ~5분 |
| 7 | **`6-2`** | 올리비에-리치 곡률 & 먼지-다리 절단 | 리만 기하/OT | ~5분 |
| 8 | **`6-3`** | 배리폴드 $\delta V$ & 프라이스 정류가능성 | 기하측도론 | ~5분 |
| 9 | **`3-2`** | 이중 칼데론 DtN 경계 임피던스 | 역문제/EIT | ~5분 |

*(선택 추가: `7-2` 브레니에 헤시안 찢어짐, `5-3` Boolean-OR 쿠프만/EDMD, `4-1` $O(2)$ 포함 포셋 Hasse-DAG, `1-1` 공간 e-Process 베팅.)*
