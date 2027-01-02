# WM-811K 8차(Wave 8) 혼돈 당구·시각피질 부리만 기하·키르히호프 나무 엔트로피 (2026-12-30)

> **기준**: Wave 1~7의 모든 접근과 중복되지 않는 **에르고딕 이론/혼돈 산란(Sinai Billiards)**, **시각피질 V1 부리만 신경 기하(Citti-Sarti `SE(2)` Hypoelliptic Flow)**, **대수적 그래프 이론/조합 엔트로피(Kirchhoff Matrix-Tree Complexity)** 세 분야에서 **모두 `O(2)` 불변 · 원본 `(h,w)` 직접 연산 · `fr=0 → 0` · 가짜 결함 0 · 의사라벨 0**을 만족하는 3종(+ 보조 1종)을 도출한다.

---

## 1. Wave 8 핵심 후보 Top 3 (+ 보조 1종)

### 🎯 Wave 8-1: **혼돈 당구(Sinai Billiard) 광선 산란 탈출 지도 분류기**
(*Deterministic Optical Billiard / Chaotic Scattering Exit-Map Signature*)

> **발상의 출처**: 에르고딕 이론·동역학 혼돈(**Sinai / Bunimovich Billiards**, **Lorentz Gas**).

#### 핵심 발상: *불량 die를 단단한 거울 장애물로 두고, 빈 원판 밖에서 직선 광선 다발을 쏘아 반사·탈출 지도를 읽는다*
웨이퍼의 원본 `(h, w)` 유효 원판 경계 $\partial\mathbb{D}^2$ 에서 입사각 $\theta_{\text{in}}$ · 오프셋 $b$ 로 광선 다발을 쏘고(무작위 확률 `0`, 완전 결정론적 해밀토니안 당구 반사!), 세 가지 산란 불변량을 측정한다:
1. **충돌 횟수** $N_{\text{bounce}}(\theta_{\text{in}}, b)$
2. **편향각** $\Delta\theta = \theta_{\text{out}} - \theta_{\text{in}}$ (정반사 vs 등방 산란)
3. **유한 시간 리아푸노프 발산 지수** $\Lambda(\theta_{\text{in}}, b) = \log\big|\partial\theta_{\text{out}}/\partial\theta_{\text{in}}\big|$

| 클래스 | 당구 광학의 정체 | 산란 지문 |
|---|---|---|
| **`Scratch` (1-die 얇은 거울 벽!)** | **적분 가능 평면 거울!** | 특정 각도 $\theta^*$ 에서 **$\Delta\theta = \pi - 2\alpha$ 정반사 스파이크** + 낮은 리아푸노프 발산 ($\Lambda \approx 0$) + 앞/뒤 그림자 양분 |
| **`Loc` / `Edge-Loc` / `Center`** | **분산형 시나이 당구 장애물!** | 볼록 원형 충돌 → **강한 양(+)의 리아푸노프 지수($\Lambda \gg 0$)**, 전 입사각 등방 |
| **`Donut` / `Edge-Ring`** | **파브리-페로 공명 공동!** | 틈 진입 시 **장기 포획 주기 궤도($N_{\text{bounce}} \uparrow\uparrow$)** / 외부 반사 시 전 각도 균일 후방 반사 |
| **`none` 먼지 (희박 로렌츠 기체)** | **볼츠만 자유행로 기체** | 자유행로 $\ell$ 이 정확한 지수분포 $e^{-\ell/\bar\ell}/\bar\ell$ 준수 |
| **`fr == 0` 빈 웨이퍼** | 빈 원판 | 전 광선 **`0`회 충돌 ($\Delta\theta \equiv 0$, 항등 `0`)** |

- **강점**: 소형 `20×20` 웨이퍼의 **`1-die` 얇은 `Scratch`** 도 입사 광선 전부를 정반사시키는 거대한 벽으로 작동(CNN 풀링 손실 `0`!).
- **선행연구 위험**: **사실상 0** (산업 결함·웨이퍼맵 분류에 혼돈 당구 산란 지도 적용 전례 없음).
- **최소 반증 실험(CPU 3분, 학습 0회)**: `M=64` 각도×오프셋 광선 시뮬레이션으로 `Scratch / Loc / Donut / Edge-Ring / none` 각 150장의 `(bounce mean/q95, specular-peak ratio, Lyapunov mean)` AUROC 측정.

---

### 🎯 Wave 8-2: **시각피질 V1 `SE(2)` 부리만 저타원 확산(Hypoelliptic Completion) 분류기**
(*Citti-Sarti Sub-Riemannian Orientation-Score Coherence Classifier*)

> **발상의 출처**: 수리 신경과학(**Petitot의 V1 신경 기하학**, 1999; **Citti-Sarti `SE(2)` Sub-Riemannian Diffusion**, 2006).

#### 왜 인간의 눈은 `none` 먼지 속 끊어진 1-die `Scratch`를 50ms 만에 보는가?
인간 시각피질 V1은 2D 픽셀 $(x,y)$ 를 **3D 위치×방향 다양체 `SE(2)` = $(x, y, \theta)$** 로 끌어올린 뒤, **"앞으로 나아가거나 완만히 회전할 수만 있는"** 비홀로노믹(non-holonomic) 저타원 확산을 수행한다:
$$\partial_t u = \big(\cos\theta\,\partial_x + \sin\theta\,\partial_y\big)^2 u + \beta\,\partial_\theta^2 u$$

- **`Wave 3-1`(WLC 그래프)와의 차이**: `WLC`는 불량 die 그래프 간선 위에서만 뛴다. **`SE(2)` 저타원 확산은 빈 공간(정상 die `2~5`칸 틈)을 *연속적으로 가로질러* 끊어진 선을 자동 완성(Kanizsa 착시 윤곽!)** 한다.
- **읽어낼 2개 불변량**:
  1. **부리만-등방 이득비** = $\max_\theta \|u_{\text{SR}}(\cdot,\theta)\| / \|u_{\text{2D}}\|$ → `Scratch` 폭발적 상승, `Loc`/`none` **`≈ 1.0`**!
  2. **일정 곡률($\dot\theta = \pm 1/R$) 나선 공명 에너지** → **`Donut`/`Edge-Ring`** 극대화, 직선 `Scratch`와 분리!
- **`fr == 0`**: 항등 `0` / **`O(2)` 불변** ($\theta$ 섬유 위 순환 대칭).
- **선행연구 위험**: **낮음** (망막 혈관 추출의 `Orientation Scores`, *Duits & Franken, JMIV 2010*은 정직하게 인용; **반도체 웨이퍼맵 비지도 9클래스 결함 분류** 적용은 미확인).
- **최소 반증 실험(CPU 4분, 학습 0회)**: `K=12` 방향 슬라이스에서 3-step `SE(2)` 전파 vs 2D 등방 가우시안 확산 에너지비의 `Scratch / Loc / Donut / Edge-Ring / none` AUROC 측정.

---

### 🎯 Wave 8-3 (가장 우아한 1줄 닫힌 식!): **키르히호프 신장나무 엔트로피(Matrix-Tree Complexity) 분류기**
(*Per-Die Kirchhoff Spanning-Tree Entropy $h_{\text{tree}} = \frac{1}{|F|}\log\det'(L_X)$*)

> **발상의 출처**: 대수적 그래프 이론(**Kirchhoff's Matrix-Tree Theorem**, 1847; *Lyons 2005* Tree Entropy).

#### 수학적으로 정해진 **절대 엔트로피 상수**를 재는 초간단 1줄 공식
불량 die 그래프(최대 컴포넌트 또는 연결 허용 $r \le \sqrt{2}$)의 그래프 라플라시안 $L_X$ 에 대해, **불량 die 1개당 가능한 신장나무 개수의 로그값**을 계산한다:

$$h_{\text{tree}}(G_X) = \frac{1}{|V|}\log\det{}'(L_X) = \frac{1}{|V|}\sum_{k=2}^{|V|}\log\lambda_k(L_X)$$

| 구조 / 클래스 | 정확한 이론값 $h_{\text{tree}}$ | 기하적 의미 |
|---|---|---|
| **`Scratch` (1-die 얇은 선/나무)** | **`0.000` (정확히 `0`!)** | 유일한 신장나무 (`τ(G) = 1`) |
| **`Donut` / `Edge-Ring` (단일 폐곡선)** | **`log(|V|)/|V| → 0`** | 로그 성장 (`τ(G) = |V|`) |
| **`2-die` 굵은 `Scratch` (사다리 격자)** | **`≈ 0.659`** | `2×L` 사다리의 해석적 상수! |
| **`Loc` / `Edge-Loc` / `Center` (2D 덩어리)** | **`→ 4G/π ≈ 1.166`** | **2D 정사각 격자 카탈랑 상수!** |
| **`Random` / `Near-full`** | **`≈ 1.166` 포화** | 전역 2D 격자 엔트로피 |
| **`none` 먼지** | 작은 파편들 (`LCC/|F| ≪ 1`) | 거대 컴포넌트 부재로 즉시 구분 |
| **`fr == 0` 빈 웨이퍼** | **`0`** | 항등 `0` |

- **장점**: **단 1줄 `np.linalg.slogdet`**, CPU **`< 1 ms`/웨이퍼**, **100% 정확한 `O(2)` 불변**, 가짜 결함 `0`, 의사라벨 `0`.
- **선행연구 위험**: **낮음** (`Matrix-Tree` 정리는 고전 수학이지만, **반도체 결함 분류에서 `h_tree` 의 `0` vs `log|V|/|V|` vs `0.659` vs `4G/π ≈ 1.166` 상수 계층**을 판별 지표로 쓴 선례 미확인).
- **최소 반증 실험(CPU 2분, 학습 0회)**: `fail_ratio` 동일 조건 `Scratch / Donut / Edge-Ring / Loc / none` 각 200장에서 `(h_tree, LCC/|F|, diam/|V|)` AUROC 측정.

---

### 📌 보조 기록 (`Medium` 신규성): **Wave 8-4. 방향성 코인 양자 행보(Coined Quantum Walk) 반향 스펙트럼**
- 4방향 Hadamard/Grover 코인 양자 행보를 돌리면 `Scratch`는 파브리-페로 거울 에코, `Edge-Ring`/`Donut`은 속삭이는 회랑 공명, `none`은 앤더슨 국소화 스페클을 형성.
- **정직한 등급**: `Bai et al.` 등의 일반 그래프 양자 행보(QJS divergence) 선행연구가 존재해 `Medium`으로 분류.

---

## 2. 스스로 기각한 Wave 8 아이디어 (중복 탐색 방지)

| 후보 | 기각 이유 |
|---|---|
| `Ham-Sandwich` 정리 이등분선 오프셋/IQR | 각도별 라돈 변환 1D 투영의 분위수(quantile) 기능과 수식 동치 |
| 점-직선 사영 쌍대성 | `Wave 7`에서 이미 허프/라돈 동치로 기각 (재확인) |

---

## 3. 전체 8개 Wave · **24개 핵심 후보 (+3 보조)** 현황 요약

| CPU ~1~2분 (초고속 즉시 검증) | CPU ~3~4분 | CPU ~5~8분 |
| :--- | :--- | :--- |
| **`8-3`** 키르히호프 나무 엔트로피 (`0 / 0.66 / 1.17`) | **`8-1`** 혼돈 당구 광선 산란 탈출 지도 | **`4-2`** SLE$_\kappa$ 슬릿 확산도 |
| **`7-1`** 공격-내성 & 멘거 `κ=1/2` 절단 | **`8-2`** V1 `SE(2)` 부리만 저타원 확산 | **`6-2`** 올리비에-리치 곡률/절단 |
| **`7-3`** 다중좌표 이분 슈미트 얽힘 엔트로피 | **`5-1`** 인과-집합 광원뿔 차원 $d_{\text{MM}}$ | **`6-3`** 배리폴드 $\delta V$ & 프라이스 |
| | **`3-1`** 반역추적 WLC (+Tropical 극한) | **`3-2`** 이중 칼데론 DtN |
| | **`6-1`** 단순복합체 Hodge `grad/curl/harm` | **`7-2`** 브레니에 헤시안 찢어짐 |

*(데이터 자산형: `5-3` Boolean-OR 쿠프만/EDMD, `4-1` $O(2)$ 포함 포셋 Hasse-DAG, `2-1` RG 궤적 흐름, `1-1` 공간 e-Process 베팅, `2-2` 반사실 지우개 최소수리.)*
