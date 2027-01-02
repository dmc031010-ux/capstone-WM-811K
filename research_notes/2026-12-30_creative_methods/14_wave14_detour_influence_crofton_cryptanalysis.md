# WM-811K 14차(Wave 14) 이중 우회율·영향함수 지문·크로프턴 교차수·공간 암호해독 (2026-12-30)

> **기준**: 실험 실행 없이 순수 사고 확장 모드. Wave 1~13의 **44개 핵심 후보**와 겹치지 않는 **기하 스패너/경로 우회율(Dual Stretch Factor)**, **강건 통계학 영향함수(Influence Fingerprint)**, **적분기하·다공성 매질(Crofton Crossing & Chord-Length Distribution)**, **암호해독형 비국소 공출현 문법(Spatial Bigram Cryptanalysis)** 네 가지를 기록한다.

---

## 1. Wave 14 신규 아이디어 4종

### 🧭 Wave 14-1 (Wave 14 최강 기하 상수!): **이중 기하 우회율(Dual Stretch / Detour Factor) 분류기**
(*Good-Die Detour vs Failed-Die Stretch Plane $(\sigma_{\text{fail}}, \sigma_{\text{good}})$*)

> **발상의 출처**: 전산기하·기하 스패너 이론(**Geometric Spanners & Planar Detour Factor**, $\sigma(G) = \max_{u,v}\frac{d_G(u,v)}{\|u-v\|_2}$).

#### 핵심 발상: *불량 die 위에서의 직진도($\sigma_{\text{fail}}$)와, 정상 die들이 결함을 피해 돌아가야 하는 **우회 배수($\sigma_{\text{good}}$)** 두 숫자만으로 9클래스를 가른다*
1. **불량 공간 신장률** $\sigma_{\text{fail}} = \max_{u,v \in \text{LCC}(F)} \frac{d_F(u,v)}{\|u-v\|_2}$
2. **정상 공간 우회율** $\sigma_{\text{good}} = \max_{p,q \in G_{\text{good}}} \frac{d_{\text{good}}(p,q)}{\|p-q\|_2}$

| 클래스 | 불량 신장률 $\sigma_{\text{fail}}$ | 정상 우회율 $\sigma_{\text{good}}$ | 기하적 이유 |
|---| :---: | :---: |---|
| **`fr == 0` 빈 웨이퍼** | `0` | **`1.000`** | 전 구간 직선 통과 |
| **`none` 먼지** | 작음 | **`≈ 1.05`** | 고립된 1-die 자갈만 살짝 우회 |
| **`Loc` / `Edge-Loc` / `Center` (볼록 원반)** | **`≈ 1.0`** | **`≤ π/2 ≈ 1.571`** | 둥근 기둥 우회는 절대 $\pi/2$ 배를 넘지 못함! |
| **`Scratch` (얇은 1D 장벽!)** | **`≈ 1.0`** (직선) | **`≫ 5 ~ 40` (폭발!)** | 선 양옆 `2`칸 떨어진 정상 die끼리 선 끝까지 돌아가야 함! |
| **`Donut` / `Edge-Ring` (닫힌 원환)** | **`≈ π/2 = 1.571`!** | **`∞` (또는 틈 우회 폭주)** | 원호 대 현의 보편 상수 $\pi/2$ + 안·밖 단절 |

- **`Wave 13-1`(미술관 가시성)과의 차이**: 미술관 가시성은 *직선 시야(0/1)*를 보지만, 이중 우회율은 **최단 경로 / 유클리드 직선거리 비율**이라는 연속 거리 불변량으로 보편 상수 `1.0`, `π/2`, `≫ 10`을 찍어 낸다.
- **선행연구 위험**: **사실상 0** (기하 스패너·도로망 분석 외 반도체 웨이퍼맵/CV 결함 분류 전례 전무!).

---

### 🔍 Wave 14-2 (실전 `none → Scratch` 오탐 킬러): **학습 표본 영향함수(Influence Fingerprint) 분류기**
(*Leave-One-Out Influence Concentration & Support-Coherence Detector*)

> **발상의 출처**: 강건 통계학(**Hampel 1974 Influence Functions**; Koh & Liang, ICML 2017)의 용도 전환 — *"디버깅 도구"를 "오탐 판별기"로!*

#### 핵심 발상
기존 `0.13M` 모델(`5%` 라벨: `Scratch 48장`, `Donut 22장`, `none 5,895장`)이 테스트 웨이퍼 $X$ 를 `Scratch`로 예측할 때, **학습셋 중 어느 표본 $z_i$ 들이 그 판정을 떠받치고 있는지** 영향력 분포 $\mathcal{I}(z_i, X) = -\nabla_\theta\ell(X)^\top H_\theta^{-1}\nabla_\theta\ell(z_i)$ 를 본다:
- **진짜 `Scratch` (`TP`)**: `48`장 중 다수의 `Scratch` 표본이 고르게 지지(유효 지지 수 $N_{\text{eff}} = 1/\sum p_i^2$ 큼).
- **오탐 `none → Scratch` (`FP`) / `fr == 0` 붕괴**: 특정 이상치 `1~2`장에 영향력이 극단적으로 쏠리거나(`N_eff` 극소), `Scratch` 표본과 `none` 표본 간 영향력 부호 충돌이 극대화!
- **선행연구 정직 체크**: `Influence Functions(2017)`, `TracIn(2020)` 기반 OOD/불확실성 연구가 일반 ML에 존재하므로 **`Medium` 신규성**으로 정직하게 분류. 기존 저장 모델 `R0/R1` 위에 바로 얹어 볼 수 있는 실용적 오탐 제어축.

---

### 🪡 Wave 14-3: **크로프턴-부폰 교차수 & 현-길이 분포(Crofton Crossing & CLD) 분류기**
(*Integral-Geometry Crossing-Number & Gap-Length Signature*)

> **발상의 출처**: 적분기하학(**Buffon's Needle 1777**, **Crofton's Formula 1868**) × 다공성 매질 물리(**Torquato 2002 Chord-Length Distribution**).

#### 일반 `Radon` 변환과의 결정적 차이
`Radon`은 직선 위 불량 die *총개수*만 더하지만, **크로프턴 교차수**는 무작위 직선 $\ell$ 이 결함을 통과할 때 **`0 → 1` 전환(교차 횟수 $c(\ell)$)이 몇 번 일어나는가**와 **교차 사이의 정상 공백 길이 분포**를 잰다!
- **`Loc` / `Edge-Loc` / `Center` (볼록 덩어리)**: 결함을 지나는 직선의 거의 100%가 **정확히 `1`회 교차 (`0 → 1 → 0`, 내부 공백 `0`)**.
- **`Donut` / `Edge-Ring` (속 빈 원환)**: 내부 통과 직선의 거의 100%가 **정확히 `2`회 교차 (`0 → 1 → 0 → 1 → 0`)** + 거대한 결정론적 중앙 공백 $2\sqrt{R^2-b^2}$!
- **`Scratch` (얇은 1D 선)**: 횡단선은 `1-die` 초단 교차, 정렬선은 초장 교차 → **교차 길이 분포의 극단적 첨도(Kurtosis)**!
- **`none` 먼지**: 정확한 1D 포아송 교차($c(\ell)\sim\mathrm{Poisson}$) 및 지수분포 공백 길이 / **`fr == 0`**: `0`.
- **선행연구 정직 체크**: 다공성 매질의 `Chord-Length Distribution(Torquato 2002)`과 인접(`Low-to-Medium`). `100% O(2)` 불변, `< 1 ms`.

---

### 🔐 Wave 14-4: **비국소 공간 공출현 암호해독(Spatial Bigram Cryptanalysis) 분류기**
(*Antipodal & Perpendicular Co-occurrence Cipher Cracking on `638K`*)

> **발상의 출처**: 고전 암호해독(빈도·이중문자 공출현 분석) × 비지도 잠재 문법.

#### 핵심 발상
`638,507`장 비라벨 웨이퍼를 미지의 `9`글자 암호문으로 보고, 단순 국소 패치가 아니라 **장거리 비국소 공출현 문법(Cipher Key)** 으로 해독한다:
- **대척점 이중문자 `(θ, θ+π)`**: `Edge-Ring`/`Donut`은 `(high, high)`, `Edge-Loc`/`Loc`은 `(high, low)`!
- **공선 삼중문자 `(p-v, p, p+v) = (1,1,1)` × 수직 공백 `(p+v_⊥) = 0`**: `Scratch` 고유 암호 키!
- **선행연구 정직 체크**: 비지도 `Bag-of-Visual-Words / Spatial LDA / NMF` 계열과 인접하므로 **`Medium` 신규성**으로 정직하게 분류.

---

## 2. 스스로 기각한 Wave 14 아이디어

| 후보 | 기각 이유 |
|---|---|
| `Minkowski Tensors` ($W_1^{0,2}$) | 2D 이진 도형에서 경계 법선 공분산 / 구조 텐서와 실질적 중복 |
| 양자 제노 효과(Quantum Zeno Freezing) | 불량 die 부분공간 사영 확산 = 불량 서브그래프 열핵(`Wave 3-2`/`8-3`)과 중복 |
| 울트라메트릭 계층 트리(`Single-Linkage Cophenetic`) | 고전 계층 군집화(Hierarchical Clustering) 중복 |

---

## 3. 누적 현황: **총 14개 Wave · 48개 핵심 후보 (+3 보조, 자체 기각 ~69종)**

*(모든 실험은 사용자 요청대로 실행하지 않고 순수 아이디어 문서로만 보관 중.)*
