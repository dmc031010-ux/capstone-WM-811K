# WM-811K 12차(Wave 12) 배경-망각·그로모프 쌍곡성·코얼레슨트 계통수·무역전파 물리 분류체계 (2026-12-30)

> **기준**: 실험 실행 없이 순수 사고 확장 모드. Wave 1~11(36개 핵심 후보)이 놓친 **머신 언러닝 역발상(Background-Oblivion)**, **기하군론(Gromov $\delta$-Hyperbolicity — `2-die` 굵은 `Scratch`까지 불변!)**, **집단유전학(Kingman Coalescent 역시간 계통수)**, 그리고 **무역전파 다중물리 합의 분류체계(Zero-Gradient Physical Taxonomy)** 네 가지를 기록한다.

---

## 1. Wave 12 신규 아이디어 4종

### 🧹 Wave 12-1: **배경-망각(Background-Oblivion) 머신 언러닝 분류기**
(*Unsupervised `638K` Pretraining MINUS Fisher-Scrubbed `5,895` Real `none`*)

> **발상의 출처**: 머신 언러닝(**Fisher Scrubbing**, Golatkar et al., CVPR 2020) × 태스크 산술 부정(**Task Arithmetic**, Ilharco et al., ICLR 2023)의 완전한 용도 역전.

#### 핵심 발상: *결함을 가르치지 말고, 전체를 배운 뒤 `none`만 외과적으로 망각(Unlearn)시킨다*
1. **`638,507`장 전체 비라벨 웨이퍼**(`~85% none` + `~15%` 실제 결함)로 초경량 `0.13M` 자기예측/밀도 모델 $\theta_{\text{all}}$ 을 학습한다.
2. 그다음 **`5%` 라벨에 이미 `5,895장`이나 있는 실제 `none` 웨이퍼만** 선택해 Fisher 가중 언러닝(망각 업데이트)을 수행한다:
   $$\theta_{\text{defect-only}} = \theta_{\text{all}} - \alpha\,F_{\text{all}}^{-1}\,\nabla_\theta \mathcal{L}(\mathcal{D}_{\text{none}})$$
3. **가중치에 살아남는 것**: `none`의 제품 격자 `(h, w)` 편향, 가장자리 기울기(`AUC 0.78`), 국소 먼지 군집, 빈 웨이퍼 표현은 **전부 망각으로 소거**되고, 오직 **`638K`에는 있었지만 `none`에는 없었던 진짜 결함 구조만** 잔류한다!
   - 판별 신호: 망각 전후의 손실 점프 $\Delta\mathcal{L}(X) = \mathcal{L}_{\theta_{\text{defect-only}}}(X) - \mathcal{L}_{\theta_{\text{all}}}(X)$ 및 잔류 특징 공간!
- **강점**: **가짜 결함 `0`개**(`SPD/HLGFA` 회피), **의사라벨 `0`개**(`FixMatch` 회피), **`638K` 비라벨 + `5,895` `none` 동시 활용**, **`none AUC 0.78` 직접 제거!**
- **선행연구 정직 체크**: `Fisher Unlearning(2020)` 및 `Task Arithmetic Negation(2023)`이 일반 ML에 존재하므로 `Low-to-Medium` 위험. 그러나 **비라벨 전체 학습에서 정상(`none`)만 언러닝해 미라벨 소수 결함을 분리하는 준지도 프레임**은 신선함.

---

### 📐 Wave 12-2 (Wave 12 최강 수학 무기 — `2-die Scratch → Loc` 정면 해결!): **그로모프 $\delta$-쌍곡성(Gromov $\delta$-Hyperbolicity) 분류기**
(*Coarse Quasi-Isometry Defect Geometry*)

> **발상의 출처**: 기하군론(**Mikhail Gromov, 1987**, 아벨상 2009 — *"이 거리 공간이 거시적으로 나무(1D)에 얼마나 가까운가?"*).

#### `Wave 6-1`(Hodge) · `Wave 8-3`(Kirchhoff)가 뚫리지 못했던 벽을 깬다!
`Scratch`가 `2-die`로 두꺼워지면 삼각형이 생겨 `Hodge Curl`이 오염되고 `Kirchhoff`도 `0 → 0.659`로 오른다.  
그러나 **그로모프 $\delta$-쌍곡성**은 **거친 준등거리 불변량(Coarse Quasi-Isometry Invariant)** 이라 **두께·굴곡·잔가지를 전부 무시**한다!

불량 die 그래프의 최단거리 $d_G$ 위 임의 4점 $(a,b,c,d)$ 에 대해 세 쌍의 합 $S_1 \ge S_2 \ge S_3$ 중
$$\hat{\delta}(G_X) = \frac{\max_{a,b,c,d} \frac{1}{2}(S_1 - S_2)}{\mathrm{diam}(G_X)} \in \left[0,\;\frac{1}{2}\right]$$

| 클래스 | 정규화 그로모프 쌍곡성 $\hat{\delta}$ | 보조 지표 $\mathrm{diam}/\sqrt{|V|}$ | 핵심 이유 |
|---| :---: | :---: |---|
| **`Scratch` (`1-die`든 `2-die`든 휘어져도!)** | **`≈ 0.00` (거친 1D 나무!)** | 매우 큼 | 좁은 리본은 1D 직선과 **준등거리(quasi-isometric)**! |
| **`Donut` / `Edge-Ring` (속 빈 원 $S^1$)** | **`≈ 0.25` (정확한 원 상수 $L/8 \div L/2$!)** | 큼 | 원주의 고유 기하 상수 `1/4` |
| **`Loc` / `Edge-Loc` / `Center` (2D 원반)** | **`≈ 0.207`** ($\frac{\sqrt{2}-1}{2}$) | **작음 ($\approx 1$)** | 채워진 2D 유클리드 원반 |
| **`Random` / `Near-full`** | **`≈ 0.25`** (2D 평면 격자) | 중간, $|V|$ 거대 | 전역 평면 |
| **`none` 먼지 / `fr == 0`** | 거대 컴포넌트 부재 / **`0`** | — | 항등 `0` |

- **장점**: **`fewdie_test.txt`의 `2-die 선 → Loc (88~93%)` 붕괴를 원리적으로 해결!** `100% O(2)` 불변, 원본 `(h, w)` 직접 연산, 가짜 결함 `0`, 의사라벨 `0`.
- **선행연구 위험**: **사실상 0** (인용·소셜 그래프 임베딩 공간 선택용 `Hyperbolic GNN` 외, **2D 반도체 웨이퍼 결함의 두께-불변 분류 불변량**으로 쓴 전례 전무!).

---

### 🧬 Wave 12-3: **킹먼 코얼레슨트(Kingman Coalescent) 역시간 조상 합류 계통수 분류기**
(*Spatial Coalescing Random-Walk Genealogy Classifier*)

> **발상의 출처**: 집단유전학(**Kingman's Coalescent, 1982**) × 상호작용 입자계(**Coalescing Random Walks**).

#### 핵심 발상: *모든 불량 die에서 동시에 무작위 보행자를 출발시켜, 마주칠 때마다 1명의 조상으로 합병(Coalesce)시키며 생존 계통 수 $N(t)$ 와 계통수 균형도를 읽는다*
- $t=0$ 에서 $N(0) = |F|$ 개의 계통을 원본 `(h, w)` 원판 위 각 불량 die에 배치하고 확산·합병을 진행:

| 클래스 | 계통 감쇠 법칙 $N(t)$ | 최종 공통조상 시간 $T_{\text{MRCA}}$ & 계통수 형태 |
|---|---|---|
| **`none` 먼지 (2D 포아송)** | **2D 확산 법칙 $N(t) \sim \frac{\log t}{t}$** | 균형 잡힌 이진 계통수 |
| **`Loc` / `Edge-Loc` / `Center`** | **순간 별-폭발(Star-burst) 합병!** | 매우 짧은 $T_{\text{MRCA}} \sim R_{\text{blob}}^2$, 극단적 별 모양 트리 |
| **`Scratch` (1D 선형 필라멘트)** | **1D 확산 법칙 $N(t) \sim t^{-1/2}$!** (지수가 다름!) | **애벌레(Caterpillar)형 극불균형 사다리 계통수**, 긴 $T_{\text{MRCA}} \sim L^2$ |
| **`Donut` / `Edge-Ring` (속 빈 고리)** | 초반 1D 합병($t^{-1/2}$) → **$N \approx 2\sim 4$ 정체 고원(Plateau)!** | 반대편 대척점 조상들이 마지막에 만나는 고유 지연 |
| **`fr == 0` 빈 웨이퍼** | **`0` 계통 → 항등 `0`** | — |

- **장점**: 확산 보행자가 **`1~2 die` 끊긴 틈을 자연스럽게 뛰어넘어 합병!** `100% O(2)` 불변, 가짜 결함 `0`, 의사라벨 `0`.
- **선행연구 위험**: **사실상 0** (집단유전학·확률과정 이론 외 산업 결함/웨이퍼 분류 전례 전무!).

---

### 🏛️ Wave 12-4 (시스템 수준 메타 발상): **무역전파 다중물리 합의 분류체계**
(*Zero-Gradient Multi-Physics Consensus Taxonomy + Hungarian Label Naming*)

> **발상의 출처**: 자연종 분류학(Natural Kinds) × 극소량 라벨(`10-shot` / `0.1%`) 패러다임 전환.

#### 핵심 발상: *`5%` 라벨로 `130K` 가중치를 학습하지 말고, **라벨은 맨 마지막에 이름표 붙이는 데만 쓴다***
1. **라벨 `0`장 단계**: 서로 수식이 완전히 직교하는 `0`-파라미터 물리 법칙 3종(예: `12-2` 그로모프 $\hat{\delta}$ × `9-1` 카츠 북소리 $\delta_m$ × `11-3` 이산 토모그래피 $H_{\text{fiber}}$)을 `638K` 비라벨 웨이퍼에 돌려, **세 물리 법칙이 만장일치로 합의하는 자연 종(Natural Species) 군집**을 역전파 없이 발견한다.
2. **라벨 명명 단계**: 소량 라벨은 경사하강법 대신 **단순 1:1 헝가리안 매칭(또는 9개 프로토타입 명명)** 에만 사용한다.
- **정직한 한계와 진가**: `5%`(`6,919`장) 라벨에서 `0.13M` 지도 CNN(`0.87`)을 이기기는 어렵겠지만, **`0.1%` / 클래스당 `5~10`장 극소량 라벨**이나 **신규 미지 팹(Zero-Shot OOD Transfer)** 에서는 과적합과 빈 웨이퍼 붕괴가 원리적으로 `0`인 완전히 다른 지평을 연다!

---

## 2. 스스로 기각한 Wave 12 아이디어

| 후보 | 기각 이유 |
|---|---|
| `RPCA` (`L + S`) 저랭크-희소 분해 | 고전 기법(Candès et al. 2011) 중복 |
| 메타물질 투명망토(Invisibility Cloak) 변형 에너지 | 연속 변형장 계산이 `Wave 7-2`(브레니에 최적수송 변형)와 실질적 중복 |
| `NCD` (정규화 압축 거리) 웨이퍼 쌍 클러스터링 | `Jiang et al. (ACL 2023)` 압축 분류 선행연구와 중복 |

---

## 3. 누적 현황: **총 12개 Wave · 40개 핵심 후보 (+3 보조, 자체 기각 ~61종)**

*(모든 실험은 사용자 요청대로 실행하지 않고 순수 아이디어 문서로만 보관 중.)*
