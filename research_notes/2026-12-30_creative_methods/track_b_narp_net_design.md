# Track B 신규 방법론 설계서: **`NARP-Net`** *(Null-Anchored Perturbation-Density Polar-Resultant Network)*

> **작성일**: 2026-12-31  
> **상태**: 오류 해부 및 Gate 1 선행연구 감사 완료 · 사전등록 완료 (`PID 33224` GPU 종료 후 구현·스모크 테스트 대기)  
> **선행 근거**:
> - `s1_soft_kd` 3시드 Val 혼동행렬 해부 (`Val 0.8707 / Test 0.8819`, 총 오류 `431.3`장)
> - [autopsy_boundary_5axis_results.json](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/track_a_global_cc/autopsy_boundary_5axis_results.json) (Track A 전역 연결성분 5축 해부 — Track A와 완전 직교 설계)
> - [wafer_map_data.md](file:///F:/umm_export/capstone-WM-811K/.agents/skills/wafer-map-knowledge/references/wafer_map_data.md), [experiment_pitfalls.md](file:///F:/umm_export/capstone-WM-811K/.agents/skills/wafer-map-knowledge/references/experiment_pitfalls.md)

---

## 1. 최강 기준선 `s1_soft_kd` (`Val 0.8707 / Test 0.8819`) 431.3개 오류 X-Ray 해부

3시드 평균 Val 총 오류 **`431.3`장** (`d→n 167.3 [38.8%]`, `n→d 134.0 [31.1%]`, `d→d 130.0 [30.1%]`):

| 오류 군집 | 주요 혼동 쌍 (3시드 평균 장수) | 원인 구조 (`WMRNet` 코드 직접 확인) |
| :--- | :--- | :--- |
| **A. 가장자리·실루엣 오염 + `none` 경계** | `Edge-Loc↔none` (**101.3**), `Loc↔none` (**85.0**), `Center↔none` (**45.6**), `Scratch↔none` (**42.0**) | `WMRBody`가 웨이퍼 원판 경계 `0→0.5` 계단 에지 응답을 불량 응답과 섞어 처리. 빈 웨이퍼(`fr==0`)에서도 제품 실루엣 정보(`AUC 0.67`)가 남아 `soft_kd` seed1에서 **`EmptyFP = 20.97%` (12,231/58,328장)** 폭증 |
| **B. `6×6` Max-Only `RZP`의 각도·반경 맹점** | `Edge-Loc↔Loc` (**35.7**), `Edge-Loc↔Edge-Ring` (**23.3**), `Loc↔Center` (**16.3**), `Donut→Loc` (**5.7**, Donut 재현율 10% 손실 ≈ Macro **-0.8%p**) | `RadialZonePool2d`가 `6×6`에서 3구역(`r<0.45, 0.45..0.75, >=0.75`) **단일 `amax`**만 취함. ① 1픽셀 점(`Edge-Loc`/`Loc`)과 $360^\circ$ 고리(`Edge-Ring`/`Donut`)를 `amax`만으로 구분 불가, ② `r=0.45, 0.75` 불연속 계단 경계 |
| **C. 전역 연결성분 맹점** *(Track A 전담)* | `Loc↔Scratch` (17.0), `Scratch↔none` (42.0) | Track A (`CQC-Layer` / `TopoJump`)가 `48×48` Stage-1 연결성분으로 전담 → **Track B는 A·B 맹점에 집중해 완전 직교** |

---

## 2. 이름 없는 단일 통합 원리: **`NARP-Net`**

> **핵심 원리**: 자연 RGB 이미지에는 존재하지 않는 웨이퍼맵 고유 물리 영점 $x_0 = 0.5\cdot\mathbb{I}(x>0)$ (동일 제품 실루엣, 불량 0개)을 공유 CNN 인코더에 함께 통과시켜 **실루엣 응답을 픽셀 단위로 정확히 소거한 순수 불량 섭동장 $\Delta f_{12}(x) = f_{12}(x) - f_{12}(x_0)$** 을 얻고, 그 위에서 학습된 비음 섭동 확률밀도 $q_k(p)$의 **$O(2)$-불변 극좌표·원형합성장 모멘트 $(e_k, \bar{r}_k, \sigma_{r,k}, R_{1,k}, R_{2,k})$** 를 영점 고정 리드아웃으로 통합한다.

### 2.1 정확한 수식 — **v2 수정판** (파라미터 `+~4.6K`, 총 `~135.6K`, `diegrid` 무손실 초기화 호환)

입력 $x \in \{0, 0.5, 1.0\}^{96\times 96}$와 결정론적 빈 웨이퍼 $x_0 = 0.5\cdot\mathbb{I}(x > 0.25)$를 공유 `WMRBody`에 통과시킨다(**모든 bias·BN·LN·`diegrid` 가중치 100% 보존**, `#171`의 `-7.24%p` 붕괴 회피):

0. **동일 배치 통계 매칭 BN (Matched-Stats BN Forward — v2 필수 보완)**:
   - 학습 시 `x`와 `x_0`를 섞어 `BatchNorm2d`에 넣으면 빈 웨이퍼가 BN running stats를 오염시키고, `x_0` 단독으로 `.train()`을 돌리면 `var(x_0)≈0`으로 폭발한다.
   - **해결**: `x`만으로 BN 배치 통계 $(\mu_x, \sigma_x^2)$ 및 running stats를 갱신하고, `x_0`는 **`x`의 동일 $(\mu_x, \sigma_x^2)$로 정규화**한다(`training=False` 호출, `bn.weight/bias` 공유). 이로써 `diegrid` BN 통계가 100% 보존되면서 학습·추론 모두에서 $x = x_0 \implies \Delta f \equiv 0$이 항등 성립한다.

1. **영점 실루엣 차분 섭동장 (Null-Subtracted Feature Perturbation)**:
   $$\Delta f_{12}(x) = f_{12}(x) - f_{12}(x_0) \in \mathbb{R}^{56\times 12\times 12}, \qquad \Delta z_{\text{rzp}}(x) = \phi_{\text{rzp}}(x) - \phi_{\text{rzp}}(x_0) \in \mathbb{R}^{36}.$$
   - 웨이퍼 가장자리 `0→0.5` 계단 실루엣 응답이 픽셀 단위로 소거되고, 빈 웨이퍼(`fr==0`)에서는 $\Delta f_{12}\equiv 0$, $\Delta z_{\text{rzp}}\equiv 0$.
   - *(추론 최적화: 현장/평가 시 동일 제품 실루엣 $x_0$에 대한 $f_{12}(x_0), \phi_{\text{rzp}}(x_0)$는 제품별 캐싱 가능 → 실측 추론 1.0x 유지.)*

2. **학습된 섭동 확률밀도 및 $O(2)$-불변 극·공분산·반경-접선 리드아웃 (`PR-Pool v2`)**:
   - 편향 없는 $1\times 1$ 사영으로 $K=32$개 비음 섭동 채널 생성:
     $$a_k(p) = \operatorname{ReLU}\!\big(\operatorname{Conv}_{1\times 1}^{\text{nobias}}(\Delta f_{12})_k(p)\big)\cdot V_{12}(p) \ge 0.$$
   - 채널별 총 섭동 에너지·영점 게이트·정규화 섭동밀도:
     $$E_k = \sum_{p\in V_{12}} a_k(p), \qquad g_k = \frac{E_k}{E_k + \operatorname{softplus}(\tau_k)} \in [0, 1), \qquad q_k(p) = \frac{a_k(p)}{E_k + \varepsilon}.$$
   - `12×12` 유효 원판 좌표 $u_p=(y_p,x_p)\in[-1,1]^2$, $(r_p, \theta_p)$ 위에서 **7개 엄밀 $O(2)$-불변 모멘트** 계산 ($\psi_{\text{PR}}(x) \in \mathbb{R}^{7K}$):
     - **강도**: $e_k = \log(1 + E_k / |V_{12}|)$
     - **연속 평균 반경**: $\bar{r}_k = g_k \sum_p q_k(p)\, r_p$ (`Center 0.15 / Donut·Loc 0.50 / Edge 0.88`, 불연속 계단 제거)
     - **반경 퍼짐(속빔/범위)**: $\sigma_{r,k} = g_k \sqrt{\sum_p q_k(p)\,(r_p - \mu_{r,k})^2 + \varepsilon} - g_k\sqrt{\varepsilon}$
     - **1차 원형 합성장 ($m=1$ 쌍극자 집중도)**:
       $$R_{1,k} = g_k\sqrt{\Big(\sum_p q_k(p)\cos\theta_p\Big)^2 + \Big(\sum_p q_k(p)\sin\theta_p\Big)^2 + \varepsilon} - g_k\sqrt{\varepsilon}$$
       (`Edge-Ring`/`Donut`/`none` $\approx 0$ vs `Edge-Loc`/`Loc` $\approx 0.9$)
     - **2차 원형 합성장 ($m=2$ 축/지름 집중도)**:
       $$R_{2,k} = g_k\sqrt{\Big(\sum_p q_k(p)\cos 2\theta_p\Big)^2 + \Big(\sum_p q_k(p)\sin 2\theta_p\Big)^2 + \varepsilon} - g_k\sqrt{\varepsilon}$$
       (중심 통과 지름 `Scratch` 포착)
     - **2D 공분산 고유 신장률 (v2 추가 — 비중심 `Scratch` vs `Edge-Loc` 분리)**:
       $\mu_k = \sum_p q_k(p) u_p$, $\Sigma_k = \sum_p q_k(p)(u_p-\mu_k)(u_p-\mu_k)^\top$ 의 닫힌 고유값 $\lambda_1\ge\lambda_2$:
       $$\alpha_k = g_k \frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \varepsilon} \in [0, 1]$$
     - **반경-접선 정렬도 (v2 추가 — `Edge-Loc` 호 vs 반경 `Scratch` 직교 분리)**:
       $v_k = \mu_k / \sqrt{\|\mu_k\|^2 + \varepsilon}$, $v_{k,\perp} = (-v_{k,x}, v_{k,y})$에 대해 (특이점 0, 엄밀 $O(2)$-불변):
       $$\rho^{\parallel-\perp}_k = g_k \frac{v_k^\top \Sigma_k v_k - v_{k,\perp}^\top \Sigma_k v_{k,\perp}}{\operatorname{tr}(\Sigma_k) + \varepsilon} \in [-1, +1]$$
       (`Edge-Loc` 접선 호 $\to -1$, 반경 `Scratch` $\to +1$, 원형 대칭 `Center/Donut/Edge-Ring` $\to 0$)

3. **표현력 무손실 영점 고정 리드아웃 (Null-Anchored Unconstrained-Defect Bias)**:
   $$z(x) = c_{\text{base}} + W_{\text{rzp}}\,\Delta z_{\text{rzp}}(x) + W_{\text{pr}}\,\psi_{\text{PR}}(x)$$
   단, $W_{\text{rzp}}, W_{\text{pr}}$는 `bias=False` (`W_pr`는 0-초기화), 8개 결함 바이어스 $b_0, \dots, b_7 \in \mathbb{R}$는 완전 자유 학습, `none` 바이어스만
   $$b_8 = \max_{c < 8} b_c + \operatorname{softplus}(\beta_{\text{margin}}) + 3.0$$
   로 고정한다.

### 2.2 수학적 정리 (검증 가능 불변식)
1. **빈 웨이퍼 오탐 0.00% 정리**: 임의의 시드·에폭·미관측 816종 제품에서 $\text{fr}(x)=0 \implies x \equiv x_0 \implies \Delta z_{\text{rzp}}\equiv 0,\; \psi_{\text{PR}}\equiv 0 \implies z_8(x) \ge \max_{c<8} z_c(x) + 3.0 \implies \hat{y}(x) \equiv \text{none}$ (**`EmptyFP = 0.00%` 수학적 보장**).
2. **빈 웨이퍼 실루엣 지름길 소거 정리**: 빈 웨이퍼 로짓이 제품 `(h, w, dies)`에 무관한 상수 $c_{\text{base}}$이므로 빈 웨이퍼 제품 AUC `0.67 → 0.500` 정확 소거.
3. **기존 `diegrid` 가중치 100% 호환**: `W_pr = 0` 초기화 시 `WMRBody`·`RZP`·`LayerNorm` 가중치를 누락 없이 로드.

---

## 3. Gate 1 선행연구 감사 요약 (웹·arXiv 적대적 검색 완료)

- **직접 중복 배제 완료** (이번 탐색에서 검색으로 확인 후 즉시 기각한 개념들):
  - Bispectrum pooling (`2407.07655`, `2511.XXXXX`, `2605.07270`) → 기각
  - Concentric ring sorting / quantile pooling (Fuhl et al., Horváth `2007.10495`) → 기각
  - Steerable $E(2)$/$C_4$-irrep CNN (Weiler & Cesa 2019) → 기각
  - Counterfactual background swap (`2106.01127`) → 기각
  - Bias-Free CNN (`1906.05478`, `#171`) → bias 제거 없이 차분으로 영점 고정하므로 원리 상이
- **가장 가까운 인접 영역 및 경계**:
  - 영상 차분/변화검출(비디오 두 프레임 간 차분), XAI 사후 귀속(Integrated Gradients $f(x)-f(x_0)$), 원형 통계학의 평균 합성장 $R$ (방향 통계 정의 자체).
  - **고유 결합 원리**: *"단일 웨이퍼에서 결정론적 무불량 실루엣 쌍둥이 $x_0$를 구성해 심층 CNN 특징맵의 실루엣 응답을 소거($\Delta f_{12}=f_{12}(x)-f_{12}(x_0)$)하고, 이 순수 섭동밀도 $q_k(p)$의 원형 합성장 $(R_1, R_2)$ 및 연속 반경 모멘트 $(\bar{r}, \sigma_r)$를 무손실 영점 고정 리드아웃으로 End-to-End 학습하는 구조"*는 공개 웹·arXiv 감사에서 직접 중복 0건. *(IEEE Xplore/Scopus/특허 DB는 미조회.)*

---

## 4. 사전등록 1단계 분해 검증 계획 (`experiment_pitfalls.md` 체크 완료)

**적용되는 `experiment_pitfalls.md` 주의점**:
- 3시드(`0, 1, 2`) 필수, 최강 레시피(`diegrid` 28step Val `0.8703` & `s1_soft_kd` Val `0.8707 / Test 0.8819`) 대비 동일 레시피 비교, Val로만 선택·Test 마지막 1회, `present_classes_only` 층화, `EmptyFP (58,328장)` + `Empty-Wafer Product AUC` 동시 계측, 부품별 단독 대조군 필수.

### 4개 단일 변인 대조군 (모두 `diegrid` 초기화, 28 step/ep × 60ep, `seeds 0, 1, 2`)
1. **`B0`**: 기존 `wmr131k_rzp_diegrid` (`Val 0.8703 / Test 0.8772`, `EmptyFP 1.97%`)
2. **`N1` (NullDiff-Only)**: `Δz_rzp = φ(x) - φ(x_0)` + `c_base` (순수 영점 고정 + 실루엣 소거 효과만 분리)
3. **`N2` (PR-Pool-Only, no `x_0`)**: `x_0` 차분 없이 raw `f_12`에 `PR-Pool`만 추가 (`x_0` 차분이 섭동밀도에 진짜 필수인지 검증)
4. **`N3` (`NARP-Net` 본체 = NullDiff + PR-Pool)**: 통합 본체

### 사전 고정 합격선 (2단계 `NARP-Net + soft_kd` 진출 조건)
- **주지표**: `N3` 3시드 평균 `Val Macro F1`이 `B0 (0.8703)` 대비 **`+0.0040 (+0.40%p)` 이상** AND **3/3 시드 승리** AND `N1`, `N2` 단독 대조군을 모두 상회.
- **표적 오류 개선**: `d↔d` 표적 군집(`Edge-Loc↔Edge-Ring`, `Donut→Loc`, `Edge-Loc↔Loc`, `Loc↔Center`) 또는 `Val d↔n` 총오류가 순감소.
- **안전·지름길 불변식**: `EmptyFP = 0.00% (0/58,328)` 전 시드 달성 + 빈 웨이퍼 제품 AUC `= 0.500`.
- **탈락 시**: `N3`가 `B0` 대비 `+0.40%p` 미만 또는 `N1`/`N2` 미상회 시 즉시 폐기(또는 `N1`이 무손실 안전장치로만 작동하면 안전장치로만 분리 기록).
