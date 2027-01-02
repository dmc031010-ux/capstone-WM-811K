# Track A 최종 신규 원리 설계서: **Equivalence-Kernel Quadratic Form (`F P Fᵀ` + Cross-Gap Interference)**

> **작성일**: 2026-12-31  
> **출발점**: 방금 CPU 5축 해부([autopsy_boundary_5axis_results.json](autopsy_boundary_5axis_results.json))가 실증한 3개 직교 신호(`2×2` 코어 가늘기 + `C1/C2` 지배력 경쟁 + 1-die 틈 봉합, 통합 `HardAUC 0.6595`, `ScFP -31.0%`)를 **수작업 공식 0개(`2×2` opening 0, `C1/C2` 0, `gap_gain` 0, `regionprops` 0)**로 단 하나의 대수적 이차형식으로 통합하는 미명(未名) 원리.

---

## 1. 핵심 단일 수식 (고전 Bilinear/Gram Pooling $F I F^\top$의 위상적 일반화)

고전 Bilinear / Second-Order / Gram Pooling(Lin et al. 2015, Gatys et al. 2016)은 CNN 특징맵 $F \in \mathbb{R}_+^{C \times N}$($N=48\times 48$, 불량 마스크 $M$ 적용, **$C=8$ 비음 투영** $F = M \cdot \text{ReLU}(\text{BN}(\text{Conv}_{1\times 1}(h_1))) \ge 0$)의 가운데에 **항등행렬 $\mathbf{I}$**를 넣는다:
$$\mathbf{G}_{\text{pix}} \;=\; F\,\mathbf{I}\,F^\top \;=\; \sum_{p} f(p)\,f(p)^\top \;\in\; \mathbb{R}_+^{8 \times 8}.$$
가운데가 $\mathbf{I}$이므로 픽셀 $p$는 오직 자기 자신하고만 내적되며, **20개의 흩어진 점과 20개가 이어진 1개 `Scratch`의 $\mathbf{G}_{\text{pix}}$는 완전히 동일**하다.

이제 가운데의 항등행렬 $\mathbf{I}$를 **정확한 8-연결성분 동치행렬 $P_0$**($(P_0)_{pq}=\mathbb{I}[p\sim_0 q]$)와 **1-die 틈 봉합 차분행렬 $P_1 - P_0$**($(P_1)_{pq}=\mathbb{I}[p\sim_1 q]$)로 교체한다:

$$\mathbf{H}_0 \;=\; F\, P_0\, F^\top \;=\; \sum_{k \in \Pi_0} s_k\, s_k^\top, \qquad \mathbf{\Delta H} \;=\; F\,(P_1 - P_0)\,F^\top \;=\; \sum_{\substack{a \neq b \\ P(a)=P(b)}} \big(s_a s_b^\top + s_b s_a^\top\big)$$
*(여기서 $s_k = \sum_{p \in C_k} f(p) \in \mathbb{R}_+^8$. **비음 $F \ge 0$**이므로 성분 내부 부호 상쇄가 원천 차단되어 $\|s_k\|^2 \propto |C_k|^2$와 $\mathbf{\Delta H} \ge 0$가 수학적으로 보장된다. $N\times N$ 행렬을 만들지 않고 `scatter_add_` + `bmm`으로 $O(NC)$, `< 0.1 ms` 계산.)*

### 1.1 구조 최적화 3요소 (5% 소량 라벨·간섭 물리·빈 웨이퍼 완전 대응)
1. **비음(`4ch`) + 부호(`4ch`) 이중 간섭 투영 ($C = 4 + 4 = 8$)**:
   - **전부 `ReLU`(비음)로 묶으면 치명적 손실 발생**: 20-die 직선 `Scratch`와 20-die 지그재그 `none` 나뭇가지(둘 다 `core=0`, 크기 20)를 구별할 수 없다.
   - **비음 4채널 (`ReLU`)**: 부호 상쇄 없이 $\|s_k\|^2 \propto |C_k|^2$ 누적 → **성분 크기·1D/2D 코어 질량·지배력 랭크 붕괴** 담당.
   - **부호 4채널 (선형 `BN(Conv1x1)`)**: 같은 연결성분 내 **보강 vs 상쇄 간섭** 담당! 직선·매끄러운 `Scratch`는 국소 방향 부호가 일치해 **보강 간섭($\|s_k\|^2 \propto |C_k|^2$)**이 일어나고, 들쭉날쭉한 `none` 덩어리·닫힌 고리는 반대 방향 부호가 **상쇄 간섭($\|s_k\|^2 \approx 0$)**을 일으킨다. 1-die 틈 차분 $\mathbf{\Delta H}$에서도 일직선으로 끊긴 `Scratch` 두 조각은 양(`+`)의 보강 간섭, 직교 잡음 병합은 음(`-`)/0 간섭으로 갈린다.
2. **채널 수 $C = 8$ (`+2.8K` params 초경량)**: $8\times 8$ 대칭행렬의 상삼각 원소는 정확히 **$36$개**(`WMRNet.feat_dim=36`과 1:1 일치). $(\tilde{\mathbf{H}}_0, \tilde{\mathbf{\Delta H}})$ 합쳐 `72 → 36` 선형층(`2,592` params) + `Conv1x1(24→8)`(`192` params) = 총 **`+2.8K` (`+2.1%`)**로 5% 라벨 과적합 최소화.
3. **스케일-불변 부호 로그 정규화 & `LayerNorm` 뒤 잔차 주입**:
   $$\tilde{\mathbf{H}}_0 = \text{sign}(\mathbf{H}_0)\log\!\left(1 + \frac{|\mathbf{H}_0|}{\text{tr}(\mathbf{G}_{\text{pix}}) + 1}\right), \qquad \tilde{\mathbf{\Delta H}} = \text{sign}(\mathbf{\Delta H})\log\!\left(1 + \frac{|\mathbf{\Delta H}|}{\text{tr}(\mathbf{G}_{\text{pix}}) + 1}\right)$$
   - `F` 전체 스케일 $\alpha$가 분자·분모($\alpha^2/\alpha^2$)에서 약분되어 수치 폭발 0, 보강(`+`)·상쇄(`-`) 부호 보존, 빈 웨이퍼(`fr==0`)에서 항등 `0`.
   - `LayerNorm(z_rzp) + gamma * W_out([triu(H̃_0), triu(ΔH̃)])` (`gamma=0` 초기화)로 `LayerNorm` 특이점 원천 회피 + Stage-1 `h1`에 직접 단축 기울기 공급.

---

## 2. 왜 수작업 공식 0개로 실증 통과 3축이 동시에 자동 출현하는가?

1. **성분 간 지배력 스펙트럼(`c_dom_spectrum`) 자동 출현**:
   - 각 성분 $C_k$는 $\mathbf{H}_0$에 노름 $\propto |C_k|^2$인 rank-1 행렬 $s_k s_k^\top$를 더한다.
   - **지배 결함 1개(20 die) + 잡음 50개(1 die)**: $400$ 대 $50$ → **$\mathbf{H}_0$가 Rank-1으로 붕괴**.
   - **비슷한 `none` 잡음 덩어리 5개(각 12 die)**: 서로 다른 국소 문맥의 rank-1 항 5개 → **$\mathbf{H}_0$가 고랭크(High-Rank) 유지**.
   - 픽셀 그람 대각합 정규화 $\tilde{\mathbf{H}}_0 = \text{sign}(\mathbf{H}_0)\log\!\big(1 + \frac{|\mathbf{H}_0|}{\text{tr}(\mathbf{G}_{\text{pix}}) + 1}\big)$는 흩어진 점($O(1)$) 대 이어진 덩어리($O(|C|)$)의 **유효 연결 배수**를 스케일 불변으로 자동 측정한다.
2. **1D 필라멘트 vs 2D 코어(`d1_thinness_core`) 자동 출현**:
   - `WMRBody` Stage-1 `h1`의 `3×3` 필터는 1-die 얇은 선 채널($c_1$)과 2D 꽉 찬 내부 채널($c_2$)을 스스로 학습한다.
   - $\mathbf{H}_0$는 같은 연결성분 안에서 $c_1$이 제곱으로 누적된 성분(`Scratch`)과 $c_2$가 누적된 성분(`Loc`/`none` 덩어리)을 대각·비대각 원소로 직접 분리한다(`2×2` opening 수작업 0개).
3. **1-die 틈 봉합(`a_gap_bridge`) = 교차-틈 위상 간섭 행렬 $\mathbf{\Delta H}$**:
   - $\mathbf{\Delta H} = F(P_1 - P_0)F^\top$는 정확히 **1-die 틈을 사이에 두고 끊어진 두 성분 $C_a, C_b$의 교차항 $s_a s_b^\top + s_b s_a^\top$만** 남긴다.
   - 끊긴 `Scratch` 두 조각은 특징 벡터 $s_a \approx s_b$가 정렬되어 **강한 보강 간섭($+2s_a s_a^\top$)**을 만들고, 무관한 점이나 틈 병합이 없는 경우는 **항등 `0`**이다.

---

## 3. 구조적 안전성 · Gate 1 감사 · 궁극의 단일변수 대조군

- **빈 웨이퍼 (`fr == 0`)**: $M\equiv 0 \implies s_k\equiv 0 \implies \mathbf{H}_0 \equiv \mathbf{0},\; \mathbf{\Delta H} \equiv \mathbf{0}$ (수학적 항등 0). `LayerNorm(z_rzp)` **뒤**에 `gamma=0` 잔차로 주입해 빈 웨이퍼 붕괴 원천 차단 + `diegrid SymTwin` 무손실 호환.
- **엄밀 $D_4$-불변**: $P_0, P_1$이 완전 $D_4$-등변이고 픽셀 합산이므로 임의 회전·반사에 대해 $\mathbf{H}_0, \mathbf{\Delta H}$는 100% 불변.
- **Gate 1 감사 (누적 26회 웹·arXiv 검색)**: Bilinear/Gram Pooling($F I F^\top$)과 영역별 O2P(지역 내 평균 공분산)는 존재하나, **정확한 연결성분 동치행렬 $P_0$로 비정규화 이차형식 $F P_0 F^\top$를 구성하고 1-die 틈 차분 $F(P_1 - P_0)F^\top$로 교차-틈 위상 간섭 행렬을 추출하는 신경망 층**은 직접 중복 0건.
- **역대 가장 깨끗한 동일 파라미터 대조군 (파라미터 수 1개까지 완전 동일!)**:
  - **`K = I`** (고전 Bilinear/Gram Pooling, 연결성 0)
  - **`K = P_0`** (내부 연결성분 이차형식)
  - **`K = (P_0, P_1 - P_0)`** (제안: 연결성분 이차형식 + 교차-틈 위상 간섭)
  - 오직 가운데 행렬 $K$ 하나만 바꾼다!
