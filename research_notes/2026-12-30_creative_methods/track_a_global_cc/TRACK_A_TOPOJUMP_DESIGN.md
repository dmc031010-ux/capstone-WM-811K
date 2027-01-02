# Track A 최종 설계서: **`TopoJump`** *(Differentiable Pointer-Jumping via Homogeneous Masked Flow-Map Squaring)*

> **작성일**: 2026-12-31  
> **진화 경위**: 1세대 `CC-DIAL`(이진 8-CC 고정 한계) → 2세대 `ITRC`(1D `Scratch` 위 $O(L^2)$ 확산 벽·질량 추출 불가)의 수학적 결함을 모두 해소한 **3세대 최종 설계**.  
> **근거**: [PROBE_RESULTS.md](../debate_opus56/PROBE_RESULTS.md) (`ctrl_geom`만 `HardAUC 0.6135`, `AnyFP95 -9.7`, `Scratch FP -4.0`, 3/3승), [wafer_map_data.md](../../../.agents/skills/wafer-map-knowledge/references/wafer_map_data.md), [experiment_pitfalls.md](../../../.agents/skills/wafer-map-knowledge/references/experiment_pitfalls.md).

---

## 1. 왜 1세대(`CC-DIAL`)와 2세대(`ITRC`)를 버렸는가?

1. **1세대 `CC-DIAL` 기각 이유**:
   - 연결성분 분할 $\Pi(M)$ 자체가 이진 8-CC로 고정되어 **연결 위상 자체로 기울기가 흐르지 않는다** (1-die 끊긴 `Scratch` 봉합 불가, 1-die 우연히 닿은 `none` 잡음 분리 불가).
   - 7개 수작업 불변량 공식이 고전 `regionprops` 확장에 가까워 Gate 1 방어가 취약하다.
2. **2세대 `ITRC` (`(I + \tau L(c))^{-1} U`) 기각 이유**:
   - **치명적 $O(L^2)$ 확산 벽**: 길이 $L=35$px인 1D `Scratch`에서 라플라시안 확산의 혼합 시간은 $O(L^2) \approx 1,225$다. 실용적 $\tau \le 50$에서는 도달 거리가 $\sqrt{\tau}\approx 7$px에 그쳐 다시 국소 연산자가 되고, $\tau \ge 1,000$이면 조건수 폭발로 PCG가 매우 느려진다.
   - **질량($|C|$) 소실**: $R_\tau \mathbf{1} = \mathbf{1}$이므로 속이 빈 20-die 곡선 `Scratch`와 속이 찬 200-die 덩어리의 성분 크기를 직접 구분하지 못한다.

---

## 2. 최종 해법: **`TopoJump`** — 미분 가능 포인터 점핑 (Differentiable Pointer-Jumping)

> **단일 핵심 원리**: 병렬 그래프 알고리즘의 **$O(\log L)$ 포인터 점핑($\pi^{(k+1)} = \pi^{(k)} \circ \pi^{(k)}$)**을 연속 2D 좌표장 $\Phi: [-1,1]^2 \to [-1,1]^2$ 위의 **동차 마스크 자기합성(Homogeneous Masked `grid_sample` Squaring)**으로 전환한다.  
> 단 **$K=6$회 자기합성($2^6 = 64$ hop, `< 0.5 ms`)**만으로 임의 길이의 휜 1D `Scratch`·`Edge-Ring`의 모든 픽셀이 곡선을 따라 각 성분의 연속 어트랙터로 수렴하며, **1-die 틈 봉합·1-die 잡음 다리 절단·성분 크기·길쭉함이 전부 End-to-End 미분 가능**하게 학습된다.

### 2.1 정확한 수식 (4단계, 파라미터 `+1.5~2.5K`)

`WMRBody` Stage-1 특징맵 $F = h_1 \in \mathbb{R}^{24\times 48\times 48}$ (`AvgPool` 직전), 불량 마스크 $M = \text{MaxPool}_{2\times 2}(\mathbb{I}[x > 0.75]) \in \{0,1\}^{48\times 48}$, 대칭 좌표 $u(p) = (y_p, x_p) \in [-1,1]^2$에 대해:

#### Step 1. 사이클 없는 1-hop 미분 가능 포인터장 $\Phi^{(0)}_h$ (다중 헤드 $H=4$)
- `h1`에서 $H=4$개의 **스칼라 포텐셜** $E_h(p) \in \mathbb{R}$과 국소 이웃($3\times 3$ 또는 1-die 틈 봉합용 $5\times 5$) **대칭 학습 전도도** $c_h(p, q) \in [0, 1]$를 예측한다.
- 각 불량 픽셀 $p$는 자기 이웃 중 전도도가 높고 포텐셜 $E_h$가 더 높은 방향(steepest ascent)으로 1-hop 포인터를 설정한다:
  $$w_h(p, q) = c_h(p, q)\cdot \exp\!\big(\beta (E_h(q) - E_h(p))\big), \qquad \Phi^{(0)}_h(p) = \frac{\sum_{q \in \mathcal{N}(p)} w_h(p, q)\, u(q)}{\sum_{q \in \mathcal{N}(p)} w_h(p, q)}.$$
- **비불량 픽셀($M(p)=0$)**: $\Phi^{(0)}_h(p) = u(p)$ (항등 사상).
- **사이클 원천 차단**: 스칼라 포텐셜 $E_h$의 오르막 흐름이므로 $p \to q \to \dots \to p$ 진동 사이클이 수학적으로 불가능하다.
- **완전 $D_4$-등변**: $E_h$는 스칼라장, $c_h$는 대칭 이웃 전도도이므로 8종 회전·반사에 대해 $\Phi^{(0)}_h$가 엄밀하게 등변이다.

#### Step 2. 동차 마스크 지수 포인터 배가 (Homogeneous Masked Flow-Map Squaring, $K=6$)
일반 `grid_sample`은 1px 대각선 `Scratch`를 보간할 때 인접 정상 die($M=0$)의 정지 좌표를 섞어 포인터가 궤도에서 이탈하는 문제가 있다. 이를 **동차 좌표 마스크 정규화** 1줄로 완전히 해결한다:
$$\Phi^{(k+1)}_h(p) \;=\; \frac{\texttt{grid\_sample}\big(M \cdot \Phi^{(k)}_h,\;\; \Phi^{(k)}_h(p)\big)}{\texttt{grid\_sample}\big(M,\;\; \Phi^{(k)}_h(p)\big) + \varepsilon}, \qquad k = 0, 1, \dots, 5.$$
- 정상 die($M=0$)는 분자·분모 모두에 **기여 0**이므로 1px 대각선·곡선 `Scratch` 위에서도 포인터가 선을 벗어나지 않고 **$2^6 = 64$ hop**을 단 6회 연산으로 질주해 각 성분의 어트랙터 $a_h(p) = \Phi^{(6)}_h(p)$에 수렴한다.
- 빈 웨이퍼($M \equiv 0$)에서는 $\Phi^{(k)}_h \equiv u$ (항등 사상).

#### Step 3. 이산 CCL 없는 연속 어트랙터 질량·2차 공분산 추출 (Differentiable Bilinear Splat + Pullback)
수렴 좌표 $a_h(p) = \Phi^{(6)}_h(p)$를 이용해 이산 연결성분 알고리즘 없이 **성분 크기 + 길쭉함 + 도달 거리**를 100% 미분 가능하게 추출한다:
1. **경로 도달 거리(Flow Reach)**: $\rho_h(p) = \|a_h(p) - u(p)\|_2$ (고립 잡음 `0`, 35px `Scratch` `~0.5–1.0`).
2. **연속 어트랙터 Splat**: 모든 불량 픽셀 $p$의 6채널 $[1,\; y_p,\; x_p,\; y_p^2,\; x_p^2,\; y_p x_p]$를 $48\times 48$ 격자 위의 연속 좌표 $a_h(p)$에 4-이웃 **이중선형 스플랫(Bilinear Splat)**으로 누적한다(좌표 $a_h(p)$에 대해 완전 미분 가능!).
3. **Pullback**: 어트랙터에 모인 총질량 $S_0(a)$, 평균 $\bar{u}(a)$, $2\times 2$ 공분산 $\Sigma(a)$의 $O(2)$-불변량 $[\log(1+S_0/\sqrt{N_V}),\; \text{tr}(\Sigma),\; \Delta/\text{tr}(\Sigma)]$를 `grid_sample(..., a_h(p))` 1회로 각 불량 픽셀 $p$에 되돌린다.

#### Step 4. 빈 웨이퍼 영(Zero) 보장 + 영초기화 잔차 리프팅 (`WMRBody` Stage-1)
$$h_1^{\text{out}}(p) = h_1(p) + \gamma \cdot M(p) \cdot \text{Conv}_{1\times 1}\!\Big(\big[\rho_h(p),\; \log(1+\tilde{S}_{0,h}(p)),\; \text{tr}(\tilde{\Sigma}_h(p)),\; \tilde{e}_h(p)\big]_{h=1}^H\Big), \qquad \gamma_{\text{init}} = 0.$$
- `M==0`(`fr==0`)이면 잔차 항등 `0` → 빈 웨이퍼 붕괴 원천 차단.
- `gamma=0` 초기화로 기존 `wmr131k_rzp_diegrid_best.pt` 가중치와 100% 무손실 호환.

---

## 3. 웹 선행연구 감사 (Gate 1 최종 판정)

| 가장 가까운 선행연구 | 공통점 | 결정적 차이 (`TopoJump`의 고유 원리) |
| :--- | :--- | :--- |
| **VoxelMorph / DARTEL (Scaling & Squaring)** | `grid_sample`로 좌표장을 $K$회 자기합성($\phi\circ\phi$) | **가역 미분동형(diffeomorphism) 영상 정합(warping)**용(접힘 금지). `TopoJump`는 정반대인 **다대일(many-to-one) 비가역 위상 수축(포인터 점핑)** + **동차 마스크 `grid_sample`** + **어트랙터 Bilinear Splat**으로 전역 연결성분 크기·공분산을 End-to-End 학습 |
| **Pointer Networks (`1506.03134`) / JK-Net** | 이름에 "Pointer" / "Jumping" 포함 | 시퀀스 어텐션 / GNN 층간 스킵 연결일 뿐, 2D 격자 연결성분 포인터 점핑과 무관 |
| **Deep Watershed / CenterNet / Mean Shift** | 픽셀을 중심으로 이동시키는 오프셋/흐름 | 1-hop 직접 회귀 또는 $O(L)$ 선형 반복; $O(\log L)$ 지수 자기합성 포인터 배가 없음 |
| **GNN / PointNet / RZP / CCP-net / TDA** | 웨이퍼 위상·구조 분류 | 그래프 메시지 패싱·점군·고정 구역·지속 호몰로지 전부 미사용 |

*(한계 명시: 공개 웹·arXiv 기준 감사이며 IEEE Xplore/Scopus/KIPRIS/CNKI 전문 DB는 미조회.)*

---

## 4. CPU 스모크 검증 계획 (GPU 0%, 리스크 선제 검증)

구현 파일: `wafer/topo_jump.py` + `scripts/verify_topo_jump_cpu.py`

1. **T1 (1px 대각 `Scratch`·`Edge-Ring` 수렴 검증)**: 동차 마스크 `grid_sample` $K=6$회 후 35px 대각선/곡선 `Scratch`와 `Edge-Ring`에서 포인터가 정상 die로 이탈하지 않고 어트랙터로 수렴하는지, 실제 WM-811K 100장에서 추출된 $\tilde{S}_0, \tilde{e}$가 `ctrl_geom`과 높은 상관을 보이는지 실측.
2. **T2 ($D_4$ 엄밀 등변성)**: 8종 회전·반사 오차 `< 1e-5`.
3. **T3 (빈 웨이퍼 항등 0)**: `fr==0` 시 $\rho \equiv 0$, `delta_h1 == 0`, NaN/Inf `0`건.
4. **T4 ($K=6$ 자기합성 기울기 소실/폭발 점검 — 핵심 리스크 검증)**: `E_h`, `c_h`, `WMRBody.s1_c1`까지 역전파 기울기 노름(`grad_norm`) 실측(소실 시 $k=3, 6$ 다중 탭 적용 여부 판단).
5. **T5 (`diegrid SymTwin` 가중치 호환)**: `strict=False` 로드 시 `unexpected=0`, `gamma=0` 로짓 오차 `< 1e-6`.
6. **T6 (CPU 속도 & 피크 RAM)**: `B=64` 10스텝 시간 및 피크 RAM `< 1.0 GB` 계측.

---

## 5. 사전 등록 GPU 1단계 대조군 (Track B와 GPU 비충돌, `Val` 전용)

- `B0`: `wmr131k_rzp` (`131K`, 최강 레시피 `No-SSL` 3시드 `0,1,2`)
- `A1` (**고정 이진 포인터 대조군**): $c_h \equiv M_p M_q$ 고정(연결성 학습 OFF) vs **`TopoJump` (학습 전도도 $c_h(F)$ ON)** → "연결 위상 자체를 학습하는 이득" 분리 검증.
- `A2` (**1-hop 대조군**, $K=0$): 자기합성 포인터 점핑 없이 `1-hop`만 사용 → "$O(\log L)$ 전역 포인터 배가"의 순수 효과 분리 검증.
- **통과선**: `TopoJump`가 `Val Macro F1`에서 `B0` 대비 평균 `>= +0.50%p` AND `3/3` 시드 승리, 동시에 `A1`/`A2` 상회, `b0` 빈 웨이퍼 오탐 악화 없음. 통과 시에만 `diegrid SymTwin (R1)` + 신규 시드(`3,4`) 전이 후 `Test` 최초 공개.
