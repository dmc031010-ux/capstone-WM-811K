# Track A 최종 실증 기반 설계서: **`CQC-Layer`** *(Cubical-Strata Quotient Competition Layer)*

> **작성일**: 2026-12-31  
> **실증 근거**: [autopsy_boundary_5axis_results.json](autopsy_boundary_5axis_results.json) (비노출 학습 풀 `32,482`장 × 3시드, `Val`/`Test` 100% 미접촉)  
> - 가설 검증에서 탈락: `TopoSpan-ST` (`HardAUC 0.5681` < `ctrl_geom 0.6160`), `CC-DIAL` $\mathcal{A}$ (`ScFP -4.3` < `ctrl_geom -5.0`), `rim` 절단 (`+0.0010`)  
> - **실증 통과 3축** (통합 시 **`HardAUC 0.6595`**, **`AnyFP95 -22.7 (-10.5%)`**, **`ScFP -9.3 (-31.0%)`**):  
>   1. **`d1_thinness_core`**: 성분 내부 `2×2` 코어율 (`AnyFP95 -21.0`, `HardAUC 0.6338`)  
>   2. **`c_dom_spectrum`**: 성분 간 지배력 경쟁 `|C1|/(|C2|+1)`, `|C1|/total_fail` (`StandAUC 0.9733`, `ScFP -24.3%`)  
>   3. **`a_gap_bridge`**: 1-die 틈 봉합 병합 이득 (`AnyFP95 -18.7`, `ScFP -24.3%`)

---

## 1. 핵심 단일 원리: **입방층위 몫공간 경쟁 (Cubical-Strata Quotient Competition)**

웨이퍼 불량 격자 $M \in \{0,1\}^{48\times 48}$을 (1) **입방 복합체 1D 필라멘트 / 2D 코어 층위**로 분해하고, (2) CNN Stage-1 특징맵 `h1`이 학습한 **연속 양측도 $w_g(p)$**를 (3) **정확한 2단계 연결성분 몫 포함사상 $\pi: \Pi_0(M) \twoheadrightarrow \Pi_1(M)$** 위에서 집계한 뒤, (4) **동일 웨이퍼 내 모든 성분 간 경쟁 지배력 정규화(Within-Wafer Competitive Dominance Normalization)**를 거쳐 `WMRBody`에 영초기화 잔차로 리프팅한다.

### 1.1 정확한 수식 (4단계, 파라미터 `+3K`, 총 `~134K`)

`WMRBody` Stage-1 출력 $F = h_1 \in \mathbb{R}^{24\times 48\times 48}$, 불량 마스크 $M = \text{MaxPool}_{2\times 2}(\mathbb{I}[x > 0.75]) \in \{0,1\}^{48\times 48}$에 대해:

#### Step 1. 파라미터 없는 정확한 입방 1D-필라멘트 / 2D-코어 분해 + CNN 학습 양측도 (`+192` params)
- $2\times 2$ 블록이 모두 불량인 **2D 내부 코어**와 **순수 1D 필라멘트**로의 완전 직교 분해 ($M_{\text{core}} + M_{\text{fil}} \equiv M$, 엄밀 $D_4$-등변):
  $$M_{\text{core}}(p) = \mathbb{I}\big[p \text{가 } M=1\text{인 } 2\times 2 \text{ 정사각형에 포함}\big], \qquad M_{\text{fil}}(p) = M(p) - M_{\text{core}}(p).$$
- `h1`에서 $G=4$개 비음 die 측도 $w_g(p) = \text{softplus}(\text{Conv}_{1\times 1}(h_1)_g(p)) \ge 0$를 예측해 각 die의 학습 질량을 층위별로 분리한다:
  $$w^{\text{core}}_g(p) = M_{\text{core}}(p)\, w_g(p), \qquad w^{\text{fil}}_g(p) = M_{\text{fil}}(p)\, w_g(p).$$

#### Step 2. 2단계 정확 몫공간 포함사상 ($\pi: \Pi_0(M) \twoheadrightarrow \Pi_1(M)$)
- 순수 PyTorch Shiloach–Vishkin 포인터 점핑($O(\log HW)$, 나선·링 100% 정확)으로 두 동치분할을 계산한다:
  - $\Pi_0(M)$: 정확한 8-연결성분 $\{C_1, \dots, C_K\}$
  - $\Pi_1(M)$: 1-die 팽창(`3×3 max_pool`) 후 8-연결성분(1-die 틈 봉합)
- $\Pi_0$는 $\Pi_1$의 엄밀한 세분화(refinement)이므로 모든 성분 $C_k \in \Pi_0$는 유일한 부모 $P(k) \in \Pi_1$에 포함된다 ($C_k \subseteq C_{P(k)}$).
- 단일 벡터화 `scatter_add_`로 각 성분 $C_k$와 헤드 $g$의 층위별 질량 및 **1-die 틈 봉합 병합 이득**을 계산한다:
  $$m^{\text{fil}}_{k,g} = \sum_{p\in C_k} w^{\text{fil}}_g(p), \qquad m^{\text{core}}_{k,g} = \sum_{p\in C_k} w^{\text{core}}_g(p), \qquad m_{k,g} = m^{\text{fil}}_{k,g} + m^{\text{core}}_{k,g}$$
  $$\Delta^{\text{fil}}_{k,g} = M^{\text{fil}}_{P(k),g} - m^{\text{fil}}_{k,g}, \qquad \Delta^{\text{core}}_{k,g} = M^{\text{core}}_{P(k),g} - m^{\text{core}}_{k,g}.$$
  - 끊긴 1D `Scratch`: 높은 $m^{\text{fil}}$, 낮은 $m^{\text{core}}$, **높은 $\Delta^{\text{fil}}$** (1-die 너머 또 다른 1D 선과 병합).
  - 뭉친 `none` 잡음 병합: 높은 $m^{\text{core}}$ + 높은 $\Delta^{\text{core}}$.
- 동일 `scatter_add_` 패스에서 $2\times 2$ 닫힌 판별식으로 $O(2)$-불변 길쭉함 $e_{k,g} = \Delta_{\Sigma,k,g}/(\text{tr}(\Sigma_{k,g})+\varepsilon)$를 함께 추출한다.

#### Step 3. 동일 웨이퍼 내 성분 간 경쟁 지배력 정규화 (Within-Wafer Competitive Dominance)
각 성분 $C_k \in \Pi_0$가 **같은 웨이퍼의 다른 모든 성분 $\{C_{k'}\}_{k'\neq k}$과 경쟁**하여 자신의 상대 지배력을 계산한다 ($O(K)$ Top-2 연산으로 모든 $k$에 동시 계산):
- **웨이퍼 점유율**: $s_{k,g} = \dfrac{m_{k,g}}{\sum_{k'} m_{k',g} + \varepsilon} \in [0, 1]$ (**die 수·스케일 완전 불변**)
- **최강 경쟁자 대비 지배 마진 (`C1` vs `C2` 일반화)**:
  $$r_{k,g} = \log\!\frac{m_{k,g} + \varepsilon}{\max_{k'\neq k} m_{k',g} + \varepsilon}$$
  - 1등 성분은 $m_{(1)}/m_{(2)} > 0$, 나머지 성분은 $m_k/m_{(1)} \le 0$. `none`에 비슷한 크기 덩어리가 5개 있으면 1등도 $r_{(1)} \approx 0$으로 즉시 평탄화!
- **필라멘트 순도**: $\eta_{k,g} = \dfrac{m^{\text{fil}}_{k,g}}{m_{k,g} + \varepsilon} \in [0, 1]$ (**스케일 완전 불변**).

#### Step 4. 빈 웨이퍼 항등 0 보장 + 영초기화 잔차 주입 (`+3K` params)
성분별 7D 벡터 $\psi_{k,g} = \big[\log(1+m_{k,g}/\sqrt{N_V}),\; s_{k,g},\; r_{k,g},\; \eta_{k,g},\; \log(1+\Delta^{\text{fil}}_{k,g}/\sqrt{N_V}),\; \log(1+\Delta^{\text{core}}_{k,g}/\sqrt{N_V}),\; e_{k,g}\big]$를 소형 공유 MLP $\Phi(\psi_k)$와 활성 게이트 $a_k = 1 - \exp(-\bar{m}_k/\tau)$로 인코딩한다 (`fr==0`이면 $a_k\equiv 0$ → **항등 0**).
- **`CQC-Mid` (주력)**: `h1`의 각 불량 픽셀 $p$에 $a_{C(p)}\Phi(\psi_{C(p)})$를 `gamma=0` 잔차 리프팅 (`AvgPool` 전, `s2..s4 + RZP` 그대로 유지 + `diegrid SymTwin` 무손실 초기화).
- **`CQC-Late` (대조)**: 게이트 Max+Mean 집합 리드아웃을 `LayerNorm(z_rzp)` **뒤**에 `gamma=0` 잔차 주입.

---

## 2. Gate 1 선행연구 감사 (누적 22회 웹·arXiv 검색)

- **개별 선행연구와의 명확한 경계**:
  - 웨이퍼 전처리(팽창으로 틈 메우기, 최대/2번째 성분 필터링): 비미분 전처리·후처리 규칙.
  - 입방 지속 호몰로지(Cubical Persistent Homology / `Ko & Koo 2209.08945`): 등위집합 바코드 벡터화 → 별도 MLP.
  - 의료 영상 2번째 성분 억제 손실: 단일 장기 분할용 후처리/손실.
  - Superpixel Pooling / GNN / PointNet / RZP / CCP-net: 전부 미사용.
- **고유 결합 원리**: **"CNN 학습 양측도 $w_g(p)$로 입방 1D-필라멘트/2D-코어를 층위 분해하고, 정확한 2단계 몫 포함사상 $\Pi_0\twoheadrightarrow\Pi_1$의 층위별 병합 이득과 동일 웨이퍼 내 성분 간 Top-2 경쟁 지배력 정규화($r_{k,g}$)를 End-to-End로 CNN 특징맵에 리프팅하는 층"**은 웹·arXiv 감사에서 직접 중복 0건.
- *(한계 명시: 공개 웹·arXiv 중심 감사이며 IEEE Xplore/Scopus/KIPRIS/CNKI 미조회. 1단계 GPU 검증 시 **고정 이진 대조군(`w_g≡1`)·경쟁 마진 제거 대조군·코어 분해 제거 대조군**과 동일 파라미터로 비교해 각 부품의 실제 이득을 입증해야 함.)*

---

## 3. CPU 스모크 검증 계획 (GPU 0%, `wafer/cqc_layer.py` + `scripts/verify_cqc_cpu.py`)

1. **T1 (정확 2단계 CCL 동형성)**: 순수 PyTorch Shiloach–Vishkin $\Pi_0, \Pi_1$ vs `scipy.ndimage.label` — 빈 웨이퍼, 1px 대각 `Scratch`, 1-die 끊긴 `Scratch`, `Edge-Ring`, 길이 200+ 나선, 실제 WM-811K 100장 **100.00% 분할 일치**.
2. **T2 ($D_4$ 엄밀 등변/불변성)**: 8종 회전·반사 오차 `< 1e-5`.
3. **T3 (빈 웨이퍼 항등 0)**: `fr==0` 시 `delta_h1 == 0`, `z_cc == 0`, NaN/Inf `0`건.
4. **T4 (End-to-End 기울기 흐름)**: 혼합 배치(`B=8`) 역전파 시 `w_conv`, `mlp`, `gamma`, `WMRBody.s1_c1`까지 유한·비영 기울기 확인.
5. **T5 (`diegrid SymTwin` 체크포인트 호환 + CPU 속도/RAM)**: `strict=False` 로드 시 `unexpected=0`, `gamma=0` 로짓 오차 `< 1e-6`, `B=64` CPU 속도 및 피크 RAM `< 1.0 GB` 실측.
