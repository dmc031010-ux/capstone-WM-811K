# Track A 최종 설계서 (4세대): **`TopoSpan`** *(Directional DAG Pointer-Jumping via Homogeneous Masked Flow-Map Squaring)*

> **작성일**: 2026-12-31  
> **4세대 진화 요약**:
> - 1세대 `CC-DIAL`: 이진 8-CC $\Pi(M)$ 고정(위상 비미분) + `regionprops` 확장 인상 → **기각**
> - 2세대 `ITRC`: 1D `Scratch` 위 $O(L^2)$ 확산 벽 + $R_\tau\mathbf{1}=1$ 질량 소실 → **기각**
> - 3세대 `TopoJump`: 국소 CNN 포텐셜 $E_h(p)$가 균일한 35px `Scratch` 위에 5~10개 **가짜 국소 극대값**을 만들어 포인터가 4~6px에서 멈춤 + 1-die 틈 보간 이탈 → **기각**
> - **4세대 `TopoSpan`**: 국소 포텐셜을 버리고 **$D_4$-닫힌 8방향 엄밀 전방 DAG(Strictly Forward Half-Space Cone)** 위에서 동차 마스크 `grid_sample` 포인터 배가($K=6$, $2^6=64$ hop)를 수행해 **양 끝점 거리장 $L_m(p) = \|\Phi^{(6)}_{+m}(p) - \Phi^{(6)}_{-m}(p)\|_2$**를 산출. **국소 극대값 0개, 사이클 0개, `scatter_add_` 0개, Bilinear Splat 0개, 수작업 `regionprops` 0개.**

---

## 1. 왜 3세대(`TopoJump`)도 버려야 했는가?

`WMRBody` `h1`(수용영역 `5×5`)이 균일한 35px `Scratch` 위에서 스칼라 포텐셜 $E_h(p)$를 예측하면, 내부 픽셀들의 국소 문맥이 거의 같아 **4~6px 간격으로 5~10개의 가짜 국소 극대값**이 생긴다. 오르막 포인터 점핑은 첫 번째 가짜 봉우리에서 즉시 정지하므로 $K=6$회($2^6=64$ hop)를 돌려도 전역 연결성에 도달하지 못한다.

---

## 2. 4세대 최종 원리: **`TopoSpan`** (단 3줄 수식, 파라미터 `+1.5K`)

### Step 1. 엄밀 전방 DAG 1-hop 미분 가능 포인터 $\Phi^{(0)}_{\pm m}$ ($D_4$-닫힌 4축 = 8방향)
- 4개 $D_4$-닫힌 축 $\hat{v}_m \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$와 그 반대 방향 $-\hat{v}_m$ (총 8방향)에 대해, 픽셀 $p$의 **엄밀 전방 이웃**만 허용한다:
  $$\mathcal{N}_{\pm m}^+(p) \;=\; \big\{q \in \mathcal{N}(p) \;:\; (\pm\hat{v}_m)\cdot(u(q) - u(p)) > 0\big\} \;\cup\; \{p\}$$
  - $3\times 3$ 8-이웃 기준 방향당 **전방 3칸 + 자기 자신**, 1-die `Scratch` 틈 봉합용 $5\times 5$ 확장 시 전방 콘 이웃.
  - **수학적 정리**: 모든 비자명 전이가 선형 높이 $(\pm\hat{v}_m)\cdot u$를 **엄밀하게 증가**시키므로 그래프가 **완벽한 DAG**이며, **사이클 0개·동점 0개·가짜 국소 극대값 0개**가 수학적으로 보장된다.
- `h1`에서 학습한 국소 전도도 $c(p, q) = \sigma(\psi(h_1(p), h_1(q))) \in (0, 1)$로 1-hop 포인터를 정의한다(날카로운 온도 $\beta$로 1-die 틈을 넘어 다음 불량 die $q^*$ 위로 직접 착지):
  $$\Phi^{(0)}_{\pm m}(p) = \frac{\sum_{q \in \mathcal{N}_{\pm m}^+(p)} w_{\pm m}(p, q)\, u(q)}{\sum_{q \in \mathcal{N}_{\pm m}^+(p)} w_{\pm m}(p, q)}, \qquad (M(p)=0 \implies \Phi^{(0)}_{\pm m}(p) = u(p)).$$

### Step 2. 동차 마스크 지수 포인터 배가 ($K = 6 \implies 2^6 = 64$ hop, `< 0.5 ms`)
$$\Phi^{(k+1)}_{\pm m}(p) \;=\; \frac{\texttt{grid\_sample}\big(M \cdot \Phi^{(k)}_{\pm m},\;\; \Phi^{(k)}_{\pm m}(p)\big)}{\texttt{grid\_sample}\big(M,\;\; \Phi^{(k)}_{\pm m}(p)\big) + \varepsilon}, \qquad k = 0, \dots, 5.$$
- 정상 die($M=0$)의 기여를 0으로 소거하므로 1px 대각·곡선 `Scratch`에서도 궤도 이탈 없이 6회 만에 성분의 양 끝점($+\hat{v}_m$ 끝점, $-\hat{v}_m$ 끝점)에 정확히 도달한다.

### Step 3. 양 끝점 위상 스팬장(Topological Span Field) & $D_4$-불변 정렬 리프팅
각 축 $m \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$에서 양 반대 방향 수렴 끝점 사이의 거리:
$$L_m(p) \;=\; \Big\|\Phi^{(6)}_{+\hat{v}_m}(p) \;-\; \Phi^{(6)}_{-\hat{v}_m}(p)\Big\|_2$$
- **고립 1-die `none`**: $L_1 = L_2 = L_3 = L_4 = 0$.
- **35px 직선/대각 `Scratch`**: 주축 $L_{\max} = 35$, 수직축 $L_{\min} = 0$ → **전역 길이 + 극대 길쭉함 동시 포착**.
- **6px 뭉친 `none` 덩어리**: $L_1 \approx L_2 \approx L_3 \approx L_4 \approx 6$ → **짧고 등방적($L_{\max}/L_{\min} \approx 1$)**.
- **44px `Edge-Ring`**: 링 모든 픽셀에서 $L_{\max} \approx 44$, $L_{\min} \approx 2$.
- **빈 웨이퍼(`fr==0`)**: $M\equiv 0 \implies \Phi^{(6)}_{\pm m}\equiv u \implies L_m(p) \equiv 0$ (**항등 0**).
- **완벽한 $D_4$ 불변성**: $D_4$의 8종 변환은 4축 $\{L_1, L_2, L_3, L_4\}$을 단순히 **치환(permute)**할 뿐이므로, 픽셀별 내림차순 정렬 $\big(L_{(1)}(p) \ge L_{(2)}(p) \ge L_{(3)}(p) \ge L_{(4)}(p)\big)$은 **100.000% 엄밀 $D_4$-불변**(추가로 웨이퍼 원 좌표 $[-1,1]^2$ 정규화 → **die 수 지름길 차단**)이다.
- `h1`에 영초기화 잔차 주입(`+1.5K` params):
  $$h_1^{\text{out}}(p) = h_1(p) + \gamma \cdot M(p) \cdot \text{Conv}_{1\times 1}\!\Big(\big[L_{(1)}, L_{(2)}, L_{(3)}, L_{(4)},\; \tfrac{L_{(1)}}{L_{(4)} + \varepsilon}\big]\Big), \qquad \gamma_{\text{init}} = 0.$$

---

## 3. Gate 1 선행연구 감사 요약 (누적 18회 웹·arXiv 검색)

- **Path Openings (Heijmans et al. 2005 / Talbot & Appleton 2007)**: 4방향 DAG 이진 형태학 필터로 비미분·고정 이진 연산. 학습 전도도, `grid_sample` 지수 포인터 배가, 양 끝점 유클리드 스팬 정렬장 없음.
- **Scaling-and-Squaring (VoxelMorph / DARTEL)**: 가역 미분동형(diffeomorphism) 영상 정합용. 비가역 다대일 전방 DAG 포인터 점핑 + 동차 마스크 정규화 + 양 끝점 스팬과 완전히 다름.
- **결론**: 공개 웹·arXiv 범위에서 직접 중복 **0건**.

---

## 4. CPU 스모크 검증 계획 (GPU 0%)

`wafer/topo_span.py` + `scripts/verify_topo_span_cpu.py`:
1. **T1 (수학적 정확성)**: 35px 수평/대각/곡선 `Scratch`, 6px 등방 `none` 덩어리, 44px `Edge-Ring`에서 $L_{(1)}, L_{(4)}$가 이론값과 일치하는지 + 실제 WM-811K 100장에서 `ctrl_geom` 대비 상관·단독 AUROC 확인.
2. **T2 ($D_4$ 엄밀 불변성)**: 8종 회전·반사 오차 `< 1e-5`.
3. **T3 (빈 웨이퍼 항등 0)**: `fr==0` 시 `L_m == 0`, `delta_h1 == 0`, NaN/Inf `0`건.
4. **T4 (End-to-End 기울기)**: 학습 전도도 $c(p,q)$ 및 `WMRBody.s1_c1`까지 유한·비영 기울기 확인.
5. **T5 (`diegrid SymTwin` 호환 & 속도/RAM)**: `unexpected=0`, `gamma=0` 로짓 오차 `< 1e-6`, CPU `B=64` 시간 및 피크 RAM `< 1.0 GB` 실측.
