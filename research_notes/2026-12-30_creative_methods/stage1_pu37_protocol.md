# Track B: #37 (`none` vs 비라벨 밀도비 PU 학습) 1단계 반증 시험 사전등록 프로토콜

> **작성일**: 2026-12-30  
> **근거**: [FINAL_CONSENSUS.md](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/debate_opus56/FINAL_CONSENSUS.md), [wafer_map_data.md](file:///F:/umm_export/capstone-WM-811K/.agents/skills/wafer-map-knowledge/references/wafer_map_data.md), [experiment_pitfalls.md](file:///F:/umm_export/capstone-WM-811K/.agents/skills/wafer-map-knowledge/references/experiment_pitfalls.md)  
> **상태**: 실행 전 사전등록 완료 (Val/Test 결과 미관측 상태에서 합격선 고정)

---

## 1. 가설 및 방법론 수식 (단일 변인)

- **목표 오류축**: 현재 최강 모델(`wmr131k_rzp` + `diegrid SymTwin`, Val Macro F1 `0.8703`, Test `0.8772`) 남은 오류의 **71%**를 차지하는 `none ↔ 결함` 경계 전체(`Edge-Loc`, `Loc`, `Center`, `Scratch`).
- **핵심 원리 (Structural Mixture-PU Density-Ratio Loss)**:
  - 공변량 매칭된 비라벨 분포가 $p_U(x) = (1 - \pi)\,p_{\text{none}}(x) + \pi\,p_{\text{def}}(x)$ 일 때, 이진 분류(`s=0: none_lab`, `s=1: U_matched`, 배치 비율 1:1)의 베이즈 최적 로그오즈는
    $$g^*(x) = \log \frac{p_U(x)}{p_{\text{none}}(x)} = \log\!\left((1 - \pi) + \pi\,\frac{p_{\text{def}}(x)}{p_{\text{none}}(x)}\right)$$
    이며, 결함-대-none 우도비 $\Lambda(x) = p_{\text{def}}(x)/p_{\text{none}}(x)$ 에 대해 단조 증가한다 (Blanchard et al., JMLR 2010).
  - 9-클래스 모델 `wmr131k_rzp` 로짓 $z(x) \in \mathbb{R}^9$ (인덱스 `8 = none`)의 내재 결함-대-none 로그오즈
    $$h(x) = \operatorname{LogSumExp}_{c=0}^{7}(z_c(x)) - z_8(x)$$
    를 직접 연결한다:
    $$g_\theta(x) = \operatorname{LogAddExp}\!\big(\log(1 - \hat{\pi}),\; \log(\hat{\pi}) + h_\theta(x) + b\big)$$
  - **설계 이점**:
    1. **라벨 누수 0**: $\hat{\pi}$ 는 오직 5% 라벨 데이터(`lab`)의 매칭 제품별 결함 비율로만 추정 (시드 0/1/2 추정치 `0.0585 / 0.0592 / 0.0572`, 비라벨 라벨 미접근).
    2. **`none_lab` 암기 하한 보호**: $g_\theta(x) \ge \log(1 - \hat{\pi})$ 로 하한이 고정되어, 이미 확실한 `none`에는 기울기가 0으로 수렴하고 `none ↔ 결함` 경계 사례에만 기울기가 집중된다.
    3. **의사라벨 없음 / `none` 무작위 가정 없음 / 추론 파라미터 증가 0**: 학습 종료 후 스칼라 $b$ 는 버리고 기존 `wmr131k_rzp` (`130,961` params, 1x 단일 순전파) 그대로 평가한다.

---

## 2. 필수 4대 조건 준수 설계

### 조건 (1): 1단계 탈락 전용 관문 (가장 유리한 조건) + 3시드 프로토콜
- **데이터 분할**: `WM811K(size=96, split_seed=0)` → Train `138,359`, Val `17,295`, Test `17,296`.
- **시드**: `seed ∈ {0, 1, 2}`, `frac = 0.05` (`lab = 6,919`장: `none 5,897` + 결함 `1,022`).
- **비라벨 풀 (`u_stage1`)**: `train \ lab` **131,440장**의 라벨을 완전히 숨겨 비라벨로 사용 (`ds.labels[u_stage1]`는 학습·샘플링·가중치·$\hat{\pi}$ 추정 어디에서도 참조 금지).
- **평가 규칙**: `Val Macro F1`로만 최적 에폭 선택 및 통과 판정. `Test`는 최종 체크포인트 1회 평가만 수행.

### 조건 (2): 제품 크기 맞춤 + 빈 웨이퍼 제외(기본) vs 불량률 매칭(분리 비교)
- **빈 웨이퍼 제외**: `none_lab` 및 `u_stage1` 양쪽에서 `fr <= 0.5%` 제외 (`fr`은 `96×96` 유효 die 대비 불량 die 비율).
- **기본 조건 (`pu_prod`)**: 원본 `(h, w, dies)` 완전 일치 제품 키 기준, 공통 제품 집합 $K = \text{supp}(\text{none\_lab}) \cap \text{supp}(u_1)$ 에서
  $$w_U(i) \propto \frac{c_{\text{none}}(\text{prod}(i))}{c_U(\text{prod}(i))}$$
  로 가중 샘플링하여 $\max_{k \in K}|P_{\text{none}}(k) - P_{w_U}(k)| < 10^{-11}$ (제품 지름길 AUC = 0.500 보장).
  *(사전 데이터 점검: 160개 공통 제품, `u_stage1` 118,905장 활용, ESS 113,206.)*
- **분리 비교 조건 (`pu_prod_fr`)**: `(h, w, dies, fr_bin)` 공동 셀 매칭 (`fr_bins = [0.005, 0.03, 0.06, 0.10, 0.16, 0.25, 0.45, 1.01]`). 불량률 매칭이 `Center/Donut/Edge-Loc` 신호를 지워 전체 성능을 떨어뜨리는지, 혹은 `Scratch` 정밀도에 유리한지 분리 검증.

### 조건 (3): 공정 비교 대상 (동일 초기화 + 동일 비라벨 + 총 학습량 일치)
- **공통 초기화**: 시드별 최강 사전학습 인코더 `diegrid_similar_die_wmr131k_rzp_e50.pt` (`missing=['fc.weight', 'fc.bias']`, `unexpected=[]`).
- **공통 레시피**: `wmr131k_rzp` (`130,961` params), `epochs=60`, `AdamW(lr=1.5e-3, wd=3e-4)`, `warmup=5ep + cosine`, `BalancedSampler(power=0.35)`, `hflip + rotate`, AMP fp16.
- **총 학습량 완전 일치**: 4개 비교군 모두 에폭당 `14,336` wafer forward/backward passes (총 `860,160` passes / 60ep):

| 비교군 | 역할 | 스텝 구성 (에폭당) | 비라벨 사용 |
| :--- | :--- | :--- | :--- |
| `sup_matched` | 총 학습량 일치 지도 기준선 | `56 steps × 256 lab` | 없음 |
| `soft_kd` | 동일 비라벨 자기증류 경쟁선 | `28 steps × (256 lab + 256 u1[fr>0.5%])` | `u_stage1` (`D4-TTA` 교사=`wmr131k_rzp_diegrid_best.pt`, `T=2.0`, `pow=0.35`) |
| `pu_prod` | **#37 기본 후보** (제품 매칭) | `28 steps × (256 lab + 128 none + 128 u1_prod)` | `u_stage1` (제품 매칭 + `fr>0.5%`, `lam_pu=1.0`, 10ep 선형 램프업) |
| `pu_prod_fr` | **#37 분리 비교** (제품+FR 매칭) | `28 steps × (256 lab + 128 none + 128 u1_prod_fr)` | `u_stage1` (제품+FR 매칭 + `fr>0.5%`, `lam_pu=1.0`, 10ep 선형 램프업) |

*(참고 기준선: 기존 28 steps/ep `wmr131k_rzp_diegrid` 3시드 평균 Val `0.8703 ± 0.0081`, Test `0.8772 ± 0.0045`.)*

### 조건 (4): 사전 고정 합격선 (2단계 `638K` 진출 관문) & 주의점 체크리스트
**1단계 통과 조건 (`pu_prod` 기준, 모두 충족해야 2단계 `638K` 진출; 미달 시 즉시 폐기)**:
1. **주지표 우위**: `pu_prod`의 3시드 평균 `Val Macro F1`이 `max(mean(sup_matched), mean(soft_kd))` 대비 **`+0.0030` (`+0.30%p`) 이상** 상승.
2. **시드 일관성**: `pu_prod`가 `sup_matched`를 **3/3 시드** 모두 이기고, `soft_kd`를 **최소 2/3 시드** 이상 이길 것.
3. **경계·소수 클래스 건전성**:
   - `Val none↔결함 총 오류(defect→none + none→defect)` 3시드 평균이 `sup_matched` 대비 순감소할 것.
   - `Val Scratch F1` 3시드 평균이 `sup_matched` 대비 `-0.005` 이상 악화되지 않을 것.
   - `Small (<1200 dies)` `Val Macro F1 (present classes)`가 `sup_matched` 대비 악화되지 않을 것.
4. **안전 진단 기록**: `ds.unlabeled` 내 빈 웨이퍼(`fr == 0`, 58,327장)에 대한 결함 오탐률을 전 모델에서 기록·비교.

**`experiment_pitfalls.md` 적용 점검**:
- 시드 1개 판정 금지(3시드) / 약한 기준선 금지(`diegrid` 최강 레시피) / 총 학습량 일치(`860,160` passes) / 경쟁선 정당한 설정(`soft_kd` D4-TTA+pow=0.35) / Val만 선택·Test 1회 / 층화 시 없는 클래스 제외(`present_only` 병행) / 빈 웨이퍼 오탐 별도 측정 / 제품 지름길 `0.500` 강제 제거 / CPU 스모크 테스트 + Launch Check 준수.

---

## 3. 1단계 실행 결과 및 최종 판정 (**DISCARD**)

> **실행 완료**: 2026-12-31 01:20 (`1h 05m`, RTX 4060 단독 실행, `results/stage1_pu37/p0.05/seed{0,1,2}`)

### 3-1. 3시드 평균 비교표

| 비교군 | Val Macro F1 | Test Macro F1 | Val S_F1 | Test S_F1 | Val `d↔n` 총오류 | Val Small(p) | EmptyFP (`fr==0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *(참고: 기존 28step `diegrid`)* | *0.8703 ± 0.0081* | *0.8772 ± 0.0045* | *0.7406* | *0.7688* | *321* | — | *1.97%* |
| `sup_matched` (`56×256 lab`) | 0.8646 ± 0.0065 | 0.8766 ± 0.0010 | 0.7257 | 0.7647 | 317.3 | 0.8307 | 7.81% |
| **`soft_kd`** (동일 비라벨 D4-TTA) | **0.8707 ± 0.0082** | **0.8819 ± 0.0008** | **0.7492** | **0.7775** | **301.3** | 0.8403 | 6.99% |
| `pu_prod` (**#37 기본: 제품 매칭**) | 0.8682 ± 0.0075 | 0.8803 ± 0.0034 | 0.7413 | 0.7719 | 326.7 | **0.8406** | **3.94%** |
| `pu_prod_fr` (#37 분리: 제품+FR) | 0.8668 ± 0.0061 | 0.8816 ± 0.0034 | 0.7338 | 0.7440 | 310.3 | 0.8344 | 31.00% |

### 3-2. 사전 고정 합격선 판정 (`pu_prod` 기준)
- `val_macro_gain >= +0.0030` vs `max(sup_matched, soft_kd)`: **`-0.0025`** → **FAIL**
- `wins_vs_sup_3of3`: **3/3승** (`0.8728>0.8708`, `0.8577>0.8557`, `0.8741>0.8673`) → PASS
- `wins_vs_kd_>=2of3`: **0/3승** (`0.8728<0.8777`, `0.8577<0.8592`, `0.8741<0.8751`) → **FAIL**
- `none_defect_err_reduced` vs `sup_matched`: **`+9.3`** (`326.7` vs `317.3`) → **FAIL**
- `scratch_f1_no_regress` vs `sup_matched`: `+0.0156` → PASS
- `small_val_no_regress` vs `sup_matched`: `+0.0099` → PASS

### 3-3. 최종 판정 및 원인 해석
- **판정**: **`FAIL → #37 즉시 폐기 (DISCARD)`**. 가장 유리한 1단계(동일 분포 131,440장)에서조차 같은 비라벨을 쓴 `soft_kd`에 **0/3 패배(`-0.25%p`)**하고 기존 28step `diegrid`(`0.8703`)도 넘지 못했으므로, 2단계(`638K`) 검증 없이 종결한다.
- **원인 분석**:
  1. **후반 에폭 `none_lab` 과적합에 따른 `n→d` 드리프트**: `pu_prod`의 최적 에폭이 3시드 모두 초반(`ep=15, 24, 16`)에 조기 종료되었다. 후반 에폭(`ep=30~60`)에 지도학습이 5% `none_lab`을 암기하면서, 비라벨 속 미관측 `none`이 `none_lab`보다 상대적으로 결함 쪽으로 밀려 `n→d` 오탐이 급증(`130→227`)했다.
  2. **불량률 매칭(`pu_prod_fr`)의 예측된 한계 확인**: `pu_prod_fr`는 `pu_prod`보다 Val Macro가 더 낮았고(`0.8668` vs `0.8682`), Test `Scratch F1`도 하락(`0.7440`), `seed2`에서 빈 웨이퍼 오탐이 `86.99%`로 폭증했다.
  3. **결론**: 결함 라벨 1,022장이 이미 주어진 상황에서는 이진 밀도비(`none` vs `U`)보다 9-클래스 전체 분포를 활용하는 `soft_kd`(Val `0.8707`, Test `0.8819`, `d↔n=301.3`)가 구조적으로 우월하다.

