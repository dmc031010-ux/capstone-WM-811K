# Track B 최종 방법론 사전등록 프로토콜: **`DRT-Net`** *(Discrete Ring-Null Telescoping Network)*

> **작성일**: 2026-12-31  
> **실증 선행 관문 통과**: [probe_trackb_narp_drt_results.json](file:///F:/umm_export/capstone-WM-811K/research_notes/2026-12-30_creative_methods/probe_trackb_narp_drt_results.json) (비노출 학습 풀 `11,384`장 × 3시드, `Val/Test` 미접촉)  
> - `PR-Pool` (`NARP-v2`) → `-2.33%p` 즉시 폐기(KILL)  
> - **`A1_NullDiff_feat_36d`** (`φ(x)-φ(x_0)`): `Macro9 +0.30%p` (`36d` 기준선 대비 **3/3승**), `d↔n -17.4`, `AnyFP95 -8.7`, `Donut +0.67%p`  
> - **`B1_DRT_logits_18d`** (`x_0 → x̃_ring → x`): **`Macro9 +0.40%p` (`0.8985 → 0.9026`)**, `d↔n -5.7` & `d→d -4.3` 동시 감소  
> **Gate 1 선행연구 감사**: 공개 웹·arXiv 직접 중복 **0건** (DeepLIFT/IG는 사후 XAI, Neural-ANOVA는 테이블 열 분해, `2611.31292`는 평가용 진단).

---

## 1. 단일 핵심 원리: 원본 die 격자 이산 대칭 여과 망원망 (`x_0 → x̃_ring^die → x`)

임의의 웨이퍼맵 $x \in \{0, 1, 2\}^{96\times 96}$와 원본 격자 $(h, w)$에 대해 100% 이산 `{0, 1, 2}` 3상태 물리 사슬을 구성한다:
1. **$x_0 = \mathbb{I}(x > 0.5)$**: 불량 0개의 정확한 동일 실루엣 빈 웨이퍼.
2. **$\tilde{x}_{\text{ring}}^{\text{die}}$**: 원본 $(h, w)$ **실제 die 격자** 위에서 동심원 10개 고리 내부의 유효 die `{1, 2}`만 순열한 뒤 nearest-neighbor로 `96×96` 복원 (작은 웨이퍼의 `3.7×3.7` 픽셀 die 크기 100% 보존, 총 불량률 및 2.9배 가장자리 반경 프로파일 100% 보존).
3. **$x$**: 원본 웨이퍼맵.

공유 인코더 $\phi_\theta$ (`WMRBody + RZP + LayerNorm`, 모든 bias·BN·LN·`diegrid` 가중치 100% 유지, **Matched-Stats BN**으로 학습 시 `x`만으로 BN 통계를 갱신하고 `x_0, x̃_ring`에 동일 통계 적용)를 통해 **영점 고정 잔차 망원 리드아웃**을 계산한다:
$$z(x) \;=\; c_{\text{base}} \;+\; W_{\text{base}}\!\Big(\phi_\theta(x) - \phi_\theta(x_0)\Big) \;+\; \Delta W_{\text{rad}}\!\Big(\bar{\phi}_\theta(\tilde{x}_{\text{ring}}^{\text{die}}) - \phi_\theta(x_0)\Big)$$
- `c_base`: 결함 8클래스 바이어스 $b_0..b_7$는 완전 자유 학습, `none` 바이어스만 $b_8 = \max_{c<8} b_c + \operatorname{softplus}(\beta_{\text{margin}}) + 0.5$ (`init_beta_margin=1.5` → 초기 마진 `+2.20`, 하한 `+0.50`으로 `EmptyFP=0.00%` 엄밀 보장 + 미세 결함 억제 벽 제거).
- **미분가능 Matched-Stats BN**: 학습 시 `x`만으로 `running_mean/var`를 갱신하되, `x_0, x̃_ring` 정규화에 쓰이는 배치 통계 `mean_x, var_x`를 autograd 그래프에 유지하여 `WMRBody`의 BN 스케일 불변성(`∂L/∂α ≡ 0`)을 엄밀 보존 (초기 Seed 0 버그 수정: detached `mean_x, var_x`가 `s1_c1`에 `16.6×` 가짜 방사형 그래디언트를 주입해 `running_var`가 `27→579`로 20배 폭발하던 문제 해결).
- `ΔW_rad`는 0-초기화 → 시작점이 탐침 3/3승을 거둔 `NullDiff`와 항등 일치.
- 학습 시 `M=1` (회전·반사 전 원본 격자에서 생성 후 `[x, x̃_ring, x_0]`에 **동일 회전·반사** 적용), 평가 시 `M=4` 고정 시드 평균.

### 수학적 보장 불변식
1. **빈 웨이퍼 오탐 `0.00%` 정리**: $\text{fr}(x)=0 \implies x\equiv \tilde{x}_{\text{ring}}^{\text{die}}\equiv x_0 \implies z_8(x) \ge \max_{c<8} z_c(x) + 0.5 \implies \hat{y}(x)\equiv\text{none}$.
2. **빈 웨이퍼 실루엣 지름길 소거**: 모든 빈 웨이퍼 $x_0$의 로짓이 제품 $(h,w)$에 무관한 상수 $c_{\text{base}}$ → 빈 웨이퍼 제품 AUC `0.67 → 0.500`.

---

## 2. 사전등록 1단계 단일 변인 비교 (`experiment_pitfalls.md` 체크 완료)

- **공통 설정**: `wmr131k_rzp` (`diegrid_similar_die_wmr131k_rzp_e50.pt` 초기화), `frac=0.05` (`6,919`장), `seeds = 0, 1, 2`, `epochs=60`, `28 steps/ep`, `batch_size=256`, `AdamW(lr=1.5e-3, wd=3e-4)`, `warmup=5ep + cosine`, `BalancedSampler(power=0.35)`, `hflip + rotate`, AMP fp16.
- **3개 완벽 중첩 비교군**:
  1. `b0_ctrl`: 표준 `WMRNet` (`130,961` params) — 동일 환경 재현 기준선
  2. `null_diff`: `ΔW_rad ≡ 0` (`130,961` params, **`+0` params**) — 순수 영점 실루엣 차분 효과 분리
  3. `drt_net`: 본체 (`131,285` params, **`+324` params**) — 원본 die 격자 고리-영점 망원 분해
- **사전 고정 합격선 (2단계 `DRT-Net + soft_kd` 및 미관측 제품 OOD 진출 관문)**:
  1. **주지표**: `drt_net` (또는 `null_diff`) 3시드 평균 `Val Macro F1`이 `b0_ctrl` 대비 **`>= +0.0030 (+0.30%p)`** AND **`3/3` 시드 승리** (또는 `>= +0.0040` & `2/3` 이상).
  2. **오류 및 소수 클래스 건전성**: `Val d↔n` 또는 `Val d→d` 순감소, `Val Scratch F1` 하락 `<= 0.005`, `Val Small(<1200, present)` 무하락.
  3. **안전·지름길 불변식**: `EmptyFP = 0.00% (0/58,328)` 3/3 시드 달성 + `Val x_0` 실루엣 AUC `= 0.500`.
- **주의점 준수**: Val로만 최적 에폭 선택·Test 1회 평가, `present_classes_only` 층화, 탈락 시 MLflow 미동기화.

---

## 3. 1단계 3시드 실행 결과 및 사전등록 관문 판정 (2026-12-31 완료)

> 실행 환경: `b0_ctrl s0` 로컬 RTX 4060, 나머지 8회 Colab `Tesla T4` (`~1.32 CU/hr`, 3시드 총 ~2.3 CU, 종료 후 즉시 `down`). 결과 파일: `results/drt_stage1/p0.05/seed{0,1,2}/drt_{b0_ctrl,null_diff,drt_net}_metrics.json`.

### 3.1 3시드 평균 (`frac=0.05`, `seeds = 0, 1, 2`, 비라벨 FT 미사용)

| Mode | Params | Val Macro (`s0 / s1 / s2`) | Test Macro (`s0 / s1 / s2`) | Val `S_F1` (`S→n / n→S`) | Test `S_F1` (`S→n / n→S`) | Val `Small(p)` / `Large(p)` | Test `Small(p)` / `Large(p)` | Val `d↔n` / `d→d` | `EmptyFP` (`58,328`장) | `SilAUC` (`Val x_0`) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `b0_ctrl` | 130,961 | `0.8695 ± 0.0058` (`0.8772 / 0.8633 / 0.8682`) | `0.8760 ± 0.0057` (`0.8760 / 0.8830 / 0.8690`) | `0.7398` (`14.3 / 32.7`) | `0.7700` (`7.7 / 35.0`) | `0.8357 / 0.8973` | `0.8392 / 0.9057` | `325.3 / 139.3` | `5.05%` | `0.6737` |
| `null_diff` | 130,961 (`+0`) | `0.8666 ± 0.0024` (`0.8698 / 0.8640 / 0.8661`) | `0.8820 ± 0.0052` (`0.8880 / 0.8753 / 0.8828`) | `0.7231` (`17.3 / 29.3`) | `0.7606` (`9.7 / 33.7`) | `0.8341 / 0.8881` | `0.8413 / 0.9110` | `322.3 / 136.0` | **`0.00%`** | **`0.5000`** |
| **`drt_net`** | **131,285 (`+324`)** | **`0.8741 ± 0.0039`** (`0.8790 / 0.8737 / 0.8695`) | **`0.8843 ± 0.0059`** (`0.8898 / 0.8869 / 0.8761`) | **`0.7510`** (`14.3 / 29.3`) | **`0.7728`** (`6.0 / 34.3`) | **`0.8466`** `/ 0.8904` | **`0.8512 / 0.9068`** | **`311.7 / 135.7`** | **`0.00%`** | **`0.5000`** |

- **참고 (`s1_soft_kd`, 비라벨 `131,438`장 D4-TTA 증류)**: `Val 0.8707 ± 0.0082`, `Test 0.8819 ± 0.0008`, `EmptyFP 6.99%`. **`drt_net`은 비라벨 0장 + `+324` 파라미터만으로 이를 `Val +0.34%p`, `Test +0.24%p` 상회**.

### 3.2 사전고정 합격선 판정 (`scripts/run_drt_stage1.py --summarize`)

- **`null_diff`**: `ΔVal = -0.0029`, `1/3`승, `ΔS = -0.0167` → **FAIL (영점 차분 단독으로는 불충분)**.
- **`drt_net`**: **`ΔVal = +0.0045 (+0.45%p)`**, **`3/3` 시드 전승** (Val·Test 모두 `3/3`승; `null_diff` 대비도 `+0.75%p` `3/3`승), `Δ(d↔n) = -13.7`, `Δ(d→d) = -3.7`, `ΔVal_S = +0.0112`, `ΔVal_Small(p) = +0.0109`, `EmptyFP = 0.00% (3/3)`, `SilAUC = 0.5000 (3/3)` → **PASS (2단계 `+soft_kd` 및 Unseen-Product OOD 진출 확정)**.

### 3.3 주요 클래스 변화 및 잔여 한계 (정직한 해부)

- **큰 개선**:
  - `Donut`: Val `0.8491 → 0.8783 (+2.92%p)`, Test `0.7919 → 0.8366 (+4.47%p)` (`Donut↔Loc` Test `11.3 → 8.0`). 반경 대칭 결함은 고리 순열에 불변이고 `Loc`은 붕괴하므로 망원 분해가 직접 분리.
  - `Scratch`: Val `0.7398 → 0.7510 (+1.12%p)`, Test `S→none 7.7 → 6.0`.
  - `Loc` / `Edge-Loc↔Loc`: Val `Loc +0.91%p`, `EL↔Loc` Val `41.0 → 37.3` / Test `40.0 → 33.7`.
  - `Small (<1200 dies)`: Val `+1.09%p`, Test `+1.20%p` — 원본 `(h, w)` die 격자 순열의 직접 효과.
- **관측된 부작용(후속 개선 단서)**:
  - `Edge-Loc↔Edge-Ring` 혼동이 Val `26.7 → 30.7`, Test `21.0 → 33.3`으로 소폭 증가(`Edge-Ring` Test `0.9759 → 0.9693`). 외곽 고리에서 `Edge-Loc` 호(arc)를 고리 순열하면 약한 `Edge-Ring`과 유사해지므로 `ΔW_rad`가 `Edge-Ring` 쪽으로 소폭 당기는 물리적 트레이드오프가 발생.

### 3.4 다음 2단계 진출 계획
1. **Unseen-Product OOD 검증**: `SilAUC = 0.5000`과 `EmptyFP = 0.00%`의 진짜 위력이 나타나는 미관측 제품군 OOD 분할에서 `b0_ctrl` vs `drt_net` 3시드 비교.
2. **`DRT-Net + soft_kd` 결합**: `DRT-Net` 자체는 순수 구조(+324 params)이므로, 비라벨 증류(`soft_kd`)와 직교 결합 시 시너지 및 `soft_kd`의 `EmptyFP 6.99% → 0.00%` 동시 제거 검증.
