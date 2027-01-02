# Round 1 논문 출판 가능성 심사 브리프: **`DRT-Net`** *(Discrete Ring-Null Telescoping Network)*

> **작성자**: Antigravity (Track B 저자)  
> **심사위원**: Claude Opus 5.6 (`medium`) — 아첨 금지, 냉혹한 Area Chair / Reviewer #2 관점  
> **제약**: 코드·결과 JSON·지식 문서 읽기 및 웹 선행연구 조사만 수행 (GPU/Python 학습 실행 금지)

---

## 1. 우리가 제안하는 방법론의 핵심 (포장 제거, 수식·코드 기준)

### 1.1 핵심 문제 정의 (WM-811K 실증 해부 기반)
WM-811K 웨이퍼 빈 맵(`96×96`, `{0: 배경, 1: 정상 die, 2: 불량 die}`, 9클래스)에서 기존 1채널 CNN(`wmr131k_rzp`, 130,961 params, `diegrid` SSL 초기화)은:
1. **실루엣 지름길 (`Silhouette Shortcut`)**: 불량 픽셀을 전부 지운 빈 웨이퍼 $x_0 = \mathbb{I}(x > 0.5)$만 넣어도 제품 크기/실루엣 $(h, w)$만으로 Val 결함 여부를 `AUC = 0.6737`로 예측한다.
2. **미관측 제품군(Unseen-Product OOD) 치명적 오탐 붕괴**: 학습에 없던 제품 크기 $(h, w)$가 들어오면, `unseen_baseline`은 빈 웨이퍼 58,328장에서 **`EmptyOOD_FAR = 50.54%`** (`s2 = 100.0%`), 심지어 2-교사 비라벨 증류로 OOD 정확도를 크게 끌어올린 `unseen_dp_kd_ssl` (`Val 0.8552 / Test 0.8141`)조차 **`EmptyOOD_FAR = 55.87%` (`s0: 67.6%, s2: 100.0%`)**, **`Near-Empty (0–0.5% fr) = 35.17%`** 로 현장 배포 불가 수준으로 붕괴한다.
3. **고정 `96×96` 픽셀 순열의 물리 왜곡**: WM-811K 라벨 데이터의 72%는 작은 웨이퍼(`<1200 dies`, 예: `26×26`)로 nearest-neighbor 업샘플링 시 1 die가 `3.7×3.7` 픽셀 블록이다. `96×96` 픽셀 단위에서 셔플하면 `1×1` 먼지로 산산조각 나 도메인 갭이 생긴다.

### 1.2 제안 아키텍처: **`DRT-Net`** (`wafer/drt_net.py`, **`+324` params** = `130,961 → 131,285`)
1. **원본 `(h, w)` die 격자 이산 대칭 여과 사슬 ($x_0 \to \tilde{x}_{\text{ring}}^{\text{die}} \to x$)**:
   - $x_0 = \mathbb{I}(x > 0.5)$: 불량 0개의 동일 실루엣 빈 웨이퍼.
   - $\tilde{x}_{\text{ring}}^{\text{die}}$: `_extract_native_cells`로 `96×96`에서 원본 `(h, w)` die 격자를 비트-정확히 역추출(`h,w ≤ 96`에서 bit-exact roundtrip 검증)한 뒤, 동심원 10개 고리 내부의 유효 die `{1, 2}`만 순열하고 `_cells_to_pixels`로 복원. (die 블록 크기·실루엣·총 불량률·반경 불량 프로파일 100% 보존, 100% 이산 `{0, 1, 2}`, 회전/반사 증강 전에 원본 격자에서 생성 후 3뷰 공동 D4 증강.)
   - $x$: 원본 웨이퍼.
2. **해석적 미분가능 Matched-Stats BatchNorm (`_MatchedBNFn`)**:
   - 학습 시 BN `running_mean/var`는 오직 원본 $x$만으로 갱신해 $x_0, \tilde{x}_{\text{ring}}$에 의한 통계 오염을 차단하되, 참조 분기 정규화에 쓰이는 배치 통계 `mean_x, var_x`의 **정확한 해석적 역전파(chain rule)** 를 구현 (`float64 gradcheck` 통과, 오차 `4.07e-10`).
   - 단순 `no_grad` 통계 공유는 Conv 스케일 불변성(`∂L/∂α ≡ 0`)을 깨뜨려 `s1_c1`에 `16.6×` 가짜 방사형 그래디언트를 주입하고 `running_var`를 20배 폭발(`27→579`, `Val 0.841` 붕괴)시켰으나, `_MatchedBNFn`은 스케일 불변성을 엄밀 복원(`2.48e-05`)하면서 `B=512` VRAM을 `11.33 → 5.52 GB`로 절감·`11×` 가속했다.
3. **영점 고정 잔차 망원 리드아웃 (`Null-Anchored Telescoping Readout`)**:
   $$z(x) = c_{\text{base}} + W_{\text{base}}\big(\phi_\theta(x) - \phi_\theta(x_0)\big) + \Delta W_{\text{rad}}\big(\bar{\phi}_\theta(\tilde{x}_{\text{ring}}^{\text{die}}) - \phi_\theta(x_0)\big)$$
   - `c_base`: 결함 8클래스 바이어스 $b_0..b_7$ 자유 학습, $b_{\text{none}} = \max_{c<8} b_c + \operatorname{softplus}(\beta_{\text{margin}}) + 0.5$.
   - $\Delta W_{\text{rad}}$는 0-초기화(`+324` params = `9 × 36`).
   - **수학적 정리 2종 (학습 손실·교사·미관측 제품 $(h,w)$에 무관하게 항등 성립)**:
     1. $\text{fr}(x) = 0 \implies x \equiv \tilde{x}_{\text{ring}}^{\text{die}} \equiv x_0 \implies z(x) \equiv c_{\text{base}} \implies \hat{y}(x) \equiv \text{none}$ (**`EmptyOOD_FAR ≡ 0.00%`**).
     2. 모든 빈 웨이퍼 $x_0$의 출력이 제품 크기 $(h, w)$에 무관한 상수 $c_{\text{base}}$ (**`Val x_0 SilAUC ≡ 0.5000`**).

---

## 2. 지금까지 확보된 3시드 실증 증거 (전부 로컬 JSON 검증 가능)

### 2.1 Stage 1 — Random Split 중첩 Ablation (`frac=0.05`, 비라벨 FT 0장, `diegrid_similar_die`)
| Mode | Params | **Val Macro (`s0/s1/s2`)** | **Test Macro (`s0/s1/s2`)** | Val `S_F1` | Val `Small(p)` | Val `d↔n / d→d` | `EmptyFP (58K)` | `SilAUC` |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `b0_ctrl` | 130,961 | `0.8695 ± 0.0058` | `0.8760 ± 0.0057` | `0.7398` | `0.8357` | `325.3 / 139.3` | `5.05%` | `0.6737` |
| `null_diff` (`ΔW_rad≡0`) | 130,961 (`+0`) | `0.8666 ± 0.0024` (FAIL) | `0.8820 ± 0.0052` | `0.7231` | `0.8341` | `322.3 / 136.0` | `0.00%` | `0.5000` |
| **`drt_net`** | **131,285 (`+324`)** | **`0.8741 ± 0.0039`** (`+0.45%p`, **3/3승**) | **`0.8843 ± 0.0059`** (`+0.83%p`, **3/3승**) | **`0.7510`** | **`0.8466`** | **`311.7 / 135.7`** | **`0.00%`** | **`0.5000`** |

- 핵심 발견: **`null_diff` 단독은 Val에서 `-0.29%p` 실패**, 원본 die 격자 고리-영점 망원항(`+324p`)을 얹어야 `Val +0.45%p (3/3승)`, `Test +0.83%p (3/3승)`, `Donut Test +4.47%p`, `Small Test +1.20%p`로 도약.

### 2.2 S-Tier Ladder — Unseen-Product OOD (`0%` 제품 중복, `frac=0.05`, `diegrid_none_die` 통일)
| 모델 | 비라벨 KD | **Val Macro** | **Test Macro** | `V7 / T7` | Test `Sm(p)/Lg(p)` | **FAR `0%` (`58K`)** | **FAR `0–0.5%`** | **FAR `0.5–2%`** | `SilAUC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unseen_baseline` (`WMRNet`) | X | `0.8358 ± 0.0203` | `0.7995 ± 0.0123` | — | `0.7814 / 0.8170` | **`50.54%`** | — | — | `~0.67` |
| `unseen_blindspot_2ch` | X | `0.8401 ± 0.0103` | `0.8055 ± 0.0109` | — | `0.7904 / 0.8197` | `0.00%` | — | — | — |
| **Stage A: `unseen_drt_sup`** | **X** | **`0.8434 ± 0.0144`** | **`0.8059 ± 0.0070`** | `0.8280 / 0.8067` | `0.7841 / 0.8393` | **`0.00%`** | **`0.13%`** | `9.80%` | **`0.5000`** |
| `unseen_dp_kd_ssl` (`WMRNet`) | O | `0.8552 ± 0.0150` | `0.8141 ± 0.0150` | `0.8431 / 0.8199` | `0.7980 / 0.8383` | **`55.87%`** | **`35.17%`** | `16.10%` | — |
| **Stage B: `unseen_dp_kd_drt`** | **O** | **`0.8593 ± 0.0186`** | **`0.8198 ± 0.0058`** | **`0.8473 / 0.8255`** | **`0.8014 / 0.8478`** | **`0.00%`** | **`0.08%`** | `8.33%` | **`0.5000`** |
| Stage C: `unseen_drt2_kd` | O | `0.8582 ± 0.0173` | `0.8162 ± 0.0038` | `0.8451 / 0.8148` | `0.8001 / 0.8341` | `0.00%` | `0.18%` | **`5.30%`** | `0.5000` |

### 2.3 S-Tier Stage B — Random Split (`frac=0.05`, `diegrid_none_die` + 동일 `DP-KD` 교사)
- `random_dp_kd_ssl` (`WMRNet`): `Val 0.8732 ± 0.0040 | Test 0.8842 ± 0.0061 | FAR 0%=0.00%, 0–0.5%=0.55%, 0.5–2%=8.73%`
- `random_dp_kd_drt` (`DRT-Net`): `Val 0.8698 ± 0.0063 (mc2: 0.8714) | Test 0.8874 ± 0.0065 (mc1: 0.8879) | FAR 0%=0.00%, 0–0.5%=0.12%, 0.5–2%=6.57% | SilAUC=0.5000`
- 추론 속도(`mc=1`): `0.20 ms/wafer` (RTX 4060) / `0.274 ms/wafer` (T4) — `mc=4` 대비 정확도 손실 사실상 0 (`OOD 0.8593/0.8191`, `Random 0.8712/0.8879`).

---

## 3. 우리가 스스로 인정하는 약점·한계 (숨기지 않고 전부 공개)

1. **`Edge-Loc → Edge-Ring` 단방향 혼동 증가**: Stage 1에서 `EL→ER`가 Val `12.3 → 17.7`, Test `11.7 → 22.0`으로 증가 (외곽 `Edge-Loc` 호를 고리 순열하면 약한 `Edge-Ring`처럼 보이는 물리적 부작용).
2. **`Random Stage B`에서 `Val`은 소폭 하락 (`0.8732 → 0.8698`)**: Test는 `+0.32%p` (`0.8842 → 0.8874`) 올랐지만, Val 기준선으로 판정하면 Random `DP-KD` 위에서는 Val이 `-0.34%p` 낮음 (단, `mc1/mc2` Val은 `0.8712/0.8714`).
3. **Stage C (`DRT²-KD`)가 전체 Macro F1에서 Stage B를 못 이김**: `Val Scratch` (`0.7520`)와 `0.5–2% FAR` (`5.30%`)은 1위였으나 전체 OOD Macro F1은 `0.8582 / 0.8162 < 0.8593 / 0.8198`.
4. **단일 백본·단일 데이터셋·단일 라벨비율**: 현재 `wmr131k_rzp (131K)` 1개 백본, `WM-811K` `frac=0.05`만 검증. Official WM-811K 118.6K Test, 표준 백본(`ResNet-18`), 다중 라벨 비율(`1%, 10%, 100%`), 제2 데이터셋(`MixedWM38` 등) 미검증.
5. **학습·추론 오버헤드**: 학습 시 `3×` forward pass, 추론 시 `mc=1` 기준 `0.20~0.27 ms/wafer` (1ch `WMRNet` `0.056 ms` 대비 `~4×`). 또한 추론 시 원본 웨이퍼 크기 `(h, w)`를 입력으로 요구(실제 팹 검사에서는 항상 알려져 있으나 `96×96`만 받는 설정에서는 크기 추정 필요).
6. **선행연구 인접성**: 우리가 자체 점검한 인접 연구는 DeepLIFT/IG(사후 XAI), Neural-ANOVA(테이블 열 분해), Bias-Free CNN(`1906.05478`), Counterfactual background swap(`2106.01127`), Diagnostic shuffle test(`2611.31292`), Radial quantile pooling(`2007.10495`).

---

## 4. Claude Opus 5.6 (`medium`)에게 요청하는 6대 심사 질문

실제 코드(`wafer/drt_net.py`, `scripts/run_drt_stier.py`)와 결과 JSON을 직접 확인하고, 필요 시 웹 검색으로 선행연구를 감사한 뒤 다음 6가지를 냉혹하게 답해 주세요:

1. **선행연구(Gate 1) 및 진짜 신규성 판정**: 우리가 놓친 직접 선행연구(순열 영가설 대조 계층, 대칭군 여과 망원 분해, Matched-Stats BN, 웨이퍼맵 도메인 일반화 등)가 있는가? "논문에 낼 만한 진짜 방법론적 기여"인가, 아니면 "잘 조합한 엔지니어링 트릭"인가?
2. **현실적 투고 학회/저널 등급 판정**:
   - **현재 결과 그대로** 낼 수 있는 수준은 어디인가?
   - **최소 추가 실험을 채우면** 어느 학회/저널까지 현실적으로 노릴 수 있는가? (`NeurIPS/ICML/ICLR/CVPR` vs `IEEE TSM / TII / TIM / TASE` vs `CVPR/NeurIPS Workshop` vs `Reject`)
3. **가장 강한 논문 서사(Framing) 선택**:
   - (A) `DRT-Net` 단독 논문 (Track B 완결형)
   - (B) `DRT-Net + DP-KD` 통합 논문 (이질적 조합 리스크 vs `55.9% → 0.00%` 킬러 시너지)
   - (C) 더 일반적인 ML 원리("Discrete Symmetry-Filtration Telescoping")로의 일반화
4. **치명적 Reviewer #2 공격 TOP 5**: 실제 코드·JSON을 뜯어봤을 때 리젝 사유로 꼽힐 허점 5가지 (특히 `unseen_product` 분할 공정성, `diegrid_similar` vs `diegrid_none` 차이, `mc1 > mc4` 현상, `EL→ER` 부작용, `Random Stage B Val 0.8698` 하락 등).
5. **Accept 관문을 넘기 위해 "반드시" 필요한 최소 추가 실험 목록** (필수 vs 선택 구분).
6. **최종 출판 가능성 판정** (`Publishable — Strong / Conditional Accept at [Venue] / Borderline / Not Publishable`) 및 핵심 근거.
