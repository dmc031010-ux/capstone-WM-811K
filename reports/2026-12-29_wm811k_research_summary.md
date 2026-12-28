# WM-811K 신규 방법론 탐색·토론·실증 전체 요약

> **기준 조건**: WM-811K 9클래스(`96×96`), 고정 **5% 라벨(`6,919`장)**, 기본 **3시드(`0, 1, 2`)**, **단일 모델 원칙(앙상블·다중 교사 증류 제외)**.  
> **주요 결론**: 3단계 토론(Active Learning / SSL / 단일 모델 야생 탐색)과 CPU·GPU 대리 검증 결과, **선행연구 관문(Gate 1)과 실증 관문(Gate 2)을 동시에 통과한 단독 신규 방법론은 찾지 못했습니다.** 반면 **실모델 기준선, 데이터 병목(빈 웨이퍼 분포 이동·라벨 충돌·`none` 공간 구조), 빈 웨이퍼 붕괴 현상 및 이를 Macro 손실 없이 막는 조건(`monolab`/`mono_no0`)**에 대한 견고한 실증 근거를 확보했습니다.

---

## 1. 현재 최고 단일 모델 기준선 및 오차 구조

### 1.1 스케일별 5% 강한 레시피 기준선 (`seeds 0, 1, 2`, Val / Test Macro F1)
- **`0.13M wmr131k_rzp`**
  - No-SSL (`R0`): Val `0.8573` / Test `0.8708` (`Test S=0.733`)
  - SymTwin: Val `0.8612` / Test `0.8714` (`Test S=0.745`)
  - **diegrid SymTwin (`R1`, 현재 최고 단일 모델)**: **Val `0.8702` / Test `0.8772`** (`Val S=0.7406` / `Test S=0.7688`, `R0` 대비 Val·Test 모두 `3/3` 승)
  - pixel-grid SymTwin: Val `0.8604` / Test `0.8723`
- **`2.8M resnet18_l3`**: No-SSL `0.8391 / 0.8488` (`S=0.654`), ImageNet `0.8523 / 0.8652` (`S=0.731`), SimCLR `0.8399 / 0.8507` (`S=0.647`), SymTwin `0.8547 / 0.8720` (`S=0.730`)
- **`11.2M resnet18`**: No-SSL `0.8375 / 0.8505` (`S=0.661`), ImageNet `0.8541 / 0.8616` (`S=0.727`), SimCLR `0.8360 / 0.8448` (`S=0.634`), K4 `0.8539 / 0.8532` (`S=0.692`), SymTwin `0.8571 / 0.8682` (`S=0.728`)

*(참고: `R1` 자체는 단독 신규 방법론으로서는 `SPD`/`HLGFA`/`CenSynCMB`와 겹침.)*

### 1.2 실제 남은 오차 해부 (`R0` vs `R1`, Val 3시드 평균)

| 클래스 (Val N) | R0 → R1 F1 | R1 주요 FN | R1 주요 FP |
|---|---:|---|---|
| **Scratch (119)** | `0.697 → 0.741` (`+4.4pp`) | `15.0→none`, `5.0→Loc` | **`31.7←none`** (R0 `42.7`), `11.0←Loc` (R0 `14.3`) |
| **Loc (359)** | `0.746 → 0.757` (`+1.1pp`) | `50.3→none`, `20.7→Edge-Loc`, `11.0→Scratch` | **`35.7←none`** (R0 `49.7`), `13.3←Edge-Loc`, `11.0←Center` |
| **Edge-Loc (519)** | `0.818 → 0.818` (`+0.0pp`) | `61.3→none`, `19.3→Loc`, `17.0→Edge-Ring` | **`46.7←none`** (R0 `66.3`), `20.7←Loc` |
| **Donut (56)** | `0.840 → 0.840` | `5.0~7.3→Loc` | `3.3~4.0←Loc` |
| **Center (429)** | `0.905 → 0.915` | `23.7→none`, `7.7→Loc` | `26.3←none` |
| **none (14,743)** | `0.988 → 0.989` | 결함 오탐 총 `~114`건 | 결함 미탐 총 `~135`건 |

- **1위 오차축**: `none ↔ {Edge-Loc, Loc, Scratch, Center}`. `R1`의 Scratch `+4.4pp` 이득은 대부분 **`none→Scratch` FP 감소(`42.7→31.7`)**에서 발생.
- **2위 오차축**: `Loc ↔ {Edge-Loc, Scratch, Center, Donut}`.

---

## 2. 데이터·현상 수준 핵심 발견 (논문 자산)

1. **비라벨 638K 분포 이동(빈 웨이퍼 급증)**
   - 비라벨 `638,507`장 중 **`20.1%` (`128,246`장)가 `fail_ratio <= 0.005`** (`58,328`장은 `fr == 0`). 반면 라벨 학습셋 `138K`에는 `fr == 0`이 `0`장.
2. **소량 라벨 모델의 빈 웨이퍼 붕괴 & D4 일관성 필터 실패**
   - 저장된 5% 모델 **42개 중 9개**가 결함 0개 빈 웨이퍼의 절반 이상을 결함으로 환각(`rzp` No-SSL은 `3/6` 붕괴; 사전학습 없는 `resnet18`은 `0/3`).
   - `D4` 8/8 회전 일관성은 이를 걸러내지 못함(예: 시드 1 `rzp`에서 `fr<=0.02` 웨이퍼 `4,366`장 중 `1,899`장이 D4-일관 `Scratch`로 통과).
3. **`none`의 강한 공간 구조 (합성 귀무 가설 붕괴 이유)**
   - 반경 12고리 불량 수를 고정해 섞은 쌍둥이와 비교해도 실제 `none`은 **AUC `0.78`**(24고리: `0.69`)로 구별됨. 따라서 *"구조 있음 = 결함, 무작위 = none"* 가정에 기댄 비라벨 손실은 `none`을 결함으로 밀어 실패.
4. **동일 웨이퍼맵 라벨 충돌**
   - 학습 분할 내 완전히 동일한 웨이퍼맵 묶음 중 결함 라벨이 포함된 `66`개 가운데 **`8개(12%)`**가 서로 다른 라벨을 가지며, 그중 **`7개`가 `none`과의 충돌**([wild_r3_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/wild_r3_claude.md)).
5. **시드/초기값 잡음의 크기**
   - 작은 CNN 대리 실험에서 같은 라벨 시드 0에서도 초기값만 바꾸면 기준선이 `0.789 → 0.805` (`1.6pp`) 변동. **`0.5~1.0pp` 수준의 3시드 단발 승리는 우연일 위험이 매우 큼.**

---

## 3. 기각·철회된 후보 전체 목록

### 3.1 이전 트랙 / GPU 검증 후 기각
| 후보 | 판정 근거 |
|---|---|
| `DualMetric-WNet` (`B2_nearest`) | `5%` 시드 `0,1,2`에서 `0.8549 / 0.8653` vs `B0 0.8573 / 0.8708` (기각) |
| `grid_shift_ft` (`shift`/`nearest`/`count`/`native`) | `0.8340~0.8426 / 0.8398~0.8562`로 `B0` 대비 `-1.5 ~ -3.1pp` (기각) |
| `3-Teacher Distillation` (`K0`/`K1`) | 사용자 원칙 위배(**앙상블 제외**) |

### 3.2 토론 Round 1~3 (AL · SSL · 야생 단일 모델) 기각 요약
| 라운드 | 후보 | 주요 기각 사유 (Gate 1 선행연구 / Gate 2 실증) |
|---|---|---|
| AL R1~R3 | `A1 BoolMixIT` | `Source Identification (MedIA 2023)`·`CLLD (ITC 2023)` 중복, die 출처 AUC `0.578` |
| AL R1~R3 | `A3 LotContext` / `C2 Lot prior` | `Awais et al. (JIM 2026)` 중복, 이웃 prior 변화 `+0.3 / 0.0 / -0.9pp` |
| AL R1~R3 | `M1 NullGate-SSL` | `DeYO (ICLR 2024)` PLPD와 수식 중복, 오라클 의사라벨 재학습 상한 `+0.2pp` |
| AL R1~R3 | `M2 NullSpec-AL` | 고정 5% 분할 비적용; 5% 선택 시 반경 k-center 대비 차이 `+0.9pp`로 축소 ([claude_r3.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_r3.md)) |
| Wild R1~R2 | `W1 Reynolds-Residual` | `h(X)≡0` 가정이 거짓(섞은 `none` 잔차 `1.9~2.5`) |
| Wild R1~R2 | `W2 Real-Defect Transplantation` | 미국 특허 **`US10657638B2`** 청구항과 핵심 절차 중복 |
| Wild R1~R2 | `W3 Percolation` / `C2 Yield Field` / `C3 OR-Homomorphism` | `SSDU`/`Noise2Self`/`MAE` 중복, `Scratch` 신호 미약, 대수 가정이 `Random`/`Center`/`Donut`에서 붕괴 |
| Wild R1~R2 | `C1 Fiber-Twin` (`t_none≡0`) | **SGAN (Salimans et al., NeurIPS 2016)** 중복; 실제 `none` AUC `0.78`로 `34~62%`가 결함행; CPU MLP `.719~.723` < 라벨만 `.733` ([wild_r2_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/wild_r2_claude.md)) |
| Wild R3 | **`R3-A D4-ORD`** | CPU `+0.33pp(2/3)`, CUDA `+0.13pp(1/3)` 잡음; 비등변 CNN에서 빈 웨이퍼 비대칭 에너지 `5~19%` 잔존; 원격탐사 `D4` 직교 분해 선행연구 존재 |
| Wild R3 | **`R3-B ZD-Gauge`** | **`b0`(결함 0개 오탐) = `100 / 100 / 0%` (평균 `66.7%`)**, **`b1` = `38.3 / 26.3 / 18.0%` (평균 `27.6%`)**; `DeepLIFT` 계열과 중복 |
| Wild R3 | **`R3-C Disjoint-Thinning`** | CPU 3시드 평균 **`0.7879`** (`base` 대비 `-1.37pp`, `D4ssl 0.8066` 대비 `-1.87pp`); 절반 솎기 시 `Scratch` `76~86%`가 `none`화; `PITS` 중복 |
| Wild R3 | **`mt` (`mono + type`)** | `type`이 `mono`를 CUDA `0/3`으로 **`-0.61pp`** 악화시킴 (`type` 단독 `-0.08pp`) |
| Wild R3 | `fix` (FixMatch 대조군) | CPU `0.7562 / 0.7799`, CUDA `0.7781`로 기준선 대비 대폭 하락 |
| Wild R3 | `gap` (단순 GAP 대조군) | CPU `0.7388 / 0.7683`, CUDA `0.7415`로 공간 구역 풀링 대비 `-3.6 ~ -7.0pp` |

---

## 4. Round 3 CUDA 동일 조건 분해 (`k=0`) & 1단계 원인 분리 54회 (`k=1,2,3`)

### 4.1 1차 CUDA 탐색 (`k=0`, `p2_gpu_matrix.txt`, 18회, `4m 56s`)
| 조건 | s0 | s1 | s2 | 평균 Macro | `base` 대비 | 평균 Scratch | `b0 / b1` 평균 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `0.7942` | `0.8182` | `0.8139` | `0.8088` | — | `0.5323` | `7.0% / 6.0%` |
| `mono` | `0.8042` | `0.8246` | `0.8264` | `0.8184` | **`+0.96pp (3/3)`** | `0.5757` | **`0.0% / 0.0%`** |
| `mt` | `0.7967` | `0.8177` | `0.8224` | `0.8123` | `+0.35pp (2/3)` | `0.5760` | `0.0% / 0.0%` |
| `mtlab` | `0.7971` | `0.8203` | `0.8145` | `0.8106` | `+0.18pp (3/3)` | `0.5920` | `0.0% / 0.0%` |
| `type` | `0.7903` | `0.8232` | `0.8106` | `0.8080` | `-0.08pp (1/3)` | `0.5596` | `0.0% / 0.2%` |
| `A` (`D4-ORD`) | `0.8078` | `0.8175` | `0.8051` | `0.8101` | `+0.13pp (1/3)` | `0.5472` | `1.3% / 0.3%` |

*(주의: `k=0` 단독 결과는 이후 새 초기값 54회 재현 실험에서 우연으로 판명됨.)*

### 4.2 사전 등록 1단계 원인 분리 54회 (`sd=0,1,2 × k=1,2,3`, `13m 19s`, 최대 VRAM `488 MB`)
- 스크립트: [stage1_mono_gpu.py](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/stage1_mono_gpu.py)
- 원시 로그: [stage1_mono_results.jsonl](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/stage1_mono_results.jsonl)

| 조건 | 평균 Macro | 표준편차 | `base` 대비 (`sd0 / sd1 / sd2`) | 승 (라벨/쌍) | Scratch | Loc | Edge-Loc | `b0>0` | `b1>0` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`base`** | **`0.8158`** | `.0099` | — | — | `.5711` | `.7074` | `.7601` | `1/9` (최대 `6.33%`) | `6/9` (최대 `6.00%`) |
| `mono` | `0.8147` | `.0115` | **`-0.11pp`** (`+.10 / -.44 / +.02`) | `2/3` / `3/9` | `.5754` | `.7141` | `.7497` | **`0/9`** | **`0/9`** |
| `monolab` | **`0.8163`** | `.0119` | `+0.05pp` (`+.12 / -.39 / +.42`) | `2/3` / `2/9` | `.5590` | `.7137` | `.7536` | **`0/9`** | **`0/9`** |
| `mono_no0` | `0.8146` | `.0128` | `-0.12pp` (`-.25 / -.37 / +.27`) | `1/3` / `5/9` | `.5823` | `.7087` | `.7569` | **`0/9`** | **`0/9`** |
| `mono_empty_only` | `0.8100` | `.0124` | `-0.58pp` (`-.36 / -.70 / -.67`) | `0/3` / `3/9` | `.5729` | `.7106` | `.7495` | **`0/9`** | **`0/9`** |
| `blankCE` | `0.8087` | `.0127` | `-0.71pp` (`-1.35 / -.74 / -.03`) | `0/3` / `1/9` | `.5815` | `.6998` | `.7449` | `0/9` | `1/9` (최대 `0.33%`) |

### 4.3 1단계 결론
1. **Macro F1 향상 주장 불합격**: `mono`의 `k=0` `+0.96pp`는 초기값 우연이었고, 새 초기값 9회 평균은 **`-0.11pp`**(`Edge-Loc -1.04pp`). 또한 군중 계수 순위 학습(CVPR 2018), 지식 추적 단조성 정규화(2021/특허), 멀티모달 보정(ICML 2023) 등과 구조가 겹침.
2. **빈 웨이퍼 붕괴 방지 효과는 9/9로 일관됨**: 빈 웨이퍼를 전혀 보지 않는 `mono_no0` 포함 모든 `mono*` 변형이 **`b0=0/9`, `b1=0/9`**.
3. **단순 `blankCE`와의 명확한 대비**: 빈 웨이퍼에 `none` CE 라벨을 붙이는 `blankCE`(`-0.71pp`, `0/3`) 및 `mono_empty_only`(`-0.58pp`, `0/3`)는 Macro를 깎는 반면, 부분 솎기 기반 **`monolab`(`+0.05pp`) / `mono_no0`(`-0.12pp`)**는 **Macro 손실 없이** 오탐을 `0%`로 억제.

---

## 5. Bottom-Up 3개 축(축 1·2·3) 정밀 해부 및 최종 판정

### 5.1 축 1 — `LayerNorm` 저신호 증폭 특이점 (부분 원인, 단독 주축 탈락)
- `wmr131k_rzp`에서 `fr==0` 빈 웨이퍼 입력 시 `LayerNorm(36)` 직전 표준편차가 `0.40~0.50 → 0.11~0.21`로 3~4배 줄어들고, `LayerNorm`이 원형 마스크 잔여 잡음을 강제 증폭(`tau=1.0` 감쇠만으로 `R0 s2` `100%→0%`, `R1 s1` `4.8%→0%`).
- 그러나 `LayerNorm`이 없는 `resnet18_l3 No-SSL`도 `[31.8%, 40.6%, 100.0%]` 붕괴해 단독 원인이 아니며, 일반 ML 선행연구도 존재.

### 5.2 축 2 — 소형(`<1200` die) 격차 (`Donut -18.7pp / Scratch -16.6pp`, 종료/Discard)
- 숨긴 학습 `118,604`장 해부 결과, 전체 `-4.31pp` 격차의 **`53~62%`는 기저율(base-rate) 효과**, 나머지 실재 격차(`Donut -8.7pp`, `Scratch -6.3pp`)는 `96×96` 내부 격자 왜곡 + `AvgPool(96→6)`·각도-맹목 `RZP`에서 기인.
- Colab L4 3시드(`R0`, `5%`) 최종 비교:
  - `b0_1ch` (기준): Val **`0.8620`** / Test **`0.8727`** (Test Sm Donut `0.745`, Scratch `0.644`)
  - `csdr_3ch`: Val `0.8590` / Test `0.8695` (`Scratch` `+1.9pp`·`S→none -33~38%`·`(h,w)` 누수 `-9.7pp`이나, `Near-full -7.0pp`·`Test Sm Donut -11.7pp`로 Macro 패배)
  - `raw_k1_2ch`: Val `0.8589` / Test `0.8649` (`Test Sm Donut -12.3pp`, 패배)
- 입력·격자 변환 4종(`DualMetric-WNet`, `GridShift`, `CSDR 3ch`, `raw+K1 2ch`) 모두 `R0` 기준선 미달로 **축 2 종료**. ([summary.json](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/dacac4f728521b0b785a44345355f855/brain/a7e32248-3ff2-4eaa-9258-6823e57f126a/scratch/csdr_colab_pkg/csdr_raw_k1_results/summary.json))

### 5.3 축 3 — 단일 모델 `D4` 회전 불일치 & `+2.02pp` 분산 상한 (진단 자산 확정, 신규 방법론 탈락)
- 숨긴 학습 `118,604`장 해부 결과, `+2.02pp` 분산 상한이 **`31%` D4 비등변성(`+0.65pp`) + `29%` 동일 분할 최적화 분산(`+0.93pp`) + `40%` 5% 라벨 분할 분산**으로 분해됨.
- **`D4` 불일치 오탐 분리 가설 반증**: 동일 신뢰도 구간 비교에서 `JS_d4`/`pr_std`/`lg_std` 페널티의 임계치 무관 AUPRC 이득은 `+0.0001~0.0003`으로 **실질 이득 `0.00pp`**(미보정 `+0.20pp`는 임계치 이동 착시).
- 내부 레이어 오차: `s1_c1`(`stride=2` on 짝수 `96×96`) 순수 1px 위상 어긋남 오차 `12.4%`, `RadialZonePool2d` 중심 `v_in` `D4` 오차 `47.7%`.
- 직접 해법(`p4m G-CNN`, `Equi-Tune`, `SWA`/`SAM`/`FlatMatch`)은 모두 Gate 1 일반 ML 선행연구와 중복. ([track3_d4_variance_diagnosis.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/9e7d84616cbde74c5bb2dccfc140c401/brain/e09b971c-999c-413b-9799-5de2d286a61e/track3_d4_variance_diagnosis.md))

---

## 6. 주요 산출물 파일 목록

- **토론 최종 보고서**: [wild_r3_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/wild_r3_claude.md), [wild_r2_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/wild_r2_claude.md), [wild_r1_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/wild_r1_claude.md)
- **이전 라운드 보고서**: [claude_r1.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_r1.md), [claude_r2.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_r2.md), [claude_r3.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_r3.md), [claude_ssl_r1.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_ssl_r1.md), [claude_ssl_r2.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/claude_ssl_r2.md)
- **Round 3 / Stage 1 / 해부 스크립트·로그**: [p2_gpu.py](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/p2_gpu.py), [p2_gpu_matrix.txt](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/p2_gpu_matrix.txt), [stage1_mono_gpu.py](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/stage1_mono_gpu.py), [stage1_mono_results.jsonl](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/stage1_mono_results.jsonl), [autopsy_r0_r1.py](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/autopsy_r0_r1.py), [probe_3tracks.py](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/probe_3tracks.py)

---

## 7. Claude Opus 5.6 피어리뷰 & 최종 쌍둥이 누수 결정 실험 (8/8 완료)

### 7.1 냉정한 피어리뷰 판정 ([paper_audit_r1_claude.md](file:///C:/Users/HoMe/AppData/Roaming/orca/agy-sessions/926c0029d99661be4d1d1f1b200629d0/brain/58fcbf7e-bde1-4823-984b-4b60f4c9bbd5/scratch/paper_audit_r1_claude.md))
- 현재 재료 그대로는 **SCI(E) 논문 수준 아님(리젝트)** 판정: `NeurIPS/ICLR/CVPR <1%`, `IEEE TII 1~2%`, `JIM/ESWA 3~5%`, `IEEE TSM 5~8%`, `국내 저널 35~50%`, **`학부 캡스톤 95%+`**, `석사 학위논문 60~75%`.
- 핵심 정정 사항 3가지:
  1. Stage 1 `base` 9회는 `>50%` 붕괴가 `0/9`였으므로 "붕괴 방지 9/9"가 아니라 *"불량 1~5개 오탐 최대 6%가 0%가 됨"*으로 제한해야 함.
  2. 축 3의 분산 수치(`31%/29%/40%`)는 Brier 분산 비율이며, `{diegrid, diegrid_pixel, symtwin}` 서로 다른 사전학습 3종을 섞은 값임.
  3. 동일맵 라벨 충돌 `8/66`(`12%`)은 전부 `die 533` 단일 제품의 두 lot 구간에서 발생해 전체 라벨 잡음률로 일반화 불가.

### 7.2 쌍둥이 누수 결정 실험 8/8 (100% 라벨, 80/10/10 Lot-Disjoint + Exact 제거, `IoU > 0.8`)
- `tr_clean ↔ te_idx` 간 `262`쌍(`Test Center 161/417 = 38.6%`, `Edge-Loc 6.2%`, `Random 5.1%`, `tr_twin_drop = 255`장) 확인 후 동일 시험셋으로 2개 모델 비교:

| 모델 | 분할 | Val Macro | **Test Macro** | Center F1 | Scratch F1 | 노출 Center 재현율 |
|---|---|---:|---:|---:|---:|---:|
| `wmr131k_rzp` (`0.13M`) | `RandomSplit` | `0.9114` | `0.9212` | `0.9384` | `0.8376` | — |
| `wmr131k_rzp` | `LotExactClean` | `0.9113` | `0.9136` | `0.9474` | `0.8348` | `1.0000` |
| `wmr131k_rzp` | `RandDropCtrl` | `0.9043` | `0.9183` | `0.9469` | `0.8468` | `1.0000` |
| `wmr131k_rzp` | **`TwinClean`** | `0.9127` | **`0.9199`** | `0.9500` | `0.8596` | `0.9938` |
| `resnet18` (`11.2M`) | `RandomSplit` | `0.9127` | `0.9151` | `0.9529` | `0.7917` | — |
| `resnet18` | `LotExactClean` | `0.9157` | `0.9163` | `0.9460` | `0.8203` | `0.9938` |
| `resnet18` | `RandDropCtrl` | `0.9184` | `0.9131` | `0.9458` | `0.8000` | `0.9938` |
| `resnet18` | **`TwinClean`** | `0.9131` | **`0.9170`** | `0.9444` | `0.8128` | `0.9876` |

- **사전 확정 통과 기준 판정: 불합격 (종료)**
  - Macro `≥ 2.0pp` 하락: 불합격 (`wmr131k_rzp +0.16pp`, `resnet18 +0.39pp` vs `RandDropCtrl`)
  - 특정 클래스 F1 `≥ 5.0pp` 하락: 불합격 (전 클래스 최대 하락폭 `wmr131k_rzp Near-full -1.75pp`, `resnet18 Random -0.35pp`)
  - 모델 순위 역전: 불합격 (`TwinClean`에서도 `wmr131k_rzp 0.9199 > resnet18 0.9170`)
- **결론**: 쌍둥이 쌍 자체는 실재하지만 분류 성능에는 사실상 영향이 없음. **탐색 종료 및 캡스톤·기술보고서로 마감.**
- **원시 결과**: `results/twin_leak_decision_results.json` (`feat/hanbandoche` 브랜치 백업)
