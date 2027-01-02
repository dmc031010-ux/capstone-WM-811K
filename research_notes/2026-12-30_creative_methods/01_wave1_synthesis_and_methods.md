# WM-811K 맥락 총정리 및 1차 창의적 방법론 기록 (2026-12-30)

> **목적**: 여태까지의 100+ 실험·3라운드 피어리뷰·선행연구 감사 결과를 한곳에 묶고, 기존 전제를 깨는 1차 신규 방법론 후보 3종과 최소 반증 실험을 기록한다.  
> **참고한 핵심 문서**:
> - `reports/2026-12-29_wm811k_research_summary.md`
> - `research_notes/2026-12-29_round3_peer_review/paper_audit_r1_claude.md`
> - `reports/실험 전체 새로움 후보 선별.md`
> - `reports/정상 잡음과 Scratch 선행연구.md`
> - `reports/SymTwin 논문 요건 점검.md`
> - `reports/RZP 구역 풀링 새로움 점검.md`
> - `research_notes/2026-12-29_round3_peer_review/wild_r{1,2,3}_claude.md`, `claude_ssl_r{1,2}.md`, `claude_r3.md`
> - `research_notes/단일_방법론_토론/r{1_antigravity,2_brief,2_claude}.md`
> - `research_notes/방법론 방향 토론/{결론,r1_claude,r3_claude}.md`
> - `debate/y19_run/README.md`, `docs/presentation_backbone_ssl/REPORT.md`

---

## 1. 두 개의 벽 (왜 기존 후보가 전부 막혔는가)

### 벽 A — 선행연구 중복 (Gate 1)
웨이퍼 용어를 벗겨 일반형 수식으로 바꾸면 대부분 기존 일반 ML 원리와 충돌했다.
- `SymTwin` → `SPD(2022) + HLGFA(2026) + CenSynCMB(2026)`
- `RZP` → `CCP-net(2018) / LPN(2020) / PolarGNet(2026)`
- `C1 Fiber-Twin` → `SGAN(2016)` (`t_none=0` 시 `none` 34~62% 오탐)
- `mono` → 군중 계수 순위학습(CVPR 2018) / 단조성 정규화(UAI 2022)
- `W2 결함 이식` → `US10657638B2` 특허 청구항
- `R3-A D4-ORD` / `R3-B ZD-Gauge` / `R3-C Thinning` → 원격탐사 D4 직교분해 / `DeepLIFT` / `PITS(2023)`

### 벽 B — 끝나지 않은 6가지 실증 역설 (Gate 2)
1. **1위 오차축**: `none ↔ {Scratch, Loc, Edge-Loc, Center}` (2위: `Loc ↔ {Edge-Loc, Scratch, Center, Donut}`). `R1`(`0.8702 / 0.8772`)의 `Scratch` 개선(`+4.4pp`)도 대부분 `none→Scratch` FP 감소(`42.7→31.7`)에서 발생.
2. **`none`은 무작위가 아니다**: 반경 12고리 불량 수 고정 셔플 대비 실제 `none`이 **AUC `0.78`**(24고리 `0.69`). *"구조 있음 = 결함"* 가정 붕괴.
3. **비라벨 분포 이동 & 빈 웨이퍼 환각**: 비라벨 `638,507`장 중 `20.1%`(`128,246`장)가 `fr≤0.005`(`fr==0` `58,328`장), 라벨 `138K`에는 `fr==0` `0`장. 저장 5% 모델 `9/42` 붕괴, `D4` 일치 필터 실패, `LayerNorm` 저신호 증폭(`std 0.40→0.11`). *(단 Stage 1 `mono`의 `+0.96pp`는 54회 재현에서 `-0.11pp`로 증발, `base` 붕괴 `0/9` 정정됨.)*
4. **`fewdie_test.txt` 관측 물리 역설**:
   - 대형 + 1-die 선: `Scratch 86–90%` / `none 5–9%` / `Loc 2–7%`
   - 소형 + 1-die 선 (원래 배경): `Scratch 55–57%` / `none 23–32%` / `Loc 11–17%`
   - 소형 + 1-die 선 (배경 제거): `Scratch 18–37%` / `none 2–3%` / **`Loc 61–77%`**
   - 대형 + 2-die 선: `Scratch 2–11%` / `none 0%` / **`Loc 88–93%`**
   - `none` 불량률은 포아송 수율 법칙(가중 log-log 기울기 **`-0.96`**, 이론 `-1.0`)을 따르지만, 입력/격자 변환 4종(`DualMetric`, `GridShift`, `CSDR 3ch`, `raw+K1 2ch`)과 점군(`y19`, `Scratch 0.2984`)은 전부 `R0` 패배.
5. **솎기 비선형성 & SSL 소멸**: 50% 솎기 시 `Scratch` `76~86%`가 `none`화, 강한 레시피 `0.13M`에서는 순수 SSL 이득 `0~0.4pp`.
6. **단순 암기 가설 기각**: `TwinLeak` 8/8 결정 실험(`100%` 라벨)에서 `TwinClean`이 `RandDropCtrl` 대비 `+0.16/+0.39pp`로 불합격.

---

## 2. 깨야 할 암묵적 전제 3가지

1. **정보 비대칭을 거꾸로 사용**: 5% 라벨에 `Scratch ~48장`, `Donut ~22장`뿐이지만 **실제 `none`은 `약 5,895장(~85.2%)`**인데, 대부분을 `pow=0.35`로 버리고 결함 48장으로 경계를 잡음.
2. **이산 맵의 `Boolean-OR` 원상 모호성 무시**: `96×96` 불량 die는 "모든 픽셀이 결함"이 아니라 "셀 내부 어딘가 ≥1개 결함".
3. **유한 표본 오탐 상한 없는 점수 사후 땜질**: 빈 웨이퍼·미지 배경 기울기에서의 폭주를 원리적으로 막지 못함.

---

## 3. Wave 1 창의적 방법론 후보 3종

### 1순위: 공간 마팅게일 베팅 분류기 (*Neural Testing-by-Betting / Spatial e-Process Classifier*)
- **핵심 수식**:
  $$M_T^{(c)}(X) = \prod_{t=1}^{N}\Big(1 + \lambda_t^{(c)}(X_{<t})\cdot\big(X_t - q_0(X_t\mid X_{<t},h,w)\big)\Big), \qquad \lambda_t^{(c)} \in \left(-\frac{1}{1-q_0},\;\frac{1}{q_0}\right)$$
  - `logit(c|X) = log π_c + log M_T^{(c)}(X)`, 단 `c = none`은 `λ ≡ 0` (`log M_T ≡ 0`).
- **자산 활용**: `5%` 라벨에 이미 있는 `none ~5,895장`으로 조건부 배경 배당률 $q_0$ 를 학습 → `none AUC 0.78` 흡수.
- **이론 장점**:
  - `Ville` 부등식으로 유한 표본 오탐 상한 $\mathbb{P}_{H_0}(\sup_t M_t \ge 1/\alpha) \le \alpha$ ($K=0$ 포함).
  - e-value의 평균 폐쇄성으로 `D4`/다중 스캔 방향 평균이 유효성 보존(공짜 불변성).
  - `Scratch` 선형 연속성에서 접선 베팅으로 복리 폭증.
- **위험·선행연구 경계**: `Testing by Betting`/`e-values`(Ramdas et al. 2023), `Likelihood-Ratio OOD`(Ren et al. 2019)는 존재. 2D 다중 클래스 판별 베팅 포트폴리오 + `none` 고정 + 무료 D4 평균의 신규성은 투고 전 직접 검색 필요. $q_0$ 미보정, 2D 스캔 순서 인공물, 로그 기울기 폭주 위험.
- **최소 반증 실험(Step 0, GPU ~5분)**: `none 5,895장`으로 $q_0$ 학습 → 숨긴 `none`에서 `E[M_T] ≤ 1.05` 보정 여부, `Scratch` vs `none` `log M_T` AUPRC, `fr=0` 오탐 `0%` 확인 + `none AUC 0.78`의 원인(고정 레티클 편향 vs 국소 군집) 분해.

### 2순위: Boolean-OR 원상(Preimage) 잠재 증인 분류기 (*Sub-Die Witness Polytope Layer*)
- **핵심 제약**: 정상 die `w|_d = 0`, 불량 die `max_{p∈d} w(p) = 1` + 포아송 밀도 하한 `∑_{p∈d} w(p) ≥ clamp(-log(1 - p̂_local(d)))` 하에서 최소 길이/곡률의 연속 `96×96` 증인 $W^*$ 를 투영 복원 후 분류.
- **목표**: `fewdie_test.txt`의 소형 웨이퍼 `1-die Scratch → Loc (61–77%)` 착시 해소.
- **위험·선행연구 경계**: DEQ/OptNet, Super-Resolution, MIL과 부품 레벨 인접. 진짜 소형 `Loc`과 1-die `Scratch`의 원상 중첩(식별 불가 구간)으로 `Loc→Scratch` 역오탐 위험.
- **최소 반증 실험(CPU 몇 분, 학습 0회)**: 대형 `Scratch/Loc/Donut/Near-full`을 OR-pool 축소 후 비학습 폴리토프 $W^*$ 를 `R1`에 넣어 `Scratch→Loc` 감소 여부 측정.

### 3순위: 실제 `none` OR-중첩 기반 블라인드 결함-배경 분리 (*Boolean-OR Source Demixing*)
- **핵심**: 원본 격자 법칙 `X = B ∨ D`를 이용해 같은 `(h,w)` 실제 `none` `B'`를 중첩(`X_mix = X ∨ B'`) → `B' \ X`의 불량 die는 100% 확실한 배경 라벨 `0`. 픽셀 마스크 없이 `q(d)=P(d∈D|X)` 학습.
- **한계**: Noisy-OR MIL / PU 귀속 / 배경 합성과 가까워 단독 신규성은 3위.
