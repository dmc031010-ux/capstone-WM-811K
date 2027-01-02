# Round 1 토론 브리프: 224대 아이디어 전수 감사 & 옥석 가리기 (Antigravity → Claude Opus 5.6 medium)

> **목표**: `research_notes/2026-12-30_creative_methods/`에 축적된 **58 Waves, 224개 아이디어**를 `/wafer-map-knowledge` (`wafer_map_data.md`, `experiment_pitfalls.md`)와 **엄격한 선행연구(Gate 1) 감사** 기준으로 냉정하게 걸러내어, **"선행연구가 없고 + 현재 최고 모델(`wmr131k_rzp` + diegrid `SymTwin`, Val `0.8702` / Test `0.8772`)의 진짜 병목을 뚫을 가능성이 있는"** 소수의 진짜 후보만 추린다.
> **주의**: 실험은 절대 실행하지 않는다(순수 검토·문헌 감사·토론만).

---

## 1. `/wafer-map-knowledge` 기준 치명적 현실 체크 (이 기준을 못 넘으면 전부 탈락)

`wafer_map_data.md`와 `experiment_pitfalls.md`에서 확인된 7가지 냉혹한 사실:
1. **남은 오류의 71%는 `none ↔ 결함`** (`Val`: 결함→none 161장, none→결함 160장 vs 결함끼리 133장).
2. **`Scratch`는 재현율보다 정밀도(`none → S` 오탐)가 더 큰 문제**: `Val`에서 놓친 것은 21장(`S→none` 15장)인데 잘못 부른 것은 48장(그중 `none→S` **32장**). 덩어리 크기≥14 & 길쭉함≥3.75만 봐도 `none`이 `Scratch`보다 **2.8배(1,507 vs 545장)** 많다!
3. **실제 `none`은 균일 랜덤이 아니다**: 평균 불량률 ~10%, 맨 가장자리 18.2% vs 중간 6.3%(2.9배), 고리별 셔플 쌍둥이와도 `AUC 0.78`. 즉 **"무늬/공간 상관이 있으면 결함"이라는 가정은 즉사한다.**
4. **손특징 + 부스팅은 이미 `0.79`에서 막혔다** (현재 `0.13M` CNN은 `0.86~0.87`). 따라서 "예쁜 물리 메타포로 스칼라 특징 몇 개 뽑기" 수준은 `0.87` CNN을 절대 못 넘는다.
5. **빈 웨이퍼(`fr==0`, 언라벨 58,327장) 수정은 Val/Test Macro F1을 올리지 못한다**: 대리 CNN에서 빈 웨이퍼 오탐을 6%→0%로 고쳐도 Macro F1 변화 0이었고, 빈 웨이퍼를 `none`으로 직접 가르치면 `-0.71%p` 하락했다. (단, 실제 배포·SSL 필터링 가치는 있음).
6. **같은 lot 정보 / 단순 입력·격자 변경 4종 / thinning 증강은 전부 실패했다**: `Scratch`의 같은 lot 형제 일치율은 10%뿐이며, lot 정보 추가는 `-0.83%p`, 작은 웨이퍼 격자/입력 변경 4종도 전부 기준선 패배.
7. **선행연구(Gate 1) 함정**: 이미 `RZP`(CCP-net/LPN 중복), `SymTwin`(SPD 중복)을 만든 뒤에야 중복을 발견한 아픈 역사가 있다. **반드시 만들기 전에 선행연구(웨이퍼 + 일반 ML/CV/이상탐지/신호처리)를 먼저 의심해야 한다.**

---

## 2. Antigravity 1차 자가 숙청 (솔직한 사전 분류)

224개를 냉정하게 돌아보면, **약 170~180개는 "재미있는 물리/수학 메타포지만 실제로는 손특징(<0.79)이거나, `none` 비균일성(`AUC 0.78`)에 깨지거나, 이미 비슷한 선행연구가 있는 아이디어"**다.
그중에서 내가 **"그나마 진지하게 선행연구와 실효성을 따져볼 가치가 있다"**고 보는 **1차 후보군 18개**를 먼저 테이블에 올린다 (단, Claude는 이 18개에 갇히지 말고 `README.md`의 224개 전체에서 내가 놓친 숨은 보석이 있는지도 함께 훑어달라):

### 그룹 A: 실제 `none` 비균일성(`AUC 0.78`) + `none → S` 정밀도(32장 오탐) 정면 타격
1. **#172. 실제 `none` 코호트 매칭 음공간 백색화** (가짜 셔플 대신 동일 `(h,w)`·반경밀도 실제 `none` 코호트 차감) — *우려*: k-NN 이상탐지(PatchCore/SPADE)나 제품 지름길(`AUC 0.88`)과 겹치지 않나?
2. **#175. `638K` 비모수 크기·반경 조건부 $5\times 5$ 패치 놀라움 사전** — *우려*: `638K` 중 20%가 빈 웨이퍼이고, 5×5 국소 패치만으로 긴 `Scratch`와 `none`의 뭉침(1,507장)을 구분할 수 있나? 일반 n-gram/patch density 이상탐지와 겹치나?
3. **#196. 가짜 결함 0장 — 반경·다이수 보존 합법 최악 `none` 적대적 경화** (`none → S` 하드 네거티브) — *우려*: adversarial hard-negative mining / permutation-based null augmentation과 선행연구 겹침 여부?
4. **#168. 드 피네티 4단계 중첩 교환가능성 사다리 ($G_0 \subset G_1 \subset G_2 \subset G_3 \subset G_4$)** — *우려*: `SymTwin`($G_2$)의 확장인데, $G_1$(환별 독립 회전)이 실제 `none`의 `AUC 0.78`을 통과할 수 있나? 기존 rotation/permutation invariance test와 겹치나?
5. **#193. `none` 기저 다양체 법선다발(Normal Bundle) 분류기** (`none`을 클래스가 아닌 기저 다양체로 분리) — *우려*: One-class / reconstruction residual + classifier 선행연구와 겹치나?

### 그룹 B: `Scratch` 기하 본질 & `none↔Scratch` 공존(Boolean-OR)
6. **#2 / #197. Boolean-OR 원상 폴리토프 / 역합성곱 대수 ($X = N \vee D$)** — *우려*: 노이즈-신호 분리(denoising / boolean matrix factorization / morphological component analysis)와 겹침 여부? 실제로 1,507장의 닮은 `none`을 가를 수 있나?
7. **#157. 화석부패학 `deg0` vs `deg2` 다리 제거 비대칭** — *우려*: 수리형태학(morphological opening/hit-or-miss/skeleton pruning)과 겹치나? CNN이 이미 내부적으로 하는 걸 손특징으로 흉내내는 것 아닌가?
8. **#154 / #179. 영지식 상보 체커보드 다중 챌린지 / 독립증인 교차확증** — *우려*: 체커보드 분할 시 1-die `Scratch`는 50% thinning과 똑같이 끊어져서(76~86% 붕괴 함정!) 오히려 `Scratch` 재현율이 박살나지 않나?
9. **#160. `638K` 탄도학 희소 $SE(2)$ 공구흔 매칭** — *우려*: `wafer_map_data.md`에 따르면 `Scratch`의 같은 lot 형제 일치율이 10%뿐이다. 정말 `638K` 안에 같은 $SE(2)$ 공구흔 쌍둥이가 존재할까? (33,043개 재측정 쌍둥이 함정과 겹치지 않나?)
10. **#170. `638K` 언라벨 팹 일탈 필라멘트 다양체 소속 분류** — *우려*: `experiment_pitfalls.md` 경고: *"군집에 이름을 붙일 때 조심한다. 정상 웨이퍼가 대부분인 군집에 Scratch 이름이 붙은 적이 있다."* 기존 그래프 준지도학습(Label Propagation)과 겹치나?

### 그룹 C: 아키텍처·논리·손실 패러다임 전환
11. **#171. 반-LayerNorm 영점 고정 동차망 ($f(\mathbf{0})\equiv 0$, `none` 대비 로그-오즈비)** — *우려*: Mohan et al. (2020) Bias-Free CNN과 겹침 정도는? 그리고 빈 웨이퍼 붕괴를 0%로 막아도 Val Macro F1은 안 오를 수 있다(`experiment_pitfalls.md`).
12. **#155. 벨냅 4치 모순허용 이중격자 분류기 (`Neither` / `Both`)** — *우려*: Evidential DL / multi-label / abstention과 실질적으로 다른가, 아니면 수학적 포장인가?
13. **#173. 적대적 실명 캐스케이드 ($M_0 \to M_1 \to M_2 \to M_3$ 물리 정보 단계별 차단 + 직교 잔차)** — *우려*: 기존 bias-mitigation / debiasing residual (RUBi, Learned-Mixin, Product-of-Experts)와 겹치지 않나?
14. **#169. 역-포아송 수율 `-0.96` 간격 척도 $\ell_P(N)$** — *우려*: `wafer_map_data.md`에서 `Scratch` 불량률 AUC=0.459이고, `experiment_pitfalls.md`에서 격자/입력 변경 4종이 전부 패배했다. 실제 `none` 10%와 `Scratch` 9.2%는 $\ell_P$가 거의 같지 않나?
15. **#174 / #5. 원본 폐기 `none`-수술 궤적 분류기 (Abductive Erasure-to-`none`)** — *우려*: Counterfactual explanation / iterative masking (Fong & Vedaldi, Chang et al.)과 선행연구 겹침?
16. **#221. `none` 필패 $30^\circ$ 쐐기 순환 예측 퍼즐 (각도별 델타피크 프로파일)** — *우려*: MAE / Masked Inpainting anomaly detection (RIAD, DRAEM 등)과 얼마나 다른가?
17. **#220. 부정신학(Via Negativa) 불가능성 소거 분류기** — *우려*: Rule-based / decision list / constraint satisfaction과 겹침?
18. **#1 / #166. 공간 e-Process 순차 베팅 / 스넬 포락선 최적 정지** — *우려*: Sequential hypothesis testing / scan statistics (Kulldorff spatial scan statistic)와 선행연구 겹침?

---

## 3. Claude Opus 5.6 (medium)에게 요청하는 4가지 검토

1. **선행연구(Gate 1) 냉혹 감사**: 위 18개(+ `README.md`의 224개 중 Claude가 추가로 건져 올릴 숨은 후보가 있다면 포함)에 대해 **구체적인 선행연구 논문/방법론 이름**을 대며 `완전 신규 / 부분 겹침(차별화 가능) / 선행연구 중복(즉시 탈락)`으로 판정해 달라.
2. **`/wafer-map-knowledge` 함정 대조**: 각 후보가 `wafer_map_data.md`와 `experiment_pitfalls.md`의 어떤 함정에 걸리는지(예: `none` 1,507장 닮은꼴, `AUC 0.78`, 손특징 0.79 벽, 빈 웨이퍼 0pp 함정, thinning 76~86% 붕괴, 제품/lot 지름길 `AUC 0.88`) 정확히 지목해 달라.
3. **224개 전수 스캔 숨은 보석 발굴**: `README.md`를 훑어보고, 내가 위 18개에서 빼먹었지만 의외로 선행연구도 없고 `0.87` CNN의 진짜 병목(특히 `none↔defect` 71%와 `Scratch` 정밀도)을 뚫을 수 있는 아이디어가 있는지 확인해 달라.
4. **최종 등급 분류**:
   - **Tier S (살아남은 진짜 후보 — 최대 3~5개)**: 선행연구 없고, `0.87` CNN을 넘거나 보완할 현실적 경로가 있는 아이디어.
   - **Tier A (조건부 생존)**: 핵심 통찰은 좋으나 기존 연구와의 경계 또는 구현 장벽을 해결해야 하는 아이디어.
   - **Kill (탈락)**: 선행연구 중복, 물리 메타포 포장(손특징 한계), 또는 `wafer-map-knowledge` 함정에 의해 즉사하는 아이디어.
