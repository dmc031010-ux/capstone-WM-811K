## 판정: 수정 후 진행 — 현재 KB는 배경의 군집뿐 아니라 합성 결함을 만드는 과정도 바꿀 수 있고, 재개한 K4와의 `+0.005` 차이로는 그 효과를 판정하기 어렵다.

## 지적

**C1. [심각도: 중요] 배경을 섞으면 합성 결함의 마스크와 최종 라벨도 달라질 수 있다.**

- **문제:** 별도 NumPy RNG는 섞기 자체의 난수를 분리한다. 그러나 섞은 입력이 이후 Torch 난수 소비와 합성 타깃에 영향을 줄 수 있다.
- **근거:** `estimate_die_grain`은 불량 픽셀의 2×2·3×3 밀집도와 불량률로 `grain`을 정한다. `grain`별 배경 노이즈 생성에서 난수를 소비한 뒤 합성 클래스를 뽑는다. 이어 합성 마스크 안의 정상 칩만 불량으로 바꾸고, 바뀐 픽셀이 8개 미만이면 최종 라벨을 `Clean`으로 돌린다. 사전검사의 ON/OFF 비교는 첫 3배치의 **최종 클래스** 일치만 확인했다. [grain 추정](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:101) · [노이즈 생성과 클래스 추첨](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:148) · [마스크 적용과 재라벨링](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:376) · [사전검사 코드](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/cb_precheck.py:75>)
- **제안:** 학습 전에 같은 seed와 배치 순서로 ON/OFF를 한 epoch 동안 비교해 `grain`, 최초 합성 클래스, 최종 클래스, `<8` 재라벨링 비율, 합성 마스크 크기의 차이를 집계하라. 현재 구현으로 진행하면 판정 대상은 **합성 파이프라인 전체에 KB를 적용한 효과**로 명시하라. Clean 라벨 오염을 줄인 효과까지 검증하려면 청소 여부와 합성 타깃을 독립적으로 제어하는 대조가 필요하다.

**C2. [심각도: 중요] 현재 실행 경로는 test를 계산하고 JSON에 저장한다.**

- **문제:** `test`/`tst` 로그 필터는 콘솔 노출만 줄인다. 제안서의 `val 만`이 test 미평가를 뜻한다면 현재 명령은 그 조건을 충족하지 못한다.
- **근거:** k13 러너는 frozen probe에서 test 입력과 라벨을 사용하고, 기존 FT의 층화 평가도 test를 예측한다. 판정용 `run_ver3_ft_one`은 best를 val로 고른 뒤 test 예측을 계산하고 `test_argmax`, `test_tuned`를 반환한다. 확인한 체크포인트 선택 기준은 val이다. [frozen probe](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:1113) · [기존 FT 평가](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:1230) · [판정용 FT 선택과 평가](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122)
- **제안:** SSL은 인코더 저장 후 종료하고, 90 epoch 공통 FT는 val 평가와 저장만 수행하는 경로로 실행하라. best 선택과 `ft.history`는 기존 공통 FT와 동일하게 유지하라.

**C3. [심각도: 중요] 재개한 K4 seed 0은 `+0.005` 판정의 단일 대조로 약하다.**

- **근거:** 중단 로그는 epoch 23에서 끝나고 재개 로그는 epoch 24부터 시작한다. 체크포인트에는 모델·옵티마이저·스케줄러·스케일러가 있지만 Torch RNG 상태가 없다. KB의 섞기 RNG도 재개 시 초기화된다. K4 결과를 재집계한 값은 seed 0 best **0.845000**(epoch 67), 61–90 macro **0.814389**, Scratch **0.576653**이다. 같은 구간의 macro는 seed 1 **0.823722**, seed 2 **0.817645**였다. 이 seed 간 차이는 재개의 영향을 따로 추정해 주지 않는다. [중단 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0_interrupted.log:24>) · [재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>) · [체크포인트 저장](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:1029) · [seed 0 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:20>) · [seed 1 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:20>) · [seed 2 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json:20>)
- **제안:** 기준선을 통과하면 3 seed로 가고 미달하면 중단한다는 결정을 유지하려면, 같은 worktree에서 KB OFF/ON을 동일한 입력과 재개 조건으로 짝지어 실행하라. 기존 K4만 쓰는 경우에는 seed 0 결과를 탐색값으로 보고하고, 문턱 근처의 미달을 가설 기각으로 해석하지 마라.

**C4. [심각도: 중요] 높은 z가 실제 결함에 의한 Clean 라벨 오염을 뜻한다는 근거가 부족하다.**

- **근거:** z의 비교 기준은 유효 칩 전체의 균일 배치다. 따라서 국소 덩어리와 테두리 편중이 모두 높은 점수를 받을 수 있다. 예시 그림에는 z=51.2의 국소 덩어리와 z=6.2의 테두리 편중이 함께 들어 있다. 섞은 뒤 `z > 3`이 0.7%로 줄어든 결과는 같은 통계량이 줄었다는 확인이다. 실제 결함 라벨은 이 검사에 쓰이지 않았다. [z 계산](C:/Users/annan/umm_cleanbg/scripts/clean_bg.py:69) · [전후 예시](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/cb_examples.png>) · [사전검사 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/cb_precheck.json:11>)
- **제안:** `z > 3`은 계획대로 고정하고, 라벨이 있는 **train** 웨이퍼에서 클래스별 적격률을 불량 수와 격자 크기별로 비교하라. 테두리 편중이 큰 비중을 차지하면 웨이퍼 경계까지의 거리 구간별 불량 수를 보존하는 섞기를 대조군으로 두어 국소 군집 제거 효과를 확인하라.

**C5. [심각도: 경미] 판정용 FT 명령에 필수 인자가 빠져 있다.**

- **근거:** `m6v_ft_only.py`의 `--cache`는 필수다. 기존 K4 실행은 `--cache`와 `--dies`를 모두 넘겼다. 또 KB의 섞기 수는 누적 카운터로 체크포인트 통계와 최종 JSON에 들어가며, epoch 로그에는 출력되지 않는다. [FT 인자](C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:25) · [K4 실행 명령](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/m6-verify/m6verify_stage1.sh:26>) · [카운터 저장과 로그](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:1019)
- **제안:** FT 명령에 `--cache "$C" --dies "$C/wm811k_shapes_dies.npy"`를 명시하라. 섞은 비율과 처리 건수는 `ssl_stats`에서 확인하라. 재개했다면 이 카운터는 재개 이후 구간의 값이다.

## 빠진 대조군·검증

- **후속 3 seed에도 KB OFF가 필요하다.** `z > 3` 제외군은 웨이퍼 수와 분포까지 바꾼다. 제외군을 쓸 때는 같은 수를 무작위로 제외하는 대조를 두고 optimizer step 수를 맞춰라. 전체 섞기에도 큰 격자를 처리하는 규칙을 명시하라. 현재 구현은 한 변이라도 96을 넘으면 제외한다. seed 1·2에는 각 SSL subset에 맞는 z 파일이 필요하다. [격자 제외와 subset 검사](C:/Users/annan/umm_cleanbg/scripts/clean_bg.py:75)
- **소수 클래스 판정 규칙을 사전에 고정하라.** 현재 통과 조건은 Scratch만 보호하므로 다른 네 소수 클래스의 하락을 macro 개선이 가릴 수 있다. 최소한 다섯 클래스 중 큰 하락이 발생했을 때 3 seed 진행을 보류할지 정해 두어라. 비교에는 K4와 KB 모두 `ft.val.all`과 `ft.history`를 사용하라. K4 best val의 혼동 건수는 `none→Edge-Loc` **116**, `Edge-Loc→none` **44**, `Scratch→none` **19**, `none→Scratch` **53**이다. [K4 val 혼동 행렬](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:37>) · [K4 val history](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:564>)

## 더 싸거나 더 나은 대안

50 epoch 학습 전에 **한 epoch 분량의 합성 출력 비교와 train 라벨 기반 z 점검**을 먼저 하라. 두 검사는 역전파 없이 가능하며, 청소가 합성 타깃을 얼마나 바꾸는지와 z가 어떤 결함 형태를 잡는지 각각 확인할 수 있다. 현재 캐시에서는 SSL 인덱스 **100,000개가 모두 고유하고 전부 미라벨**이며, z 파일의 인덱스 순서와 격자 크기가 현재 입력과 일치하고 적격 수가 **22,024개**임을 직접 확인했다. 저장된 사전검사 JSON의 격자 왕복 불일치와 섞기 불변량 위반은 모두 0이었다. GPU 사전검사는 재실행하지 않았으며 파일은 수정하지 않았다. [사전검사 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/clean-bg/cb_precheck.json:1>)