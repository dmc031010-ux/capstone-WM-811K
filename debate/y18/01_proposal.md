# 01 제안: y18 = K4 + 잡음 대비 뚜렷함 숫자 7개, warmcos 공통 FT (5%, val 만, SSL 없음)

## 배경
- K4 warmcos 3 seed 의 마지막 모델 (`runs/y16/ver3ft_resnet18_K4_wc_lab0_s*_valprobs.npz` 의 `last`) 로, 그 클래스로 예측된 val 웨이퍼 중 진짜 결함과 none 오탐을 가르는 AUC (5-fold 로지스틱 회귀, 3 seed 평균) 를 봤다 (`C:/Users/annan/AppData/Local/Temp/err_an/sig.py`):

| 예측 클래스 | K4 확신도만 | 숫자 7개만 | 둘 다 |
|---|---|---|---|
| Scratch | 0.833 | 0.858 | 0.869 |
| Edge-Loc | 0.930 | 0.962 | 0.964 |

- **이 아이디어는 val 라벨을 보고 골랐다.** 그래서 이번 val 결과에는 낙관적 편향이 있을 수 있다. 통과해도 결론은 "2단계 설계 가치 있음" 까지다.
- 손으로 만든 특징과 CNN 의 결합은 선행연구가 있다 (preprints 202603.1447, 이 제안에서 내용은 따로 확인하지 않음). 이번 실험은 사전학습에 "뚜렷함" 을 넣는 2단계로 갈지 정하는 시험이다. SSL 은 하지 않는다 (K4 인코더 그대로).

## 숫자 7개 (`debate/y18/y18_sig.py`, 웨이퍼마다 원본 맵에서 한 번)
- `sig.py` 의 특징 계산 부분을 그대로 옮겼다 (AUC 분석 부분 제외). CPU 만. **라벨 5% (6,919) 와 val (17,295) 만 계산한다.** test 행은 읽지 않는다.
- 격자: h, w 가 모두 96 이하면 96×96 맵을 원래 칩 격자로 되돌린다 (`floor((arange(h)+0.5)*96/h)`, `wafer/data.py` 의 nearest 확대를 되돌림). 넘으면 96×96 맵 (lab+val 24,214 장 중 126 장).
- 불량 = 값 2, 유효 = 값 ≥ 1. 덩어리는 8방향 연결.
  0. log(1 + 가장 큰 덩어리 칩 수)
  1. log(1 + 두 번째 덩어리 칩 수) (없으면 0)
  2. log(1 + 가장 큰 덩어리의 가로·세로 범위 중 긴 쪽) (덩어리 없으면 0)
  3. log p, p = (불량 수 + 1) / (유효 칩 수 + 2)
  4. 가장 큰 덩어리 칩 수 / max(전체 불량 수, 1)
  5. 뚜렷함: 3×3, 5×5, 7×7 창 (가장자리는 0 채움, n = 창 안 유효 칩 수, a = 창 안 불량 수) 의 (a − n·p) / sqrt(n·p·(1−p) + 0.5) 최댓값. `sig.py` 처럼 0 에서 시작해 최댓값을 잡으므로 **값은 0 이상** (불량이 없으면 0).
  6. log(dies), dies = `wm811k_shapes_dies.npy` 의 3번째 열. 지시문의 "유효 칩 수" 와 같은지 확인했다: 96 이하 격자 1,995 장 무작위 표본에서 격자의 유효 칩 수와 **모두 같다**. 96 을 넘는 126 장은 원래 칩 수 (96×96 맵의 유효 픽셀 수가 아님) 다. `sig.py` 의 AUC 값이 이 정의로 나왔으므로 그대로 둔다.
- 정규화: 라벨 5% 행의 평균·표준편차 (ddof=0) 로만. 파일 `runs/y18/sig7_lab0_p0.05.npz` (sha256 `78b2bc0e…f068`, `idx` = 라벨 5% 다음 val 순서, `F` 원값 [24214, 7]).

## 모델·코드
- 새 worktree `C:/Users/annan/umm_y18` (브랜치 `y18sig` @ `cf81fb0`, `umm_y16` 과 같은 커밋). `umm_y16` 의 FT 스크립트 2개를 복사 (복사 직후 sha256 이 y16 값과 같음) 한 뒤 수정. 다른 worktree 는 건드리지 않음. diff: `debate/y18/y18_code_vs_cf81fb0.patch`.
  - `scripts/eval_ver3_ft.py` (`6a443f3c…8e95`): `run_ver3_ft_one(..., sig=None)`. None 이면 y16 경로 그대로.
  - `scripts/m6v_ft_only.py` (`7122e346…b535`): `--sig_feats`, `--sig_cols`, `--sig_hidden` (기본 32). 기본 꺼짐. `build_sig` 가 정규화 표를 만든다. 결과 JSON 에 `sig` (파일 sha, 열, 평균·표준편차, 초기화 seed). `--sig_feats` 는 `--no_test` 일 때만 허용.
- 켰을 때: **logits = 기존 fc(512 특징) + MLP(숫자 → 32 → 9, ReLU)**. MLP 마지막 층의 가중치·편향을 0 으로 시작해 처음에는 K4 와 출력이 같다.
  - MLP 초기화는 `torch.random.fork_rng` (CPU + 모든 CUDA 장치) 안에서 `manual_seed(1000 + seed)` 로 만들어, 바깥 난수 순서를 바꾸지 않는다. (처음 구현은 CPU 만 분기해 CUDA 난수가 바뀌었고, 학습 전 검사 3 에서 걸려 고쳤다.)
  - MLP 는 float32, autocast 밖에서 더한다. 같은 AdamW (lr 1e-3, wd 3e-4) 한 묶음, 같은 warmcos, 같은 GradScaler.
  - 회전 증강은 맵에만 적용되고 숫자는 원본 맵에서 한 번 계산한 값을 그대로 쓴다.
  - best·last 저장 때 MLP 가중치도 `_best_sigmlp.pt`, `_last_sigmlp.pt` 로 저장하고, best 다시 불러올 때 같이 불러온다. val 예측은 매 epoch MLP 포함.
  - 나머지는 y16 과 같다: 배치 256, 90 epoch, 회전만, BalancedSampler power 0, flat head, best = val macro.

## 학습 전 검사 (`y18_precheck.py`, 결과 `y18_precheck.json` all_ok **true**)
- 숫자: NaN·무한대 없음 (24,214 × 7). 손으로 만든 작은 맵 3개 (대각 2칩 + 외딴 1칩, 불량 없음, 모서리 밖 + 4칩 선 + 외딴 2칩) 에서 덩어리·범위·비율·log 값이 손 계산과 같고, 뚜렷함은 창별 직접 반복문과 같다 (최대 차 0). 7×5 격자 되돌리기 일치. 웨이퍼 순서: 무작위 30장을 하나씩 다시 계산해 최대 차 0. val 부분이 `sig.py` 가 저장한 `sig.npy` 와 최대 차 0.
- 옵션 끔 = `umm_y16`: 결정적 cuDNN, K4 s0 인코더, warmcos 2 epoch (56 step) 손실 전부·best 가중치·history 최대 차 0 (지시문의 30 step 포함).
- 옵션 켬: 첫 step logits 가 끔과 완전히 같고 (`torch.equal`, 첫 손실 2.335254 동일), 샘플러 생성 시점의 CPU·CUDA 난수 상태가 끔과 같다. 두 번째 step 부터는 MLP 갱신으로 달라진다 (2.321420 vs 2.322345). MLP 파라미터 553 개.
- 2 epoch 시험 (cudnn.benchmark, 실제 설정, A 열): NaN 없음, 손실 2.335 → 0.553, 파일 4개 저장, test 필드 없음. B 열 (3, 6) 표 만들기 확인.
- `umm_y18` git 상태: ` M scripts/eval_ver3_ft.py`, `?? scripts/m6v_ft_only.py` 만.
- 참고: 숫자 파일은 `y18_sig.py` 에서 `CUDA_VISIBLE_DEVICES` 설정을 `main()` 안으로 옮기기 전에 만들어졌다 (계산 부분은 같음, 옮긴 뒤 30장 재계산과 `sig.npy` 비교가 최대 차 0).
- 이번 세션에서 PATH 의 `python` 이 torch 없는 miniconda 로 바뀌어, 검사와 큐는 y16 까지와 같은 `C:/Users/annan/AppData/Local/Programs/Python/Python311/python` (torch 2.5.1+cu121) 를 명시해 쓴다.

## 팔 (각 seed 0, 1, 2, label_seed 0, K4 인코더 `seed{s}/k13_4_lab0_e50.pt`)
- **A**: 숫자 7개 (`--sig_cols 0,1,2,3,4,5,6`)
- **B (대조군)**: 3번·6번 열만 (불량률 log p, log dies) (`--sig_cols 3,6`). **A 가 판정을 통과했을 때만** 실행한다. 이득이 덩어리와 뚜렷함에서 왔는지 본다.
- 명령 (`umm_y18` 에서):
  ```bash
  $PY -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --enc_path "$R/seed$S/k13_4_lab0_e50.pt" \
    --frac 0.05 --seed $S --label_seed 0 --ft_epochs 90 --tag y18${ARM}_wc_lab0 --out "$U/runs/y18/${ARM}_wc_lab0_s${S}_eval.json" \
    --schedule warmcos --no_test --save_extra --sig_feats "$U/runs/y18/sig7_lab0_p0.05.npz" --sig_cols "$COLS"
  ```

## 실행 (`y18_queue.sh`)
- A s0 → s1 → s2 → 판정 스크립트로 A 판정 → 통과면 B s0 → s1 → s2, 미달이면 B 생략. 출력 `runs/y18/`, 로그 `runs/y18_queue.log`, `runs/y18_<arm>_s<seed>.log` (`grep -v -iE "test|tst"`).
- y17 큐와 같게: 시작 전 코드 해시 (`umm_y18` 2개, 숫자 파일, `y18_sig.py`)·입력·출력 부재 확인, 작업마다 충전기 대기, exit code 확인.
- 사후 확인: `missing=2, unexpected=0`, `n_labeled` 6919, `label_seed` 0, `seed`, history 1–90, 인코더 경로, `schedule` warmcos, `no_test`, test 필드 없음, `lr_end` 모두 있음, `sig.sig_cols`·`sig_sha256` 일치, MLP 파일 존재.
- 시간: FT 약 14 분 × 3 (A), B 까지 가면 × 6.

## 판정 (고정, 같은 seed 의 `runs/y16/K4_wc_lab0_s*_eval.json` 대비, 반올림 전 값)
1. 61–90 평균 macro 차: 세 seed 모두 > 0, 평균 ≥ +0.005
2. best macro 평균 차 ≥ 0
3. 61–90 평균 F1 차가 Scratch 와 Edge-Loc 에서 각각 3 seed 평균 ≥ 0
4. 나머지 소수 4개 (Near-full, Donut, Random, Loc) 의 61–90 평균 F1 차가 각각 3 seed 평균 ≥ −0.01
- 모두 만족: "2단계 설계 가치 있음". 아니면 "미달, K4 warmcos 유지".
- 3·4 의 클래스 F1 은 history 에 저장된 4자리 값의 평균이다 (y17 03 C2 와 같음). |평균 차| ≤ 0.0001 이면 "반올림 때문에 방향 불확실" 로 표시 (판정은 그대로).
- B 를 돌린 경우: **세 seed 모두 A > B (61–90 평균 macro)** 일 때만 "덩어리와 뚜렷함 정보의 효과가 보인다" 고 쓴다.

## 보고 (`05_result.md` → Codex 06 → 07, 그리고 멈춤)
- 첫 표: K4, A, (B) 의 best (epoch) / 61–90 평균 / SD / 마지막 epoch / 61–90 Scratch, seed 별 차이.
- 클래스별 F1 (best 는 혼동 행렬, 61–90 은 history), Scratch·Edge-Loc 의 정밀도·재현율 (best, 마지막 epoch), 마지막 epoch 의 none→Scratch, none→Edge-Loc 오류 수 (`last_val`).
- 끝나면 멈춘다. 추가 실험은 시작하지 않는다. 커밋·푸시·삭제하지 않는다.

## test
- 숫자는 라벨 5%·val 만 계산했다. FT 는 `--no_test` (`--sig_feats` 는 `--no_test` 없이는 거부). 공용 `WM811K` 초기화가 전체 캐시를 메모리에 올리는 것은 y14–y17 과 같다. test 행을 인덱싱·추론·평가·숫자 계산에 쓰지 않는다. 집계는 `ft.history`·`ft.val.all`·`last_val` 만.

## 미리 적는 위험
- 아이디어를 val 라벨을 보고 골랐다 (낙관적 편향). 비교 K4 도 같은 val 로 best 를 골랐다.
- 숫자는 회전에 대해 대체로 불변이지만 (덩어리 크기·비율·뚜렷함), 증강된 맵에서 다시 계산하지 않으므로 맵과 숫자가 정확히 같은 입력을 보지는 않는다.
- MLP 가 숫자만으로 쉽게 맞히는 클래스 (Near-full: 불량률 매우 높음) 에서 지름길을 배워 CNN 학습을 줄일 수 있다. 4번 기준과 클래스별 표로 본다.
- MLP 도 weight decay 3e-4 를 받는다 (같은 AdamW 한 묶음, 지시문대로).
- 지연 시간 측정 (`ms_per_wafer`) 은 CNN 만이다 (숫자 계산·MLP 제외).
