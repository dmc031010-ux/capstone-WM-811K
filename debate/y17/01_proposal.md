# 01 제안: y17 = y14 (`--die_sep`) seed 1, 2 확인, warmcos 공통 FT (5%, val 만)

## 배경과 이 실험의 위치
- y14 (k13.4 + `--die_sep`) seed 0 은 **const FT 의 사전 기준에 미달**했다 (y14 07: 기준 1 61–90 차 +0.003535 < +0.005, 기준 2·3 통과). 그때 결정은 "K4 유지" 였다.
- y16 에서 공통 FT 를 warmcos 로 바꾼 뒤, 참고로 돌린 y14 seed 0 이 같은 warmcos 의 K4 seed 0 보다 61–90 +0.0078, best +0.0073 높았다 (`debate/y16/y16_verdict.txt`, y16 은 이 값을 판정하지 않았다).
- y17 은 **이 seed 0 참고값을 본 뒤 정한 추가 확인**이다. seed 0 은 실험을 고르는 데 쓰였으므로 **판정에서 뺀다**. 판정은 처음 보는 seed 1, 2 만으로 한다. seed 0 은 표에 참고로만 싣는다.

## 코드 (수정 없음)
- SSL: worktree `C:/Users/annan/umm_y14` (브랜치 `y14diesep` @ `b5fe8ef` + label_seed 패치) 의 `scripts/run_k13_ssl.py` 그대로. sha256 `b4d712a6…f976` (y14 05 에 적힌 값과 같음). `git diff` 가 `debate/y14/y14_code_vs_b5fe8ef.patch` 와 같음 (index 줄 제외) 을 확인했다.
- FT: worktree `C:/Users/annan/umm_y16` 의 `m6v_ft_only.py` (`b4efe8d4…11eb`), `eval_ver3_ft.py` (`ca4b6946…a4bd`) 그대로. y16 의 K4 warmcos 와 같은 코드.
- z 파일 생성: worktree `C:/Users/annan/umm_cleanbg` 의 `scripts/clean_bg.py` (`9250797a…b40d`) 그대로 CLI 로 실행. 어떤 worktree 도 수정하지 않는다.

## seed 1, 2 에 새로 필요한 것: z 파일
- `--die_sep` 는 z > 3 배경 웨이퍼를 die_sep 손실에서 빼기 위해 `--die_sep_z` 가 SSL 부분집합 전체를 덮어야 한다 (덮지 않으면 `ValueError` 로 멈춤, `run_k13_ssl.py:929–934`).
- 지금 있는 z 파일은 `C:/Users/annan/wafer_cache/ver3/clean_bg/z_seed0_subset.npz` 하나 (seed 0 부분집합 10만 장). seed 1, 2 의 SSL 부분집합 (`seed{1,2}/ssl_subset_random.npy`) 은 seed 0 과 다르다 (seed 0 과 겹치는 인덱스 15,632 / 15,502 장).
- 그래서 같은 스크립트·같은 설정으로 seed 1, 2 용 z 파일을 만든다. 이 단계는 y14 seed 0 때도 (y12 에서) 거친 입력 준비이며, die_sep 의 정의·임계값·가중치는 바꾸지 않는다.
  ```bash
  cd C:/Users/annan/umm_cleanbg && python -X utf8 -u scripts/clean_bg.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed$S/ssl_subset_random.npy" --out "$C/ver3/clean_bg/z_seed${S}_subset.npz"
  ```
  - 섞기 난수 `--seed` 는 기본값 0 (seed 0 z 파일을 만든 설정과 같음. 아래 검사 2 로 확인).
  - 스크립트는 `--out` 이 이미 있으면 멈춘다.

## SSL 인덱스
- 같은 seed 의 K4 와 같은 파일: `C:/Users/annan/wafer_cache/ver3/runs/resnet18/p0.05/seed{1,2}/ssl_subset_random.npy`. K4 seed 1·2 인코더 (`k13_4_lab0_e50.pt`) 를 만든 `debate/k13.10-verify/k13verify_queue.sh` 가 `--ssl_subset .../seed$4/ssl_subset_random.npy` 를 쓴다.

## 학습 전 검사 (`y17_precheck.py`, 실패하면 학습하지 않음)
1. 코드 해시 4개 (위), `umm_y14` 의 `git status` 가 ` M scripts/run_k13_ssl.py` 하나, diff 가 y14 패치와 같음.
2. **z 재현:** `clean_bg.compute_z` 를 seed 0 부분집합·섞기 seed 0 으로 다시 돌려 (결과는 메모리에만, 파일 안 씀) 기존 `z_seed0_subset.npz` 의 7개 필드 (`idx z nfail h w big eligible`) 와 같은지 비교한다. 같으면 seed 1, 2 에도 같은 명령이 y14 seed 0 의 입력과 같은 규칙의 z 를 만든다는 근거가 된다. 다르면 (GPU 난수 차이 등) 차이 크기를 적고 멈춰서 보고한다.
3. 입력 존재: seed 1, 2 의 `ssl_subset_random.npy`, `wm811k_shapes_dies.npy`, K4 warmcos 비교 JSON `runs/y16/K4_wc_lab0_s{1,2}_eval.json`.
4. 출력 부재 (하나라도 있으면 중단): `z_seed{1,2}_subset.npz`, 인코더 `seed{1,2}/y14_diesep_lab0_e50.pt` 와 `.ckpt`, `runs/y17/` 의 결과 JSON, `runs/resnet18/p0.05/seed{1,2}/k13.4_ssl50_ft30_y14_diesep_lab0`, 로그 파일.
- test: 검사는 SSL 부분집합 (라벨 없는 웨이퍼) 만 읽는다.

## 실행 (`y17_queue.sh`, 한 번에 GPU 작업 하나)
1. z 파일 seed 1, 2 (위 명령). 각 몇 분. 생성 뒤 `idx` 가 그 seed 부분집합과 같은지, z > 3 비율을 큐 로그에 적는다 (seed 0: 22,024 / 100,000).
2. seed 1: SSL → 판정용 FT. 3. seed 2: SSL → 판정용 FT.
- SSL (y14 seed 0 명령에서 seed·경로만 바꿈, `--ssl_only` 로 frozen probe·기존 경로 FT 생략, y14 와 같음):
  ```bash
  cd C:/Users/annan/umm_y14 && python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --die_sep --die_sep_z "$C/ver3/clean_bg/z_seed${S}_subset.npz" \
    --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --runs "$U/runs" --seed $S --label_seed 0 \
    --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed$S/ssl_subset_random.npy" \
    --enc_path "$C/ver3/runs/resnet18/p0.05/seed$S/y14_diesep_lab0_e50.pt" \
    --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _y14_diesep_lab0 --out "$U/runs/y17/y14_diesep_lab0_s${S}_full_eval.json" --ssl_only
  ```
  배치 128 (기본), die_sep 가중치 0.5 (기본), 나머지 K4 와 같음.
- FT (y16 K4 warmcos 와 같은 인자, 인코더만 다름):
  ```bash
  cd C:/Users/annan/umm_y16 && python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
    --enc_path "$C/ver3/runs/resnet18/p0.05/seed$S/y14_diesep_lab0_e50.pt" --frac 0.05 --seed $S --label_seed 0 \
    --ft_epochs 90 --tag y14_wc_lab0 --out "$U/runs/y17/y14_wc_lab0_s${S}_eval.json" --schedule warmcos --no_test --save_extra
  ```
- 로그: `runs/y17_queue.log`, `runs/y17_z_s{1,2}.log`, `runs/y17_ssl_s{1,2}.log`, `runs/y17_ft_s{1,2}.log`. 모두 `grep -v -iE "test|tst"`.
- 큐는 y14·y16 과 같게: 시작 전 코드 해시·입력 존재·출력 부재 확인, 작업마다 충전기 대기, exit code 확인.
- 실행 뒤 확인:
  - z: `idx` = 부분집합, 필드 7개, 길이 100,000.
  - SSL: 로그에 `die_sep ON: ... z>3 in subset=…/100000`, `ep 50/50`, 재개 기록 (`--- Resuming`) 이 있으면 큐 로그에 남김. 결과 JSON `die_sep` true, `label_seed` 0, `ssl_stats.epoch` 50.
  - FT: `missing=2, unexpected=0`, `n_labeled` 6919, `label_seed` 0, `seed` = S, history 1–90, 인코더 경로 일치, `schedule` warmcos, `no_test` true, test 필드 없음, `lr_end` 모두 있음.
- 시간: y14 seed 0 SSL 1 시간 46 분 (epoch 약 124 s), FT 약 14 분 → 약 4 시간 10 분 + z 생성.

## 판정 (실행 전 고정, 같은 seed 의 `runs/y16/K4_wc_lab0_s{1,2}_eval.json` 과 비교, 반올림 전 값, seed 1·2 만)
1. 61–90 평균 val macro 차: seed 1, 2 모두 > 0 이고 두 seed 평균 ≥ +0.005
2. best val macro 차의 두 seed 평균 ≥ 0
3. 61–90 평균 Scratch F1 차의 두 seed 평균 ≥ 0
- 모두 만족: "다른 라벨 묶음으로 확인할 가치 있음". 하나라도 미달: "y14 종료, K4 유지".
- 결과를 본 뒤 기준·가중치·seed 를 바꾸지 않는다. seed 0 을 넣은 세 seed 평균은 보고만 하고 판정에 쓰지 않는다.
- 집계 (`y17_verdict.py`): `ft.history` (`val_macro_f1`, `val_per_class_f1`) 와 `ft.val.all` (`macro_f1`, `confusion`) 만 읽는다. best 체크포인트 클래스 F1·Scratch 정밀도·재현율은 `confusion` 에서 다시 계산한다 (y16 과 같음).

## 보고 (`05_result.md` → Codex 06 → 07, 그리고 멈춤)
- 첫 표: seed 0 (참고 표시), 1, 2 의 K4 warmcos / y14 warmcos — best (epoch), 61–90 평균·SD, ep 90, 61–90 Scratch, seed 별 차이. 판정 1–3.
- 클래스별 F1 (best 는 혼동 행렬, 61–90 은 history), 5개 소수 클래스.
- best 체크포인트 Scratch 정밀도·재현율 (TP/FP/FN), none→Scratch, none→Edge-Loc, Scratch→none.
- SSL 기록: die_sep 손실, 사용 웨이퍼 수, z 로 뺀 수 (seed 0 과 비교), z > 3 비율.
- 끝나면 멈춘다. 추가 실험은 시작하지 않는다. 커밋·푸시·삭제하지 않는다.

## test
- 계산하지도 읽지도 않는다. FT 는 `--no_test`. SSL 은 `--ssl_only` (FT·probe 없음). 로그에서 `test|tst` 줄을 뺀다.

## 미리 적는 위험
- 두 seed 로 하는 판정이라 seed 하나가 크게 흔들리면 결과가 갈린다. 기준 1 은 두 seed 모두 > 0 을 요구해 이를 일부 막는다.
- K4 seed 0 인코더는 SSL 을 중간에 재개했지만 seed 1·2 는 아니다 (y14·y16 기록). seed 1·2 판정에는 영향 없음.
- seed 0 참고값을 보고 정한 실험이라, 같은 라벨 묶음 (label_seed 0) 의 val 에 대한 선택 편향이 남는다. 통과해도 결론은 "다른 라벨 묶음으로 확인할 가치 있음" 까지다.
- z 파일을 새로 만든다. 검사 2 에서 seed 0 을 그대로 재현하지 못하면 멈춘다.
- die_sep 디코더 때문에 SSL 이 K4 보다 약간 느리다 (seed 0 epoch 124 s).
