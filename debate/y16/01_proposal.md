# 01 제안: y16 = 공통 FT 학습률 스케줄 (warmup + cosine), 5%, val 만, SSL 없음

## 배경
- y11b (warmup + cosine 만 바꾼 팔) 는 ver8 인코더 (y9.2a 계열, Frangi 채널) FT 에서 같은 seed 짝 기준 61–90 평균 +0.0382 [+0.042 +0.039 +0.034], 후기 SD 0.0290 → 0.0064 였다 (`debate/y11/05_result.md`). y11 05 해석 1: "이 개선의 대부분은 스케줄만으로 얻어진다".
- **K4 에 적용한 적이 있는지 확인:** 없다. warmup + cosine 기록은 `runs/resnet18/p0.05/seed{0,1,2}/y11{a,b,c}_ssl50_ft30/metrics.json` (ver8 인코더) 뿐이고, K4·S 의 공통 FT (`umm_m6/scripts/m6v_ft_only.py` → `eval_ver3_ft.run_ver3_ft_one`) 는 고정 학습률이다 (코드 주석 "constant LR (cosine=False, warmup=0)").
- 스케줄은 새 방법이 아니다. 고정 lr FT 는 후반 val 이 크게 흔들려 (K4 s0 61–90 SD 0.0217, ep 75 0.7457) y14·y15 같은 비교의 61–90 판정이 소수 epoch 에 좌우됐다 (y14 05, y15 06 R1). 이 실험은 **평가 기반을 안정시키는 실험**이다.

## 코드
- 새 worktree `C:/Users/annan/umm_y16` (브랜치 `y16sched` @ `umm_m6` HEAD `cf81fb0`). `umm_m6` 의 커밋 안 된 FT 스크립트 2개를 복사 (복사 직후 sha256 이 고정값과 같음: `m6v_ft_only.py` `6948fa30…7c7d`, `eval_ver3_ft.py` `219aee2a…cd11`). `umm_m6` 는 건드리지 않음.
- `eval_ver3_ft.run_ver3_ft_one` 에 `schedule ∈ {const, warmcos}` (기본 const), `no_test`, `save_extra` 인자. `m6v_ft_only.py` 에 `--schedule`, `--no_test`, `--save_extra`.
- warmcos = `make_warmcos_lambda(steps, epochs, warmup_epochs=5)`: `wafer/selfsup.py::finetune` 의 y11 식과 같음. step 단위, 앞 5 epoch (140 step) 0.1 → 1 선형, 이후 cosine 으로 0.05 까지 90 epoch 에 한 번. `LambdaLR`, optimizer step 마다 `sched.step()`. warmcos 일 때만 history 에 epoch 끝 lr (`lr_end`) 기록.
- 그 외는 그대로: 배치 256, AdamW 1e-3, wd 3e-4, 회전만, BalancedSampler power 0, smoothing 없음, flat head, best = val macro.
- `--no_test`: 학습 뒤 test 추론·집계를 하지 않는다 (반환 JSON 에 test 필드 없음). 항상 켠다.
- `--save_extra`: 마지막 epoch 모델 `ver3ft_<name>_s<seed>_last.pt`, val 예측 확률 `…_valprobs.npz` (best, 마지막, val 인덱스, best epoch), 마지막 epoch val 집계 `last_val`.

## 학습 전 검사 (`y16_precheck.py`, 실패하면 중단)
1. const = 기존 코드: 결정적 cuDNN, 같은 seed, K4 s0 인코더, 2 epoch (56 step). 손실 앞 30 step·전체, best 가중치 비교. 기존 코드는 학습 뒤 test 추론을 하므로 test 인덱스로 `predict_probs` 를 부르는 순간 예외로 멈춘다 (test 계산 없음).
2. lr: y11 식 (selfsup.py 의 세 줄이 소스에 있는지 확인 + 복사본) 과 epoch 1, 5, 45, 90 의 첫·끝 step 에서 같은지, 90 epoch 설정 optimizer 의 실제 lr.
3. warmcos 2 epoch 시험: NaN 없음, 저장 파일 있음, test 필드 없음.
- 결과: **all_ok true** — const 손실 56 step 최대 차 0, best 가중치 최대 차 0, 기존 코드는 test 호출 직전에 멈춤. lr 최대 차 0 (epoch 1 첫 step 1.0e-4, 5: 8.2e-4, 45: 5.86e-4, 90: 5.03e-5). warmcos 2 epoch 손실 2.335 → 0.566, 유한, 파일 저장, test 필드 없음.

## 실행 (`y16_queue.sh`): warmcos FT 7회, label_seed 0, 90 epoch, `--no_test --save_extra`
1. K4 seed 0, 1, 2  2. S seed 0, 1, 2  3. y14 seed 0 (참고)
- 인코더는 기존 const JSON 의 `enc_ckpt` 를 그대로 (K4·S: `runs/m6verify/*_e_lab0_s*_eval.json`, y14: `runs/y14/y14_e_lab0_s0_eval.json`). 모두 존재 확인.
- 출력 `runs/y16/<arm>_wc_lab0_s<seed>_eval.json`, 로그 `runs/y16_<arm>_s<seed>.log`, 큐 로그 `runs/y16_queue.log`. 실행 전 출력 부재·인코더 존재·코드 해시 확인, 충전기 대기 (y14 와 같음). 예상 약 14 분 × 7.

## 판정 (고정, 같은 seed 의 기존 const 결과 대비, 반올림 전 값)
- **A.** K4 가 모두 만족하면 warmcos 를 앞으로의 공통 FT 로 채택:
  1. 61–90 평균 macro 차가 세 seed 모두 > 0, 평균 ≥ +0.015
  2. best macro 평균 차 ≥ 0
  3. best Scratch F1 평균 차 ≥ −0.01
- **B.** warmcos 에서도 K4 > S: 61–90 평균 차가 세 seed 모두 > 0.
- y14 는 K4 seed 0 (warmcos) 과의 차이만 적고 판정하지 않는다.

## 보고
- 05 첫 표: 팔별 best / 61–90 평균 / SD / 마지막 epoch / Scratch, seed 별 차이. 클래스별 F1, none→Scratch·none→Edge-Loc. → 06 Codex → 07, 멈춤.
- test 는 계산하지도 읽지도 않는다 (`--no_test`, 기존 const JSON 은 `ft.history`·`ft.val.*` 만).

## 미리 적는 위험
- 스케줄 끝 lr 0.05× 에서 후반이 안정되는 것은 거의 확실하다. 61–90 평균이 오르는 것이 "더 좋은 모델" 인지 "흔들림 감소" 인지는 best 와 마지막 epoch 를 같이 봐야 한다.
- 기존 const 결과는 test 추론까지 한 JSON 이고, 새 결과는 no_test 라 반환 필드가 다르다. 비교에는 history·val 만 쓴다.
- best 는 여전히 val 최고점 선택이라 선택 편향이 있다.
