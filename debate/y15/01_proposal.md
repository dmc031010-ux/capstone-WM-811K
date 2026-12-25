# 01 제안: y15 = k13.4 + 숨은 불량 찾기 (`--hide_fail`), 5%, seed 0, val 만

## 배경과 위치
- y13 (숨은 불량 찾기 SSL 단독) 은 **판정 C** 였다: best 0.8263, 61–90 0.7908, Scratch (best) 0.484 (K4 는 0.8450 / 0.8144 / 0.623).
- 다만 K4 + y13 단순 평균 앙상블이 val 0.8575 였다. 이 값은 같은 val 로 고른 두 체크포인트의 평균이라 독립 평가값이 아니고, K4 단독의 val 클래스별 보정도 0.8571 이다 (y13 06 R3).
- **y15 는 이 앙상블 값을 보고 만든 새 탐색 실험이다.** y13 의 결론 (C) 을 뒤집으려는 재시험이 아니다. 두 과제 (k13.4 합성 분류·위치, y13 숨은 불량 찾기) 를 한 인코더에서 같이 배우면 k13.4 를 해치지 않으면서 다른 정보를 더할 수 있는지 본다.
- y14 의 `--die_sep` 은 넣지 않는다 (y14 는 기준 1 미달).

## 방법 (`--hide_fail`, 기본 꺼짐, `--mode synth_hn` 에서만)
코드: worktree `C:/Users/annan/umm_y15` (브랜치 `y15hidesynth` @ `b5fe8ef` + `debate/k13.10-verify/run_k13_ssl_label_seed.patch`). y13 의 `scripts/hidden_fail.py` 를 그대로 복사 (sha256 `32a19517…185bad`, 같음) 해서 `ChipIndex`·`hide_chips`·`hf_nll`·`MIN_HID` 를 import 하고, 디코더는 `HFModel` 의 것을 `SynthSSLModel` 안에 그대로 옮겨 적었다. 수정 파일은 `scripts/run_k13_ssl.py` 하나.

1. 배치 128장마다 `hide_chips` 를 돌리고 (y13 과 같음: 원래 칩 격자, 웨이퍼마다 r ~ U(0.1, 0.7), 불량 칩을 확률 r 로 값 3), 무작위 절반 (`torch.rand(B) < 0.5`) 의 웨이퍼에만 그 결과를 쓴다. 나머지 절반은 원래 맵.
2. `inject_synthetic_defects(..., hide_fail=True)`: `A.rotate` 와 좌우 뒤집기 직후 값 3 위치를 `hid_px` 로 저장하고 1 로 바꾼다. 그 뒤 칩 크기 추정, 배경 노이즈, 합성 결함, 방해꾼은 k13.4 코드 그대로.
3. 7종 분류 (CE) 와 6×6 위치 (BCE + Dice) 손실은 128장 모두에 그대로.
4. 숨김 손실: 인코더 pooled 512 → y13 디코더 (FC 256×6×6 → 업샘플 conv 128/64/32 → 48×48 → bilinear 96) → 후보 = 최종 입력에서 값 1 인 픽셀 전체 → 후보 softmax → 정답 = 아직 값 1 인 숨긴 픽셀의 평균 −log p (float32, `hf_nll`). 숨긴 칩 < 2 이거나 정답 픽셀 0 인 웨이퍼 (숨기지 않은 절반 포함) 는 뺀다. 웨이퍼 단위 평균.
5. 총손실 = k13.4 손실 + 0.2 × 숨김 손실 (`HF_WEIGHT = 0.2` 상수, 인자 없음).
- 저장 인코더는 k13.4 와 같은 형식 (인코더 state_dict 만). 디코더는 버린다.
- `--ssl_only` (y14 와 같음): SSL 뒤 frozen probe 와 기존 경로 FT 를 생략하고 요약 JSON 만 저장.
- 숨기지 않은 웨이퍼와 숨긴 웨이퍼 모두 분류·위치 손실을 받는다. 숨긴 웨이퍼는 원래 불량 일부가 정상으로 보인 상태에서 합성 결함이 들어간다.

## 학습 전 검사 (하나라도 실패하면 학습 안 함) — `y15_precheck.py`
1. 옵션 끔 = 수정 전: 같은 seed 로 합성 배치 5개 직접 비교 + 384장 3 step `pretrain_k13` 의 손실 통계·인코더 가중치 비교 (원 코드 재실행 잡음도 측정).
2. 정답: 200 배치에서 최종 입력에 값 3 없음, 정답 픽셀이 모두 입력에서 1, 숨긴 픽셀이 회전·뒤집기 뒤에도 원래 불량 위치와 맞는지 (같은 난수 상태로 숨기기 전 맵을 회전해 비교), 그림 8장.
3. 64장 외우기 300 step: 분류·위치·숨김 손실이 모두 내려가고 NaN 없음.
4. 참고: 손실에 쓰이는 웨이퍼 비율, 합성·노이즈로 정답에서 빠지는 숨긴 픽셀 비율, 속도.

## 실행
- SSL: `run_k13_ssl.py --mode synth_hn --hide_fail --ssl_only`, 50 epoch, 배치 128, 나머지 K4 와 같음. SSL 인덱스 seed0 `ssl_subset_random.npy`. 인코더 `…/seed0/y15_hidesynth_lab0_e50.pt` (있으면 중단).
- FT: `umm_m6/scripts/m6v_ft_only.py --frac 0.05 --seed 0 --label_seed 0 --ft_epochs 90`, tag `y15_e_lab0`, 출력 `runs/y15/`. umm_m6 해시 확인과 충전기 대기는 `y14_queue.sh` 와 같게. 로그 `runs/y15_queue.log`.

## 판정 (고정, `runs/m6verify/K4_e_lab0_s0_eval.json` 대비, 반올림 전 값)
1. 61–90 평균 val macro 차 ≥ +0.005
2. best val macro 차 ≥ −0.005
3. 61–90 평균 Scratch 차 ≥ 0
- 모두 만족 → "3 seed 로 확인할 가치 있음", 아니면 "미달". seed 0 탐색값.

## 보고
- 05 맨 위 표: S, K4, y13, y14, y15 의 best / 61–90 / Scratch, y15 통과 여부. 클래스별 F1, 소수 5개 평균, none→Edge-Loc. 한계·중단·오류 기록. 06 Codex 검토, 07 최종 정리 뒤 멈춤.
- test 값·필드는 열지 않는다 (로그 `test`/`tst` 줄 제거, `ft.history`·`ft.val.*` 만).

## 미리 적는 위험
- 숨긴 웨이퍼는 불량이 줄어든 맵이라, 분류 과제의 배경 분포가 바뀐다 (원래 불량이 많은 웨이퍼일수록 크게).
- 가중치 0.2 는 고정. 숨김 손실 크기 (≈ 8.6) 가 k13.4 손실 (≈ 3.3 → 0.15) 보다 커서 후반에는 숨김 손실 기울기가 주가 될 수 있다.
- seed 하나, K4 s0 SSL 은 24 epoch 재개 (RNG 복원 없음).
