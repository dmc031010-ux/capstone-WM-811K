# 01 계획: y14 = k13.4 + 불량 칩 가려내기 (`--die_sep`), seed 0 탐색 (5%, val 만)

이름: 전에 y14 로 부르던 "같은 결함·다른 배경" 은 실행 전에 폐기했고, 이제 y14 는 이 실험이다.

## 가설
k13.4 는 결함 위치를 6×6 칸으로 거칠게만 배운다. 불량 픽셀마다 "그려 넣은 결함" 인지 "우연한 불량" 인지 구별하게 하면, 불량이 많은 (지저분한) 웨이퍼에서도 Scratch 를 더 잘 찾는다.
- 아이디어 출처 (사용자 제공): 가짜 지진 목록으로 여진과 배경 지진을 구별하는 학습 (arXiv 2504.08052). 논문 내용은 이 계획에서 따로 확인하지 않았다.

## 진행 순서
- 지금: worktree·코드·01·Codex 비판 (02)·답변 (03) 까지. GPU 를 쓰는 검사와 학습은 y13 이 완전히 끝난 뒤.
- y13 끝 → 학습 전 검사 (`y14_precheck.py`) 실행 → 결과를 03 에 추가 → y13 결과와 함께 사용자 승인 → 04 → 학습.

## 코드 (worktree `C:/Users/annan/umm_y14`, 브랜치 `y14diesep` @ `b5fe8ef` + `run_k13_ssl_label_seed.patch`)
- 다른 worktree 는 수정하지 않음. `scripts/run_k13_ssl.py` 만 수정 (`git status`: ` M scripts/run_k13_ssl.py`).
- `--die_sep` (기본 꺼짐), `--die_sep_z` (켜면 파일이 있어야 함, 없으면 종료), `--die_sep_weight` (기본 0.5, 바꾸지 않음). `--mode synth_hn` 에서만 허용.
- 꺼져 있을 때: 새 모듈을 만들지 않고 학습 경로도 그대로. 수정 전 코드와 달라진 줄은 `SynthSSLModel.forward` 의 변수 이름 두 줄 (`h1 = layer1`, `h = layer2`, 계산 동일) 과 모델 생성 줄 (`use_die_sep` 인자 추가) 뿐.
- 입력·7종 분류·6×6 위치 과제: k13.4 그대로 (`inject_synthetic_defects` 수정 없음).
- 디코더 (`SynthSSLModel(use_die_sep=True)`, FT 때 버림): `InpaintSSLModel` 의 연결 방식.
  - layer4 → 1×1 conv 128, layer3 → 1×1 conv 128 + 위 단계 bilinear 업샘플, layer2 → 1×1 conv 128 + 위 단계.
  - 24×24 로 bilinear 업샘플 + layer1 → 1×1 conv 64 와 이어 붙임 → 3×3 conv 64 → BN → ReLU → 1×1 conv 1 → 24×24 logit → bilinear 96×96. 픽셀마다 logit 1개.
- 정답 (`die_sep_loss`): 모델 입력 `x_in_raw` 에서 **불량 픽셀 (값 2) 만**.
  - `actual_mask` (회전·뒤집기 뒤에 새로 1→2 로 바꾼 합성 결함 픽셀) 면 1.
  - 나머지 불량은 0: 원래 불량, 배경 노이즈 (`add_grain_matched_noise`), 방해꾼 (hard-negative 짧은 선·점).
  - 합성 픽셀이 8개 미만이라 Clean 으로 바뀐 웨이퍼 (`invisible`) 는 `actual_mask` 가 지워지므로, 그 픽셀도 0 이 된다 (k13.4 의 분류 라벨과 같은 처리).
  - 합성은 회전 뒤에 일어나므로 `actual_mask` 와 입력은 같은 좌표계 (검사로 확인).
- 손실: 웨이퍼마다 결함 픽셀 BCE 평균과 우연 픽셀 BCE 평균을 따로 구해 평균. 한쪽만 있으면 그쪽만. float32.
  - 불량 픽셀이 없는 웨이퍼, `z_seed0_subset.npz` 에서 z > 3 인 배경은 이 손실에서만 뺀다 (분류·위치 손실에는 그대로 들어감). 제외는 die_sep BCE 항에서만이며, 제외 웨이퍼도 디코더 forward (BatchNorm 통계 포함) 는 거친다 (03 C4 에서 명시).
  - 남은 웨이퍼 평균. 총손실 = k13.4 손실 + 0.5 × die_sep 손실.
- 기록: epoch 마다 die_sep 손실, 사용 웨이퍼 수, z 로 뺀 수. 결과 JSON 에 `die_sep`, `die_sep_z`, `die_sep_weight`.
- z 파일: y12 에서 만든 `C:/Users/annan/wafer_cache/ver3/clean_bg/z_seed0_subset.npz` (같은 SSL 인덱스, seed 0). h 또는 w > 96 인 웨이퍼는 z 가 없어 (NaN) 빼지 않는다. SSL 10만 장 중 z > 3 은 약 22%.

## 학습 전 검사 (`y14_precheck.py`, y13 뒤 실행, 실패하면 중단)
1. **옵션 끔 = 수정 전**: 수정 전 파일을 `git show HEAD` + label_seed 패치로 복원해 임시 모듈로 부른다. SSL 384장 (3 step) 으로 `pretrain_k13` 1 epoch 을 수정 전·수정 후 (끔) 에서 같은 seed, 결정적 cuDNN 으로 돌린다. 손실 통계와 인코더 가중치를 비교한다 (수정 전 코드를 두 번 돌려 잡음 하한도 잼). 켬도 같은 조건으로 한 번 돌려 동작만 확인.
2. **정답**: 200 배치 (25,600장) 에서 정답 1 픽셀이 모두 입력 값 2 인지, 웨이퍼 밖에 없는지. 그림 8장 (`y14_examples.png`: 입력 / 빨강 = 결함, 파랑 = 우연).
3. **64장 외우기**: z > 3 아닌 고정 배치 64장, 전체 손실 300 step. die_sep 손실 ≤ 0.2 (균형 BCE 찍기 0.69) 면 통과. eval 모드 균형 정확도도 기록.
4. **빠지는 비율, 시간**: z > 3 으로 빠지는 비율, 불량 픽셀이 없어 빠지는 비율, 결함 / 우연 픽셀 비율 (합성 클래스별). step 시간 → epoch·SSL 예상 시간.
5. 기존 코드 수정 범위: worktree 에 ` M scripts/run_k13_ssl.py` 만.

## 실행 (seed 0 만, 사용자 승인 후)
1. SSL + 기존 경로 FT (참고) — `run_k13_ssl.py` 는 SSL 뒤 frozen probe·기존 경로 FT 도 돌린다 (y12 와 같음):
   ```bash
   python -X utf8 -u scripts/run_k13_ssl.py --mode synth_hn --die_sep --die_sep_z "$C/ver3/clean_bg/z_seed0_subset.npz" \
     --cache "$C" --dies "$C/wm811k_shapes_dies.npy" --runs "$U/runs" --seed 0 --label_seed 0 \
     --ssl_subset "$C/ver3/runs/resnet18/p0.05/seed0/ssl_subset_random.npy" \
     --enc_path "$C/ver3/runs/resnet18/p0.05/seed0/y14_diesep_lab0_e50.pt" \
     --ssl_epochs 50 --ft_epochs 30 --ft_dir_suffix _y14_diesep_lab0 --out "$U/runs/y14/y14_diesep_lab0_s0_full_eval.json"
   ```
   배치 128 (기본), 나머지 K4 와 같음. `--ft_dir_suffix` 로 기존 k13.4 FT 폴더와 겹치지 않게 함.
2. 판정용 FT:
   ```bash
   python -X utf8 -u scripts/m6v_ft_only.py --cache "$C" --dies "$C/wm811k_shapes_dies.npy" \
     --enc_path "$C/ver3/runs/resnet18/p0.05/seed0/y14_diesep_lab0_e50.pt" --frac 0.05 --seed 0 --label_seed 0 \
     --ft_epochs 90 --tag y14_e_lab0 --out "$U/runs/y14/y14_e_lab0_s0_eval.json"
   ```
3. 배경 바꾸기 시험 (진단): `bg2_y14.py` (`%TEMP%/err_an/bg2.py` 복사본 `bg2.py` 에서 비교 모델 목록 한 줄만 K4 FT s0 / y14 FT s0 로 바꿈).
- 시간: 검사 뒤 확정. K4 SSL epoch 약 121–126 s 에 디코더 비용이 더해진다 → SSL 약 2 시간 + frozen·기존 FT 15 분 + 판정용 FT 14 분 + 배경 시험 수 분.
- 로그: `runs/y14_queue.log`, `runs/y14_ssl_s0.log`, `runs/y14_e_s0.log` (`grep -v -iE "test|tst"`).

## 확인
- 실행 전:
  - 인코더 `y14_diesep_lab0_e50.pt`·`.ckpt` 없음 (있으면 중단).
  - 출력 JSON·FT 폴더 없음.
  - z 파일·SSL 인덱스 존재, 충전기·GPU.
- 실행 후:
  - 로그에 `die_sep ON ... z>3 in subset=…/100000`, epoch 50 완료, 재개 여부 기록.
  - JSON `die_sep` true, `label_seed` 0.
  - FT `missing=2, unexpected=0`, `n_labeled=6919`, history 1–90, 인코더 경로 일치.
- test: 읽지 않음. 집계는 `ft.history`·`ft.val.all` (그리고 칩 수 구간은 `ft.val.small_lt1200`·`large_ge1200`) 만.

## 판정 (실행 전 고정, `runs/m6verify/K4_e_lab0_s0_eval.json` 과 비교, 모두 만족하면 3 seed 확인으로)
1. 61–90 평균 val macro 차 ≥ +0.005 (K4 0.8144)
2. best val macro 차 ≥ −0.005 (K4 0.8450)
3. 61–90 평균 Scratch 차 ≥ 0 (K4 0.577)
- 미달이면 멈추고 보고. 결과를 본 뒤 가중치나 기준을 바꾸지 않는다. 결과는 "seed 0 탐색값".

## 함께 보고 (판정에 쓰지 않음)
- 배경 바꾸기 시험: K4 와 y14 (FT 후) 를 같은 이미지로, Scratch·Edge-Loc·Loc 을 조용한·중간·지저분한 배경별로. 5% 밖 train 라벨을 쓰는 진단이라 학습·설정 선택에 쓰지 않음.
- 칩 1,200개 미만 / 이상 웨이퍼의 val Scratch 재현율 (best 체크포인트 혼동 행렬).
- 5개 소수 클래스 F1 (best, 61–90), none→Scratch, Scratch→none.
- 한계: seed 하나, K4 seed 0 은 SSL 을 중간에 재개함.

## 실패 위험
1. **지름길**: 디코더가 layer1 연결로 국소 질감만 보고 풀 수 있다. 합성 결함은 grain 에 맞춰 칸을 채우고, 노이즈도 grain 을 맞추지만 모양 (덩어리·선 vs 흩뿌림) 이 다르다. 국소 모양만으로 풀리면 pooled 표현 (FT 가 쓰는 것) 에는 득이 적을 수 있다.
2. **라벨 잡음**: z ≤ 3 배경에도 진짜 결함 (특히 짧은 Scratch) 이 있으면 "우연" 으로 학습된다. 이는 Scratch 를 배경으로 밀어낼 수 있다 (가설과 반대 방향).
3. **방해꾼과의 충돌**: hard-negative 짧은 선은 "우연" 이다. 합성 Scratch 의 끊긴 짧은 조각과 국소적으로 비슷해, 디코더가 길이·연속성을 써야 한다. 이것이 의도이지만 실패하면 Scratch 픽셀 예측이 흔들린다.
4. 합성 픽셀이 8개 미만인 웨이퍼는 그린 픽셀도 "우연" 이 된다 (소수, 분류 라벨과 일관).
5. 비교 기준 K4 s0 의 SSL 은 epoch 24 에서 RNG 복원 없이 재개됐다.
