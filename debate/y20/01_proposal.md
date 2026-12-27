# 01 제안: y20 = 라벨 묶음 1, 2 에서 K4 vs SimCLR (S), warmcos 공통 FT (5%, val 만, SSL 없음)

## 질문과 배경
- **질문: 라벨 묶음 0 에서 본 K4 > S 가 warmcos 에서 다른 라벨 묶음에도 유지되는가?**
- 고정 lr 에서는 묶음 0, 1, 2 의 9쌍 모두 K4 가 높았다 (`debate/label-subset/05_result.md`, 61–90 macro 차 묶음 평균 +0.0288 / +0.0195 / +0.0429).
- warmcos 는 묶음 0 만 했다 (y16). 61–90 macro 차 +0.0176 / +0.0133 / +0.0173.
- 새 방법이 아니라 확인 실험이다. y19 (점구름) 는 GPU 메모리 부족으로 학습하지 않고 종료했고, 만든 파일은 그대로 둔다.

## 실행 (12회, `y20_queue.sh`)
- 코드: `C:/Users/annan/umm_y16/scripts/m6v_ft_only.py` (`b4efe8d4…11eb`), `eval_ver3_ft.py` (`ca4b6946…a4bd`) 수정 없이. 큐가 시작할 때 해시 2개를 확인한다.
- label_seed 1, 2 × seed 0, 1, 2 × {S, K4}. 순서: label_seed → seed → S, K4 (짝이 연달아 끝남).
- 인코더 (`wafer_cache/ver3/runs/resnet18/p0.05/seed{s}/`): S = `simclr_random_cut_e50.pt`, K4 = `k13_4_lab0_e50.pt`. y16 과 같은 파일, seed 를 짝지음. K4 SSL 은 라벨을 쓰지 않으므로 라벨 묶음이 바뀌어도 같은 인코더를 쓴다.
- 옵션은 y16 과 같음: `--frac 0.05 --ft_epochs 90 --schedule warmcos --no_test --save_extra`. 바꾸는 것은 `--label_seed`, `--tag {S,K4}_wc_lab{L}`, `--out runs/y20/{S,K4}_wc_lab{L}_s{s}_eval.json`.
- `python` 은 이번 PATH 에서 torch 없는 miniconda 라, y16 때 쓴 Python311 (torch 2.5.1+cu121) 을 경로로 명시한다.
- 로그 `runs/y20_queue.log`, `runs/y20_{arm}_lab{L}_s{s}.log` (`test|tst` 줄 제외). 회당 약 14분, 약 2시간 45분.

## 확인
- 실행 전 (`y20_precheck.py`): 인코더 6개의 sha256·수정 시각이 `runs/label_subset/inputs_manifest.json` 과 같음, y16 S·K4 JSON 의 `enc_ckpt` 와 같은 경로이고 수정 시각이 y16 실행보다 앞섬. 라벨 묶음 1, 2 가 6,919장이고 인덱스 해시가 이전과 같음 (`16e1693da310…`, `2afd667cdad7…`), val 과 겹치지 않음. `runs/y20/` 과 로그가 없음 (모델 파일도 이 새 폴더에 저장되므로 기존 파일을 덮어쓰지 않음).
- 실행 뒤 (매 회): y16 큐와 같음 (exit 0, `missing=2, unexpected=0`, `n_labeled` 6919, `label_seed`=L, `seed`, history 1–90, 인코더 경로, warmcos, `no_test`, test 필드 없음, 파일 존재) + `lr_end` 90개가 y16 같은 팔·seed 와 완전히 같음.
- 중단: 끝난 결과는 두고 끊긴 회차만 새 로그 (`_r2`) 로 처음부터 다시 한다. 결과 값을 보고 재실행을 정하지 않는다. 같은 회차가 두 번 끊기면 멈추고 보고한다. 끊긴 회차의 중간 모델 파일은 같은 이름으로 다시 저장된다.

## 판정 (고정, 같은 라벨 묶음·seed 끼리 K4 − S, 반올림 전 값, 묶음 1·2 만)
1. 묶음 1 과 2 각각: 61–90 평균 macro 차의 3 seed 평균 > 0
2. 6쌍 전체: 61–90 평균 macro 차의 평균 ≥ +0.008 (묶음 0 에서 본 차이의 약 절반)
3. 묶음 1 과 2 각각: 61–90 평균 Scratch F1 차의 3 seed 평균 > 0 (history 에 저장된 4자리 값의 평균)
- **유지됨**: 1–3 모두 만족. **부분 유지**: 전부는 아니지만 1 은 만족. **유지 안 됨**: 1 미달.
- 경보 (판정과 별개): 소수 5개 (Near-full, Donut, Random, Scratch, Loc) 의 6쌍 평균 차가 −0.03 보다 낮으면 적는다. 지시문에 지표가 정해져 있지 않아 61–90 평균과 best 둘 다 본다.

## 보고 (`05_result.md` → Codex 06 → 07, 그리고 멈춤)
- 첫 표: 묶음 0 (y16), 1, 2 × seed 별 S, K4, 차이 (best, 61–90, SD, 마지막 epoch).
- 논문용 표: 묶음별 3 seed 평균, 전체 9개 평균 ± SD (표본 SD, ddof=1), 클래스별 F1.
- 9쌍 중 K4 가 높은 수, 고정 lr 차이와 warmcos 차이를 나란히.
- 묶음 0 은 앞선 선택에 쓰였으므로 묶음 1, 2 만의 결과를 따로 적는다.

## 미리 적는 한계
- 9쌍은 인코더 3쌍과 라벨 묶음 3개를 공유하므로 서로 독립이 아니다. ± SD 는 서술용이고 표준오차나 신뢰구간이 아니다.
- S 와 K4 는 사전학습 배치와 step 수가 다르다 (256·19,500 / 128·39,050). 차이를 사전학습 과제만의 효과로 볼 수 없다.
- 묶음 1·2 도 고정 lr 결과를 이미 본 묶음이고, val 은 모든 실험이 공유한다. 새 웨이퍼에서의 확인이 아니다. K4 seed 0 의 SSL 은 24 epoch 에서 RNG 복원 없이 재개한 것이다.
- test 행은 학습·추론·평가에 쓰지 않는다 (`--no_test`, 공용 `WM811K` 의 전체 캐시 로드는 이전과 같음). 고정 lr JSON 은 `ft.history`·`ft.val` 만 읽는다.
