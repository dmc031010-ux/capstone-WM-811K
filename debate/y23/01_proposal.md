# 01 제안: y23 = SimCLR 에도 부분 균형 샘플링 (power 0.5) 을 적용해 K4 와 다시 비교 (5%, val 만, 파인튜닝만)

사용자 지시문이 승인 (04) 이다. 고정값과 판정 기준은 바꾸지 않는다.

## 질문과 배경
- **질문:** 두 인코더에 같은 파인튜닝 (warmcos + power 0.5) 을 줘도 K4 가 SimCLR 보다 높은가?
- y21 에서 K4 에만 power 0.5 를 적용해 비교가 불공평해졌다. 이를 맞추는 확인 실험이고 새 방법이 아니다.
- 이전 차이 (power 0, warmcos, 61–90 macro, K4 − S): 묶음 0 / 1 / 2 = +0.016087 / +0.019236 / +0.018046.
- 저장된 마지막 epoch 확률에 `0.5 × log(라벨 비율)` 보정을 하면 S 도 약 +0.008 올랐다 (지시문의 수치). 그래서 S 도 오를 것으로 예상한다.

## 실행 (9회)
- 팔 **SA** = SimCLR 인코더 + power 0.5. 라벨 묶음 0, 1, 2 × seed 0, 1, 2.
- 인코더 `wafer_cache/ver3/runs/resnet18/p0.05/seed{s}/simclr_random_cut_e50.pt`. y16·y20 의 S 와 같은 파일이다.
- 코드 `C:/Users/annan/umm_y21` 을 수정 없이 쓴다 (해시 3개 확인). `--frac 0.05 --ft_epochs 90 --schedule warmcos --no_test --save_extra --sample_pow 0.5`, `--shrink` 없음. y21-A 와 다른 것은 인코더, tag, 출력 경로뿐이다.
- 출력 `runs/y23/SA_lab{L}_s{s}_eval.json`, 로그 `runs/y23_queue.log`. 큐 `y23_queue.sh` 는 `y21_queue.sh` 의 복사본이다 (충전기 대기, 사후 확인, `.done`, 끊김 처리 같음). 끊긴 회차만 처음부터 다시 하고, 같은 회차가 두 번 끊기면 멈추고 보고한다.
- 결과 값을 보고 멈추거나 설정을 바꾸지 않는다.

## 학습 전 검사 (`y23_precheck.py`, all_ok true)
코드·인코더·라벨 묶음 해시, 인코더 경로가 y16·y20 의 S 와 같음, y21-A 9회의 조건, 출력 없음, 로드 결과 (`missing=2, unexpected=0`). SA 와 y21-A 의 샘플 순서·회전 난수가 같음 (2 epoch, 묶음·seed (0,0), (1,1), (2,2)).
집계 `y23_verdict.py`: selftest 통과. SA 자리에 S 를 넣은 코드 시험에서 S·K4·KA 값이 y20·y21 보고와 같았다.

## 판정 (고정, 같은 묶음·seed 끼리, 반올림 전)
KA = y21-A (`runs/y21/A_lab{L}_s{s}_eval.json`, 다시 돌리지 않음). 차이 = KA − SA.
1. 61–90 macro 차: 세 묶음 각각의 3 seed 평균 > 0
2. 61–90 macro 차: 9쌍 평균 ≥ +0.008 (y20 과 같은 기준)
3. 61–90 Scratch F1 차: 세 묶음 각각의 3 seed 평균 > 0
- **유지됨**: 1–3 모두 만족. **부분 유지**: 전부는 아니지만 1 은 만족. **유지 안 됨**: 1 미달.
- 경보 (판정과 별개): 소수 5개 클래스 (Near-full, Donut, Random, Scratch, Loc) 의 9쌍 평균 차가 −0.03 보다 낮으면 적는다 (61–90 기준, best 는 참고).

## 보고 (`05_result.md` → Codex 06 → 07)
- 첫 표: 묶음×seed 별 SA, KA, 차이 (best, 61–90 평균, SD, 마지막 epoch)
- 2×2 표: {S, K4} × {power 0, 0.5} 의 9회 평균 ± SD (macro, 클래스별 F1). power 0 은 y16·y20.
- power 0.5 로 S 와 K4 가 각각 오른 정도와 그 차이 (판정 없이 관찰만)
- 네 조합의 마지막 epoch 오류 수 (none→결함, 결함→none, 결함끼리), 결함 전체 정밀도·재현율
- 네 조합의 가장 큰 불량 덩어리 크기별 재현율 (15칩 미만, 15–30, 30 초과), 같은 격자와 분모

## 한계
- 9쌍은 인코더, 라벨 묶음, val 을 공유해 독립이 아니다.
- S 와 K4 는 사전학습 배치와 step 수가 다르다 (256·19,500 / 128·39,050). 차이를 합성 Scratch hard negative 만의 효과라고 쓰지 않는다.
- power 0.5 는 같은 val 에서 얻은 아이디어다. test 는 쓰지 않는다.

끝나면 멈춘다. SimCLR 배치 128 실험은 시작하지 않는다.
