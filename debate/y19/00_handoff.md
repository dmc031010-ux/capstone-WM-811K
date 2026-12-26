# y19 인계 (2026-12-27): 불량 칩 점구름 모델, 1단계

사용자가 이 실험을 동료에게 넘기기로 해서 구현 도중에 멈췄다. 고정값·판정 기준은 y19 작업 지시문을 따른다 (이 폴더에는 지시문이 없으니 사용자에게 받을 것).

## 상태
- 코드 초안까지만 있다. 학습 전 검사, 본 학습, 01–07 문서, 큐, 판정 스크립트는 없다. 결과 수치도 없다.

## 파일
- `code/`: worktree `C:/Users/annan/umm_y19` (브랜치 `y19points` @ `cf81fb0`) 의 `scripts/` 에 있는 새 파일 3개의 복사본. 실행하려면 그 커밋의 `scripts/` 에 둔다.
  - `y19_points.py`: 맵 → 불량 칩 점. 실행 완료.
  - `y19_pointnet.py`: EdgeConv 모델. **정상 동작 미확인** (아래 메모리 문제).
  - `y19_ft.py`: 학습·평가·저장. **학습을 실행해 본 적 없음**.
- 함께 필요한 `eval_ver3_ft.py`, `m6v_ft_only.py` 는 `umm_y16` 것 그대로 (수정 없음): `debate/y16/y16_code_vs_cf81fb0.patch`.
- `y19_mem.py`: 메모리·시간 측정 (`python y19_mem.py 16`). 경로가 이 PC 기준으로 적혀 있다.
- 점 파일은 바이너리라 커밋하지 않았다. 이 PC 의 `runs/y19/points_lab0_p0.05.npz` 를 쓰거나 다시 만든다 (약 6초):
  `python -X utf8 scripts/y19_points.py --cache <wafer_cache> --out runs/y19/points_lab0_p0.05.npz`
  라벨 5% 6,919장 + val 17,295장, 점 2,542,242개. test 행은 들어 있지 않다.

## 확인한 것
- K4 두 개를 0.5씩 합친 macro (last): s0+s1 0.8561, s1+s2 0.8630, s2+s0 0.8515. 지시문과 같다.
- 불량 칩 수: 중앙값 85, 최소 7, 512개 초과 라벨 0.82% / val 0.71%, 17개 미만 약 0.1%.

## 막힌 문제: GPU 메모리 (4 GB)
- k=16, batch 256 에서 메모리 부족. 블록별 gradient checkpointing 을 넣은 뒤에도 CUDA 오류로 실패했다. 이때의 실패 위치와 배치당 점 수는 확인하지 못했다.
- 남은 방법: 층 단위 checkpointing. 안 되면 지시문이 허용한 k=8 을 세 seed 에 똑같이 쓰고 03 에 적는다. 배치는 줄이지 않는다.

## 주의
- 격자라서 거리가 같은 이웃이 많다. 점 순서가 결과를 바꾸지 않게, 모델 안에서 점을 (웨이퍼, x, y) 로 정렬한 뒤 안정 정렬로 이웃을 고른다. 순서·padding 불변 검사는 아직 하지 않았다.
- checkpoint 재계산 때 BatchNorm 이동 통계가 두 번 갱신되지 않게 했다. 켠 것과 끈 것 (`EdgeConv.ckpt`) 이 같은지는 검사하지 않았다. `y19_pointnet.py` 주석의 "y19_precheck 에서 비교" 는 예정이었고 그 파일은 없다.
- 유효 칩 수는 되돌린 격자에서 센다. y18 은 `dies` 파일 값이라 96 을 넘는 웨이퍼에서만 다르다.
- 이 PC 에서 `python` 은 torch 없는 miniconda 다. `C:/Users/annan/AppData/Local/Programs/Python/Python311/python` (torch 2.5.1+cu121) 을 쓴다.
- y18 때 시스템 메모리 부족으로 백그라운드 큐가 강제 종료된 적이 있다.
