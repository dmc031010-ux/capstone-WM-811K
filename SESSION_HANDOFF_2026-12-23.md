# Wafer SSL 실험 인수인계 (2026-12-23)

## 작업 위치
- 저장소: `capstone-WM-811K`
- 브랜치: `feat/hanbandoche`
- 설정된 원격: `origin` (`https://github.com/dmc031010-ux/capstone-WM-811K.git`)
- 기본 조건: WM-811K 96×96 9-class, `frac=0.05`, `seed=0`, ResNet-18, `exact_ver3_simclr_ft` 90 epoch

## 이전 세션이 한 일
ResNet-18 백본과 downstream fine-tuning 조건을 고정하고, synthetic defect generator(δ), hard negative(HN), Twin 쌍 반발 설계를 단일 변수 중심으로 비교했습니다. M1–M10 및 M8a/M8b 결과가 `results/`에 있습니다. Part 1/2의 BC, Die-Grain, HN, 분류 보조 손실 ablation 결과도 함께 포함했습니다.

## 현재 최고 후보: M6
`E23 + Dual-View Linear/Collinear Sym-HN 0.80`
- Val Macro F1: **0.8481** (실험군 최고)
- Val Scratch F1: 0.6794; S→none / none→S: 17 / 33
- Test Macro F1: **0.8705** (argmax 0.8705; tuned 0.8707)
- Test Scratch F1: **0.7143**; S→none / none→S: 14 / 37
- Size-stratified Test: Small 0.8388, Large 0.7988
- 결과 원본: `results/d_m6_lin_sym_hn_resnet18_p0.05_s0_eval.json`

현재 결과 중 Val Macro F1이 가장 높아 M6를 우선 후보로 둡니다. 단일 seed/label fraction 결과이므로 최종 일반화 주장은 추가 seed 검증 후 결정해야 합니다. 비교 전체는 `results/resnet18_delta_optimization_summary.json`에서 확인하세요. Part 1/2 요약은 `results/resnet18_part1_independent_ablation_summary.json`, `results/resnet18_part2_abcd_ablation_summary.json`, `results/resnet18_part2_baselines_ver3ft.json`입니다.

## 관찰된 설계 결론
1. HN은 clean view와 HN view에 대칭적으로 주입하는 편이 single-view보다 안정적이었습니다. M6가 M10보다 none→Scratch 오탐이 적었습니다(37 vs 81, test).
2. Scratch 생성 비율을 과도하게 높인 M8a/M9는 Scratch miss를 줄이는 이득이 유지되지 않았습니다. 기본 6종 균형에 M6 HN을 결합한 쪽이 더 좋았습니다.
3. ResNet-18에서 12×12 Loc 보조 항(M5)과 3-Term Cross-View Twin(M8b)은 각각 해당 비교 기준보다 Val Macro F1을 낮췄습니다.
4. wafer size별 지표를 계속 확인해 크기/lot shortcut 가능성을 점검합니다.

## 파일 안내
- `scripts/run_hybrid_ssl.py`: H1 hybrid SSL 구현 및 M-series defect/HN/Twin 옵션
- `scripts/eval_ver3_ft.py`: ver3 fine-tuning 평가 registry (No-SSL 항목 포함)
- `results/d_*.json`: M-series 개별 검증 결과
- `results/p1_*.json`, `results/p2_*.json`: 독립 요소 및 조합 ablation 결과
- `results/resnet18_*summary*.json`: 세션의 집계 결과

## 다음 작업 제안
1. M6 설정을 고정하고 seed 1/2를 추가 실행해 평균/분산 및 Scratch 혼동을 확인합니다. 각 비교에서 한 원칙만 바꿉니다.
2. 비교할 때 Val Macro F1을 우선하고 Test Macro F1, Scratch F1, S→none, none→S 및 Small/Large 지표를 함께 기록합니다.
3. 완료된 학습/benchmark 뒤 프로젝트 지침의 MLflow sync 명령을 실행합니다.
4. 모델 체크포인트는 캐시에만 두고 Git에는 추가하지 않습니다.

## 재현 환경 유의점
프로젝트 `AGENTS.md`에 따라 Python은 `C:\Users\HoMe\miniconda3\python.exe`, cache는 `F:\umm_export\umm_models\wafer_cache`를 사용합니다. RTX 4060 8GB에서는 GPU 학습을 동시에 하나만 실행합니다. 전체 M-series 커맨드와 상세 로그는 원래 Orca transcript에 있었지만, 여기에는 재개에 필요한 조건과 결과 결론을 요약했습니다.
