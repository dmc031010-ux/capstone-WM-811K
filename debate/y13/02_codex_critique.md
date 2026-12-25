## 판정: 수정 후 진행

현재 FT 러너가 test를 실제로 평가하고, SSL의 큰 격자 처리에서 같은 원본 칩의 일부가 입력에 남을 수 있다. 두 경로를 고친 뒤 seed 0 val 탐색을 진행할 만하다.

## 지적

### C1. [심각도: 치명] 현재 FT 명령은 val-only 조건을 위반한다

- **문제** — best 체크포인트는 val macro F1으로 선택한다. 이후 러너가 test 맵을 추론하고 test 라벨로 점수를 계산해 JSON에 저장한다. 로그 필터는 화면 출력만 가린다. 계획에 적힌 FT 명령에는 필수 인자 `--cache`도 빠져 있다.
- **근거** — FT 진입점이 `ds.test`의 die 정보를 넘기고, 평가 함수가 `test_argmax`와 `test_tuned`를 반환한다. [m6v_ft_only.py](C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:25) · [eval_ver3_ft.py](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:140)
- **제안** — 기존 val 체크포인트 선택과 FT 설정을 유지하면서 test 맵·라벨에 접근하기 전에 분기하는 val-only 모드를 사용하라. 실행 명령에 `--cache "$C"`를 명시하고 1 epoch 스모크에서 `ft.history`, `ft.val.all`, best 체크포인트가 생성되는지 확인하라.

### C2. [심각도: 치명] 한 축만 96보다 큰 웨이퍼에서 같은 칩의 정답이 입력에 남는다

- **문제** — 캐시는 축별로 nearest 리사이즈한다. 예를 들어 `h > 96`, `w < 96`이면 행은 다운샘플되지만 열에서는 같은 원본 칩이 여러 픽셀로 복제된다. `ChipIndex`는 어느 한 축이라도 96을 넘으면 두 축 모두 픽셀 단위 ID로 바꾼다. 이 경우 같은 원본 칩의 복제 픽셀을 독립적으로 숨겨, 한 픽셀은 정답이 되고 다른 픽셀은 보이는 불량으로 남을 수 있다.
- **근거** — 실제 seed 0 SSL 인덱스 10만 장에서 한 축이 96 초과이고 다른 축이 96 미만인 웨이퍼는 **3,616장**이었다. 그중 **3,358장**에서 캐시에 복제된 원본 불량 칩 픽셀이 확인됐다. 사전검사는 같은 `ChipIndex`를 기준으로 검사하므로 이 구간의 위반을 잡지 못한다. [data.py](C:/Users/annan/umm_hf/wafer/data.py:19) · [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:60) · [hf_precheck.py](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/hf_precheck.py:48>)
- **제안** — 두 축에 각각 원본 좌표 매핑을 적용하고, 캐시에 나타난 원본 칩 ID를 웨이퍼별로 압축해 마스크를 뽑아라. 검사에서는 리사이즈 공식으로 원본 ID를 독립적으로 만든 뒤, 숨긴 원본 불량 칩과 보이는 원본 불량 칩의 교집합이 0인지 확인하라.

### C3. [심각도: 중요] 균등 후보 대비 손실만으로는 결함의 연속성을 배웠는지 판별할 수 없다

- **문제** — 상대 손실 `< 0`은 테두리나 반경에 확률을 더 주는 것만으로도 달성할 수 있다. 64장 외우기의 eval 상대 손실 `−3.00`은 고정 입력과 마스크를 외운 결과다. 그림도 `keep`을 통과한 표본 중 앞 8장을 보여주므로, 무늬 없는 웨이퍼가 SSL 데이터의 대부분이라는 빈도 주장을 뒷받침하기 어렵다.
- **근거** — 손실은 후보 픽셀 전체의 균등분포를 기준으로 삼고, val 진단은 통과한 표본의 상대 손실만 클래스별로 평균한다. 사전검사 그림은 학습에 사용한 고정 표본에서 생성한다. [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:109) · [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:236) · [hf_precheck.py](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/hf_precheck.py:95>)
- **제안** — 동일한 val 마스크와 후보에서 **웨이퍼 경계·반경·보이는 불량률을 쓰는 단순 기준**과 **보이는 불량까지의 거리를 쓰는 기준**을 먼저 채점하라. y13의 추가 이득을 전체와 Scratch·Edge-Loc에서 각각 보고하라. C2 수정 뒤에도 손실은 칩당 픽셀 수만큼 가중되므로, 칩 단위 가설에는 칩당 동일 가중 점수도 함께 보는 편이 맞다.

### C4. [심각도: 중요] Scratch 전체가 `MIN_HID=2` 때문에 자주 빠진다는 근거가 약하다

- **문제** — SSL 전체 유지율 81.2%로 Scratch 유지율을 추정할 수 없다. 반대로 val Scratch에서는 해당 문턱이 거의 작동하지 않을 것으로 계산된다.
- **근거** — seed 0 val의 Scratch **119장**에서 현재 `ChipIndex` 기준 불량 칩 수 중앙값은 **102개**, 2개 미만은 **0장**이었다. 계획의 숨김 확률을 적분한 결과, 회전 전 2개 이상 숨길 기대 비율은 **99.97%**였다. 이 계산은 회전 후 정답 픽셀 소실과 비라벨 SSL 웨이퍼의 클래스 구성까지 측정한 값은 아니다. [data.py](C:/Users/annan/umm_hf/wafer/data.py:99) · [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:81) · [hf_precheck.json](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/hf_precheck.json:30>)
- **제안** — `MIN_HID`를 바꾸기 전에 고정 마스크 여러 개에서 Scratch의 **die 수 구간별** 유지율, 회전 후 남은 정답 수, 보이는 불량 수를 보고하라. 특히 few-die Scratch에서 선을 이어 볼 단서가 얼마나 남는지 확인하라.

### C5. [심각도: 중요] A/B는 탐색에 쓸 수 있지만 소수 클래스 하락과 작은 변동을 걸러내지 못한다

- **문제** — A는 macro 기준만 넘으면 Scratch나 다른 소수 클래스가 크게 하락해도 통과한다. B는 후반 macro와 best Scratch가 S를 근소하게 넘는 경우에도 결합 검토로 이어진다. 기존 공통 FT에서도 K4의 best는 **0.8410–0.8540**, 후반 평균은 **0.8144–0.8237**, S의 best Scratch는 **0.5232–0.5814**였다.
- **근거** — seed 0 기준표는 JSON과 일치한다. `best / 61–90 평균 / best Scratch`는 S **0.823335 / 0.788856 / 0.5469**, K4 **0.845000 / 0.814389 / 0.6232**다. [S seed 0](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/S_e_lab0_s0_eval.json:20>) · [K4 seed 0](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:20>) · [K4 seed 1](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json:20>) · [K4 seed 2](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json:20>)
- **제안** — A/B를 후속 실험 선별 기준으로 두되, A에는 다섯 소수 클래스의 K4 대비 **val 허용 하락폭**을 실행 전에 고정하라. B에는 best Scratch와 함께 61–90 평균 Scratch, 소표본 구간의 분자·분모를 보고하라. A를 통과하면 seed별 동일 조건의 K4와 짝지어 비교하라.

### C6. [심각도: 중요] y13도 중단 후 재개하면 숨김·증강 난수열과 이력이 끊긴다

- **문제** — NumPy 순열은 지난 epoch만큼 건너뛰지만, torch RNG 상태와 이전 `history`는 복원하지 않는다. 따라서 y13도 재개하면 숨김·회전·flip의 난수열이 달라지고 최종 JSON에는 재개 이후 이력만 남는다.
- **근거** — y13 체크포인트에는 모델·옵티마이저·스케줄러·스케일러·마지막 통계가 저장된다. K4 s0 로그에도 epoch 24부터 재개한 기록이 있다. [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:152) · [hidden_fail.py](C:/Users/annan/umm_hf/scripts/hidden_fail.py:211) · [K4 s0 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>)
- **제안** — 새 실행은 출력이 비어 있는 상태에서 시작하라. 재개를 허용한다면 torch CPU/CUDA RNG와 누적 이력을 저장·복원하고 재개 epoch를 JSON에 남겨라.

## 빠진 대조군·검증

- **데이터 분할은 확인했다.** 지정된 SSL `.npy`는 중복 없는 10만 인덱스이며 모두 캐시에서 비라벨(`label < 0`)이다. val/test는 라벨이 있는 행에서 분할된다. 이 파일 기준 SSL과 val/test 사이에 인덱스 중복은 없다. [data.py](C:/Users/annan/umm_hf/wafer/data.py:89)
- **k13.2 선례의 범위를 좁혀라.** 기존 FT 경로의 k13.2 **0.800551**, k13.4 **0.854664**를 직접 확인했다. 두 실험 모두 FT 배치 128, lr 0.01이다. 이 차이는 당시 조합의 순위를 보여준다. 복원 목표 자체의 효과를 판단하려면 공통 FT에서 비교하거나 가설 하나만 바꾸는 대조군이 필요하다. [k13.2 metrics](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.2_ssl50_ft30/metrics.json:70) · [k13.4 metrics](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30/metrics.json:70) · [공통 FT 러너](C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:59)

## 더 싸거나 더 나은 대안

C1·C2를 수정한 뒤 50 epoch 실행 전에 짧은 SSL 실행을 하고, 고정 val 마스크에서 C3의 두 기준과 비교하라. Scratch와 Edge-Loc에서 단순 거리 기준을 넘는지 확인하면 최종 macro F1이 나오기 전에도 가설에 대한 증거를 얻을 수 있다. 앙상블을 보고할 때는 동일 val에서 K4·y13 단독 점수와 두 모델의 오분류가 겹치는 정도를 함께 제시하라.

파일은 수정하지 않았고 학습은 실행하지 않았다.