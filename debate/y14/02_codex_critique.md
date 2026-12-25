## 판정: 수정 후 진행

seed 0 탐색에는 동의합니다. 승인 전에는 판정용 FT의 실행 경로와 val 전용 평가를 확정하고, 사전 검사에 **새 웨이퍼에서도 합성 Scratch와 방해꾼을 구별하는지** 확인하는 항목을 추가해야 합니다.

## 지적

**C1. [심각도: 치명] 판정용 FT 명령은 y14 worktree에서 실행되지 않습니다.**

- 문제 및 근거: `umm_y14/scripts`에 `m6v_ft_only.py`가 없습니다. 실파일은 `umm_m6`에 있고, 그 위치를 기준으로 `eval_ver3_ft.py`를 가져옵니다. `umm_m6`에서 두 파일 모두 커밋되지 않은 변경이 확인됐습니다. 반면 y14 worktree는 계획대로 `scripts/run_k13_ssl.py`만 수정된 상태였습니다. [m6v_ft_only.py](C:/Users/annan/umm_m6/scripts/m6v_ft_only.py:16)
- 제안: 04에 SSL과 FT 각각의 작업 디렉터리, 실행 파일 절대 경로, FT runner와 evaluator의 파일 해시를 고정하세요. K4 기준값을 만든 FT 코드와 일치하는지도 확인하세요.

**C2. [심각도: 중요] 로그 필터는 val 전용 실행을 보장하지 않습니다.**

- 문제 및 근거: SSL 명령 뒤의 frozen probe와 30-epoch FT 평가가 test를 읽고 출력합니다. 90-epoch FT도 val macro로 best를 고른 뒤 test를 예측하고 JSON에 저장합니다. 따라서 현재 코드의 **체크포인트 선택은 val 기준**이지만, `grep -v`는 사후 표시만 숨기며 val과 test가 섞인 줄도 함께 제거합니다. [frozen probe](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1186), [30-epoch FT 평가](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1294), [90-epoch FT 평가](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122)
- 제안: 이번 탐색은 SSL 인코더 저장과 90-epoch val 평가까지만 실행하는 경로로 고정하세요. 참고용 frozen·30-epoch FT를 실행한다면 그 경로에도 val 전용 평가를 적용하세요.

**C3. [심각도: 중요] 기존 K4 s0는 선별 기준으로 쓸 수 있지만, 보조 손실 효과를 분리하는 대조군은 아닙니다.**

- 문제 및 근거: K4 s0의 val 기준값은 재계산 결과 61–90 평균 macro **0.814389**, best **0.845000**(67 epoch), 61–90 평균 Scratch **0.576653**입니다. K4는 epoch 24부터 재개했고, SSL 재개 코드는 NumPy 순열을 되감아 맞추지만 Torch/CUDA RNG 상태는 복원하지 않습니다. K4 s1·s2의 후반 평균 macro는 각각 **0.823722**, **0.817645**로, seed 간 범위 **0.00933**은 탐색 기준 **+0.005**보다 큽니다. 이 범위로 동일 seed 재실행 오차를 추정할 수는 없습니다. [K4 s0 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:1466>), [K4 s1 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s1_eval.json>), [K4 s2 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s2_eval.json>), [재개 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>), [체크포인트 저장](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1094)
- 제안: 현재 세 기준은 기존 K4 대비 **3-seed 확인 진입 기준**으로 유지하고, 반올림 전 값으로 차이를 계산하세요. 통과하면 재개 조건을 맞춘 K4 OFF와 y14 ON을 seed별로 짝지어 비교하세요. seed 0 한 쌍의 차이도 탐색 결과로 보고하세요.

**C4. [심각도: 중요] `z > 3` 필터가 보조 감독의 구성을 바꾸며, 제외 표본은 디코더 BN에 관여합니다.**

- 문제 및 근거: `.npz`와 SSL `.npy`의 인덱스 100,000개는 순서까지 일치했고, 전부 무라벨입니다. `z > 3`은 **22,024장**입니다. 칩 1,200개 미만은 **5,544/53,661장(10.3%)**, 이상은 **16,480/46,339장(35.6%)**이 제외됩니다. NaN 5,346장은 모두 한 변이 96을 넘는 웨이퍼이고 현재는 포함됩니다. 또 배치 전체가 디코더의 `BatchNorm2d`를 통과한 뒤에 웨이퍼별 BCE를 마스킹하므로, 제외 웨이퍼도 BN 통계와 다른 표본의 정규화에 영향을 줍니다. [z 파일](C:/Users/annan/wafer_cache/ver3/clean_bg/z_seed0_subset.npz), [z 적용](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:927), [디코더 BN](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:602), [손실 적용 순서](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:1009)
- 제안: 필터를 **직접 BCE 항 제외**로 명시하고, 실행 시 z 인덱스 일치를 검사하세요. 사전 검사에서 칩 수·원본 불량률별로 `z≤3`, `z>3`, NaN의 표본 수와 보조 감독 사용률을 보고하세요. 지저분한 배경에 대한 가설은 실제 감독에서 많이 빠지는 구간까지 따로 확인해야 합니다.

**C5. [심각도: 중요] 음성 타깃에 합성 결함과 같은 위치의 불량이 섞입니다.**

- 문제 및 근거: 배경 노이즈를 먼저 넣은 뒤 합성 모양 안에서 값이 1인 곳만 뒤집습니다. 따라서 **같은 합성 선 위에서도** 기존 불량이나 먼저 찍힌 노이즈는 0, 새로 뒤집힌 픽셀은 1입니다. 8픽셀 미만이면 입력의 합성 흔적을 남긴 채 마스크만 지우므로 그 흔적도 0입니다. 이는 코드에서 확인한 동작입니다. 이 모순이 Scratch 성능을 얼마나 해치는지는 아직 추측입니다. [노이즈 주입](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:204), [합성 적용과 마스크 제거](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:376), [음성 정의](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:656)
- 제안: 사전 검사에서 원래 불량, 추가 노이즈, hard-negative, `invisible` 흔적을 분리 집계하세요. 특히 합성 Scratch 영역 안의 기존 불량과 `invisible` 흔적에 붙은 음성의 비율을 칩 수·불량률별로 확인하세요. 비중이 크면 이 픽셀을 보조 손실에서 제외하는 쪽을 장기 학습 전에 결정하세요.

**C6. [심각도: 중요] 64장 암기는 구현 점검으로 적절하지만, 가설의 통과 기준으로는 약합니다.**

- 문제 및 근거: 동일한 64장에서 훈련 모드 BCE `≤0.2`만 통과 기준에 들어갑니다. eval 균형 정확도는 같은 64장에서 기록만 하고, hard-negative는 합성 `Clean` 웨이퍼에만 들어갑니다. 디코더는 `layer1` 연결과 깊은 특징을 모두 받으므로, 고정 배치에서 낮은 손실을 얻어도 새 배경 속 짧은 선을 구별하는지는 알 수 없습니다. 또한 `all_ok=false`여도 스크립트는 JSON을 저장하고 정상 종료합니다. [64장 검사](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_precheck.py:116>), [종료 처리](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/y14_precheck.py:160>), [hard-negative 배치](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:417), [디코더 연결](C:/Users/annan/umm_y14/scripts/run_k13_ssl.py:629)
- 제안: 64장 암기는 유지하세요. 별도 SSL 웨이퍼에서 재합성하고, 진단용으로 같은 웨이퍼에 Scratch와 짧은 방해 선을 함께 넣어 각각의 픽셀 재현율을 보세요. 칩 수와 배경 불량률별 결과를 남기고, 다음 단계는 종료 코드와 `all_ok`를 함께 확인한 뒤 진행하세요.

**C7. [심각도: 중요] 현재 진입 기준으로는 지저분한 배경의 Scratch 개선을 판정할 수 없습니다.**

- 문제 및 근거: 전체 macro가 오르고 전체 Scratch가 유지되면, 지저분한 배경에서 Scratch 재현율이 떨어져도 통과합니다. `bg2_y14.py`는 두 모델에 같은 입력을 쓰지만, 원본의 **가장 큰 연결 성분 하나**만 옮기고 성분 크기 8 미만과 동일 크기 배경이 부족한 사례를 건너뜁니다. 끊긴 Scratch가 빠지거나 일부만 옮겨질 수 있습니다. [진입 기준](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/01_proposal.md:76>), [배경 교체 구현](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y14/bg2_y14.py:17>)
- 제안: 배경 교체 시험은 계획대로 진단용으로 두세요. 원본 val에서도 사전에 고정한 불량률 구간별 Scratch `TP/전체`, `Scratch→none`, `none→Scratch`를 두 모델에서 함께 보고하세요. 세 진입 기준을 통과하더라도, 배경별 결과가 뒷받침할 때만 배경 강건성 개선을 주장할 수 있습니다.

**C8. [심각도: 경미] 판정용 JSON의 칩 수 구간에 Scratch 재현율 계산에 필요한 값이 없습니다.**

- 문제 및 근거: K4 JSON에서 `ft.val.all`에는 혼동 행렬이 있지만, `small_lt1200`과 `large_ge1200`에는 표본 수, macro F1, Scratch F1, none과의 양방향 오분류 수만 있습니다. 구간별 Scratch 행의 합이나 TP가 없어 계획대로 재현율을 재계산할 수 없습니다. [K4 val 구간별 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:139>)
- 제안: 두 best 체크포인트의 val 예측에서 동일한 칩 수 마스크로 `Scratch TP / Scratch 표본 수`를 계산해 함께 기록하세요.

## 빠진 대조군·검증

- seed 0 통과 뒤에는 **같은 코드·SSL 인덱스·라벨 인덱스·FT 설정·재개 조건**의 K4 OFF가 우선입니다. y12는 높은 z 배경의 불량 칩을 섞은 실험입니다. 같은 z 파일을 썼지만 y14의 보조 손실 마스킹을 분리하는 대조군으로 사용할 수 없습니다. [y12 구현](C:/Users/annan/umm_cleanbg/scripts/run_k13_ssl.py:881), [y12 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/clean_bg/KB_e_lab0_s0_eval.json>)
- 3-seed 확인 계획에는 seed별 SSL 인덱스와 z 파일의 대응, 다섯 소수 클래스의 **클래스별 −0.03 허용 한계** 확인을 명시하세요. 이번 seed 0의 세 조건은 후속 확인에 들어갈지를 정합니다.

## 더 싸거나 더 나은 대안

GPU 승인 후에는 50-epoch SSL보다 먼저 **고정 배치 검사와 별도 웨이퍼의 Scratch·방해 선 구분 검사**를 실행할 가치가 있습니다. 후자가 약하면 음성 타깃 구성부터 점검할 근거가 생깁니다. 통과하면 50-epoch SSL과 90-epoch 판정용 FT로 이어가고, frozen·30-epoch 참고 평가를 생략하면 실행 시간과 test 접점을 함께 줄일 수 있습니다.

파일은 읽기만 했습니다. GPU 검사와 학습은 실행하지 않았고, test 성능 수치는 평가에 사용하지 않았습니다.