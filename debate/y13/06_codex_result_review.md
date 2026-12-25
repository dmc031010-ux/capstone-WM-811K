## 판정: 과장

**사전 고정한 C 판정과 K4 유지 결정은 타당하다.** seed 0에서 y13은 숨은 위치 예측의 단순 기준을 앞섰지만, Scratch 분류는 K4와 S보다 낮았다. 상대 손실과 앙상블 결과만으로 결함의 연속성이나 K4와 다른 정보를 배웠다고 특정하기는 어렵다.

원본 JSON의 `ft.history`와 `ft.val.all`에서 아래 수치를 재계산했다. 세 실행의 로그에서 공통 FT 설정을 확인했고, y13은 라벨 6,919장, `label_seed=0`, 지정 인코더 로드, FT 이력 1–90이 일치했다. SSL은 재개 없이 50 epoch를 마쳤으며 상대 손실은 −0.2583에서 −0.3127로 내려갔다. [y13 FT JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_HF_e_lab0_s0_eval.json:20>) · [K4 FT JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:20>) · [S FT JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/S_e_lab0_s0_eval.json:20>) · [실행 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13_queue.log:1>)

| 모델 | 최고 val macro F1 | 61–90 평균 macro F1 | 최고 macro 시점 Scratch F1 | 61–90 평균 Scratch F1 |
|---|---:|---:|---:|---:|
| S | 0.823335 (72 ep) | 0.788856 | 0.5469 | 0.4610 |
| K4 | 0.845000 (67 ep) | 0.814389 | 0.6232 | 0.5767 |
| y13 | 0.826265 (88 ep) | 0.790782 | 0.4837 | 0.3836 |

## 지적

**R1. [심각도: 중요] 상대 손실 우위로 결함 연속성을 확인할 수 없다.** 같은 마스크와 후보에서 y13이 R과 D를 앞섰다. Scratch는 −0.299 대 최선 기준 −0.080, Edge-Loc은 −0.514 대 −0.190이었다. 다만 R은 이미지 중심 기준 12개 반경 구간의 불량률이고, D는 최근접 불량까지의 거리만 쓴다. pooled 벡터가 더 정교한 위치·밀도 사전분포를 담아도 이 결과가 나올 수 있다. 결론은 **“동일한 val 마스크에서 지정된 기준보다 숨긴 픽셀의 평균 NLL이 낮았다”**까지다. Scratch 라벨은 웨이퍼 단위라 숨긴 정답 중 실제 긁힘 선에 해당하는 픽셀의 성능도 현재 집계로는 알 수 없다. [진단 구현](C:/Users/annan/umm_hf/scripts/hidden_fail.py:250) · [SSL 진단 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_hf_lab0_s0_ssl.json:375>)

**R2. [심각도: 중요] 오탐 감소에는 재현율 하락이 동반됐다.** K4→y13에서 none→Edge-Loc은 116→55로 줄었지만, 실제 Edge-Loc 정답은 447→399/519로 줄었고 Edge-Loc→none은 44→72로 늘었다. best Edge-Loc F1이 0.7884→0.7885로 거의 같은 이유를 설명하는 데 이 수치가 필요하다. Scratch도 FP 71→44와 함께 TP 86→52/119로 줄어 재현율이 72.3%→43.7%로 내려갔다. 기존 die 구간 집계에서도 Scratch F1은 1,200 die 미만에서 0.5468→0.3793, 이상에서 0.7007→0.6061이었다. **두 구간 모두 하락했고, 이 분할에서는 작은 웨이퍼의 하락폭이 더 컸다.** 배경 불량이나 SSL 목표가 원인이라는 설명은 여전히 가설이다. [K4 혼동행렬과 die 구간](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:37>) · [y13 혼동행렬과 die 구간](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_HF_e_lab0_s0_eval.json:37>)

**R3. [심각도: 중요] 앙상블 상승은 이 체크포인트 쌍의 예측 상보성까지 보여준다.** 동일 재추론에서 macro F1은 K4 0.844878→평균 0.857463로 **+0.012585**, Scratch는 0.6232→0.6387이었다. 하지만 두 체크포인트는 같은 val에서 각각 선택됐다. 단순 평균 규칙이 고정돼 있어도 이 상승폭은 독립 평가값이 아니며, 확률의 확신도 차이와 인코더 표현 차이를 구분할 수도 없다. 참고로 K4의 클래스별 점수 보정도 같은 val에서 macro 0.857069, Scratch 0.6612를 기록했다. 이 보정값 역시 같은 val에 맞춘 값이지만, 앙상블 상승을 y13 고유의 표현 효과로 해석하기 어려운 이유를 보여준다. K4 재추론값과 FT JSON 원값도 **0.000123 차이**가 있으므로 “일치” 대신 “근접”이 정확하다. [앙상블 JSON](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_ensemble_val.json:2>) · [K4 val 보정값](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/m6verify/K4_e_lab0_s0_eval.json:154>)

**R4. [심각도: 중요] ‘val만’은 판정에 사용한 데이터의 범위다.** 승인된 FT 러너는 val로 체크포인트를 고른 뒤 test 추론과 채점을 수행해 JSON에 저장한다. 작성된 로그에 `test`·`tst`가 0줄인 것은 큐 필터의 결과다. 확인한 코드에서 체크포인트 선택과 C 판정에 test가 들어간 경로는 없었다. 보고서 첫 문장에 **“선택·판정·보고는 val 기준이며, 승인된 FT 러너는 종료 후 test 점수를 계산해 저장했다”**고 쓰면 실행과 보고 범위가 명확해진다. [사용자 승인](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/04_decision.md:6>) · [FT 평가 코드](C:/Users/annan/umm_m6/scripts/eval_ver3_ft.py:122) · [큐 로그 필터](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/y13_queue.sh:25>)

**R5. [심각도: 경미] 픽셀 가중과 웨이퍼 가중을 구분해야 한다.** 손실은 웨이퍼 안에서 정답 픽셀로 평균을 내고, 진단은 그 값을 웨이퍼별 동일 가중으로 평균한다. 회전 후 더 많은 픽셀을 차지하는 칩은 **같은 웨이퍼 안에서** 비중이 커지지만, 칩이 큰 웨이퍼에 별도 가중치를 주지는 않는다. 전체 진단은 `none`이 14,728/17,275장이라 이 클래스에 크게 좌우된다. 전체 상대 손실과 클래스별 결과를 함께 읽어야 한다. [웨이퍼별 손실](C:/Users/annan/umm_hf/scripts/hidden_fail.py:113) · [진단 집계](C:/Users/annan/umm_hf/scripts/hidden_fail.py:299) · [클래스별 표본 수](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/y13/y13_hf_lab0_s0_ssl.json:448>)

## 이 결과로 말할 수 있는 것과 없는 것

- **말할 수 있는 것** — y13은 A의 두 기준에 모두 미달했다. B는 후반 macro 기준을 약 0.0019 넘었으나 Scratch 기준에 미달했다. 따라서 C가 맞다. K4 대비 Scratch 차이는 best **−0.1395**, 61–90 평균 **−0.1930**으로, 승인된 0.05 하락 표시에는 Scratch만 해당한다. [고정 판정 규칙](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/04_decision.md:15>) · [판정 집계](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/y13/y13_verdict.txt:1>)
- **말할 수 없는 것** — S 대비 macro 소폭 상승의 재현성, Scratch 하락의 원인, 앙상블 이득의 재현성, SSL 결합의 효과, 프로젝트의 test 목표 달성 여부는 이 실험으로 판단할 수 없다. 비교 기준 K4 seed 0의 SSL은 epoch 24에서 재개됐다. [K4 SSL 로그](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/k13verify_K4_s0.log:2>)

## 다음에 꼭 확인할 것

이번 결과는 **C로 종료**하면 된다. 보고서에는 R2의 Edge-Loc 재현율과 die 구간별 Scratch 수치를 추가하고, R4의 실행 범위를 명시하는 것이 우선이다. 후속 연구에서 결함 연속성 가설을 다시 다룬다면, 여러 고정 마스크에서 **반경·밀도·최근접 거리·국소 불량 밀도를 함께 쓰는 기준**과 웨이퍼별 짝지은 손실 차이를 비교해야 한다. 앙상블을 별도로 검토한다면 K4 단독과 K4끼리의 동일 규모 앙상블을 대조군으로 두고, 체크포인트 선택과 분리된 평가에서 이득을 확인해야 한다.

파일은 수정하지 않았고 학습이나 추론을 다시 실행하지 않았다.