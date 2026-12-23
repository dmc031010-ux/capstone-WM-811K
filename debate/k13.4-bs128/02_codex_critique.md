## 판정: 수정 후 진행 — 같은 인코더로 배치 128과 256을 짝 비교하는 설계는 타당하다. 다만 제시한 명령은 기존 실행 경로를 재현하지 못하고, 현재 코드는 후보 확정 전에 test를 평가한다.

## 지적

**C1. [심각도: 치명] test는 로그를 숨겨도 계산되고 저장된다.**

- **문제** — 제안한 명령을 그대로 실행하면 후보와 체크포인트를 확정하기 전에 test에 접근한다.
- **근거** — 실행기는 FT 전에 frozen probe에서 test를 평가하고, FT 뒤에는 `best.pt`로 test를 다시 평가한다. FT 중에도 `_Tracker.step()`이 val 최고점이 갱신될 때마다 test를 계산해 `metrics.json`에 기록한다. 체크포인트 갱신 조건 자체는 val macro F1이다. [frozen probe](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1113), [FT 후 평가](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1215), [학습 중 평가](C:/Users/annan/umm_hb/wafer/engine.py:75)
- **제안** — Claude 실행 경로에서 세 test 평가 지점을 모두 비활성화하고, 후보 판정에는 val의 `history`와 `best.pt`만 사용한다. 최종 후보를 확정할 때 보고할 seed와 체크포인트도 함께 고정한 뒤 test를 평가한다. 기존 256 결과는 val 필드만 읽어 비교할 수 있다.

**C2. [심각도: 중요] 실행 위치와 입력 경로를 기존 256 실행과 맞춰야 한다.**

- **문제** — 현재 작업 폴더에는 `scripts/run_k13_ssl.py`가 없다. `umm_hb`에서 제안 명령을 실행하면 `--cache`는 `F:` 기본 경로를 가리키고, 상대 경로인 `runs`와 `--out`도 계획에서 가리키는 `umm` 아래에 저장되지 않는다. 입력이 빠졌을 때 재사용 로그를 확인하는 시점도 늦다.
- **근거** — 기존 큐는 `umm_hb`에서 `--cache`, `--dies`, `--runs`, `--out`을 명시했다. 실행기는 SSL 인덱스가 없으면 새로 만들고, 체크포인트가 없으면 SSL 학습을 시작한다. 기존 K4 결과 JSON에 기록된 seed 0/1/2의 인코더와 인덱스 파일은 모두 현재 존재한다. [기존 큐](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/k13verify_queue.sh:19>), [경로 기본값](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1356), [인덱스와 인코더 처리](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1393)
- **제안** — 기존 큐의 호출을 복제해 `--ft_batch_size 128`, 결과 접미사, 출력 파일명만 바꾼다. 실행 전에 입력 두 파일이 기존 결과 JSON의 경로와 일치하는지와 새 출력 경로가 비어 있는지 확인한다. 종료 후에는 재사용 로그에 더해 `batch_size=128`, `n_labeled=6919`, epoch 1–90 완료를 확인한다. 실행기는 `metrics.json`이 있으면 완료로 간주하지만, tracker는 매 epoch 그 파일을 쓴다. 중단된 실행을 그대로 재호출하면 부분 결과를 재사용할 수 있다. [완료 판정](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1440), [epoch별 저장](C:/Users/annan/umm_hb/wafer/engine.py:86)

**C3. [심각도: 중요] 실제 FT는 고정 LR 0.001이며 pseudo-label 배치를 사용하지 않는다.**

- **문제** — `lr=0.01`과 `mu=4`는 인자에 남지만, 계획의 학습 원리 설명에는 이 값들이 실제로 쓰이는 것으로 되어 있다.
- **근거** — AdamW는 `args.lr` 대신 `V3["ft_lr"]`를 사용한다. 학성 128·256과 우리 K4의 metrics 모두 실제 `ft_lr=0.001`, `v3_nopl=true`를 기록한다. 이 분기에서는 `psampler=None`이고 라벨 배치만 모델에 들어간다. 배치 크기에 따른 epoch당 스텝 수는 계획대로 55 대 28이다. [FT 인자](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1059), [optimizer](C:/Users/annan/umm_hb/wafer/selfsup.py:416), [pseudo-label 분기](C:/Users/annan/umm_hb/wafer/selfsup.py:480), [학성 128 metrics](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30/metrics.json:64)
- **제안** — 비교를 **고정 LR 0.001, 라벨 배치 128 대 256, 동일 90 epoch**로 명시한다. 배치 크기와 optimizer 스텝 수를 함께 바꾸는 설정 비교라는 범위에는 동의한다.

**C4. [심각도: 중요] 미채택을 ‘seed 0 이득은 잡음’으로 확정할 수 없다.**

- **문제** — 미채택은 평균 이득 부족, 특정 seed의 하락, 소수 클래스 하한 위반 중 어느 하나로도 발생한다. 같은 val split에서 앞선 후보 선택도 이뤄졌으므로, 3 seed를 모두 통과해도 확인 범위는 이 split의 학습 seed에 걸친 일관성이다.
- **근거** — 학성 seed 0의 128 대 256 차이는 best **+0.01521**, 후반 평균 **+0.01496**으로 표와 일치한다. 우리 256의 후반 평균은 seed별 **0.81191 / 0.82030 / 0.82245**다. 학성 두 실행의 저장된 FT 인자는 배치 외에 일치했지만, 두 FT가 같은 인코더 파일을 썼는지 확인할 경로나 해시는 학성 결과 JSON에서 확인하지 못했다. 새 비교의 경로는 우리 256 결과에 기록돼 있고, FT는 모델을 만들기 전에 seed를 다시 설정한다. [학성 256 metrics](C:/Users/annan/umm_hb/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_bs256/metrics.json:68), [학성 평가 JSON](C:/Users/annan/umm_hb/results/k13_4_synth_hn_bs256_eval.json:1), [기존 3-seed 결과](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/05_result.md:18>), [FT 초기화](C:/Users/annan/umm_hb/wafer/selfsup.py:359)
- **제안** — 미채택 시 **“사전 채택 기준 미충족”**으로 기록하고, 어떤 기준에서 탈락했는지 seed별 차이로 남긴다. 채택 시에도 이 결과의 결론은 **5% K4의 FT 설정 선택**으로 한정한다.

**C5. [심각도: 중요] Scratch 평균 기준은 특정 seed의 큰 하락을 허용한다.**

- **문제** — 다른 네 클래스는 seed별 하한을 두지만, Scratch의 `평균 차 ≥ −0.02`는 한 seed에서 −0.06, 나머지 둘에서 0이어도 통과한다.
- **근거** — 기존 K4_256 best 체크포인트의 Scratch val F1은 **0.6388 / 0.6897 / 0.6763**이다. 네 클래스의 제안 하한은 WaFixMatch seed 0 val에서 0.03을 뺀 값과 일치한다. Near-full val은 15장이라 하한 근처에서는 맞힌 장수도 판정 해석에 중요하다. [K4 클래스별 결과와 Near-full 표본 수](<C:/Users/annan/OneDrive/바탕 화면/umm/debate/k13.10-verify/05_result.md:18>), [WaFixMatch val 원본](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/wafixmatch/metrics.json:45>)
- **제안** — 평균 −0.02를 유지하면서 Scratch에 `seed별 K4_256 대비 ≥ −0.03` 가드레일을 실행 전에 추가한다. 네 클래스의 기존 하한은 유지하고, best val 체크포인트의 클래스별 F1과 Near-full의 TP·FP·FN을 함께 보고한다.

## 빠진 대조군·검증

- **5% K4의 배치 선택에는 S_128이 필수 대조군이 아니다.** 기존 K4_256을 재사용하고, seed별 인코더·인덱스 경로와 FT 설정을 대조하면 된다. S_128이 필요해지는 건 배치 128에서도 K4와 SimCLR의 인코더 차이를 주장할 때다. 그 경우 CLI 출력 경로를 바꾸면 인코더 캐시 경로도 함께 바뀌므로 기존 5% 체크포인트 재사용을 별도로 확인해야 한다. [CLI 출력 경로](C:/Users/annan/umm_hb/wafixmatch.py:98), [SSL 캐시 경로](C:/Users/annan/umm_hb/wafixmatch.py:140)
- **1%는 진행 중인 256 비교를 마친다.** 5%에서 128을 채택해도 1% 재실행은 자동으로 하지 않는다. 1%에서 확인한 라벨 수는 1,383장으로, 배치 256과 128은 epoch당 **6 대 11 스텝**이다. 1%에서도 배치 128에서의 **인코더 비교**가 필요해지면, 기존 5% 인코더를 고정한 채 **K4와 S 양쪽**을 128로 맞춰 별도 비교한다. [1% metrics](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.01/seed0/k13.4_ssl50_ft30_lab0_enc5pct/metrics.json:52>), [1% 실행 큐](C:/Users/annan/umm_hb/k13verify_1pct.sh:8)

## 더 싸거나 더 나은 대안

배치 검증에서는 동일한 인코더의 frozen probe와 geometry audit를 생략하고 FT만 세 번 실행한다. 기존 256의 FT 기록은 seed당 **11.7–12.1분**이다. 128의 소요 시간은 스텝 수만으로 확정하기 어려우므로 첫 실행의 epoch 시간을 재서 남은 비용을 갱신한다. [FT 전 평가 호출](C:/Users/annan/umm_hb/scripts/run_k13_ssl.py:1437), [기존 FT epoch 시간 기록](<C:/Users/annan/OneDrive/바탕 화면/umm/runs/resnet18/p0.05/seed0/k13.4_ssl50_ft30_lab0/metrics.json:953>)

검토는 파일 읽기로만 수행했고, 평가는 val 수치로만 대조했다. 파일 수정이나 실험 실행은 하지 않았다.