# `ver9` Main 후보 — `ver9.1x` & `Line / Belief / Pool` 기본형

WM-811K (`96×96`, 5% 라벨 6,919장 + Unlabeled 100,000장, `ResNet-18`, `seed=0`) 환경에서 `ver9.x` 시리즈의 출발점이 되는 **`ver9.1x` 공간 어텐션 탐색**, **`ver9.2x` SSL 뷰 결합 탐색**, 그리고 **3대 병목 해소 모듈(`Line`, `Belief`, `Pool`) 기본형**입니다.

## 후보 한눈에 보기

| 폴더 | 대응 실험 | 위치 / 역할 | Val Macro F1 *(Val Scratch)* | Test Macro F1 | Scratch F1 (`TP/120`, `n→S`) |
| --- | --- | --- | --- | ---: | --- |
| [`ver9.1x/`](./ver9.1x/README.md) | `ver9.1A` | `layer4` 뒤 (`3×3`) Spatial Self-Attention | `0.8032` (`0.3916`) | `0.8253` | `0.4715` |
| [`ver9.1x/`](./ver9.1x/README.md) | `ver9.1B` | **`layer3` 뒤 (`6×6`) Spatial Self-Attention (최적 위치 확정)** | `0.8071` (`0.3460`) | `0.8286` *(신규 s0: `0.7960`)* | `0.4956` *(신규 s0: `0.3171`)* |
| [`ver9.1x/`](./ver9.1x/README.md) | `ver9.1C` | `layer2` 뒤 (`12×12`) Spatial Self-Attention | `0.8041` (`0.4355`) | `0.8178` *(신규 s0: `0.8024`)* | `0.4740` *(신규 s0: `0.3937`)* |
| [`ver9.2x/`](./ver9.2x/README.md) | `ver9.2A` | SSL 4뷰 Inter-View Self-Attention | `0.7881` (`0.3618`) | `0.8296` | `0.4150` |
| [`ver9.2x/`](./ver9.2x/README.md) | `ver9.2B` | SSL 4뷰 Target Similarity Gate | `0.8012` (`0.3287`) | `0.8148` *(신규 s0: `0.8139`)* | `0.3346` *(신규 s0)* |
| [`ver9.2x/`](./ver9.2x/README.md) | `ver9.2C` | SSL 4뷰 Target Conditioned Gate | `0.8054` (`0.4402`) | `0.8165` *(신규 s0: `0.8300`)* | `0.4928` *(신규 s0)* |
| [`line_base/`](./line_base/README.md) | `ver9.70` | **앞단(`96×96 → 6×6`)**: 8방향 zero-mean 선형 리지 보조 스트림 | `0.8099` (`0.4402`) | `0.8230` | `0.5024` (`52/120`, `30`) |
| [`belief_base/`](./belief_base/README.md) | `ver9.80` | **중단(`layer3` 뒤 `6×6`)**: 3-step 반복 공간 신념 추론 어텐션 | `0.8136` (`0.3644`) | `0.8288` | `0.4074` (`44/120`, `49`) |
| [`pool_base/`](./pool_base/README.md) | `ver9.90` | **말단(`layer4` 뒤 `3×3`)**: 0-초기화 공간 증거 게이트 풀링 | `0.8147` (`0.3885`) | `0.8275` | `0.4396` (`60/120`, `82`) |
| [`three_module_base/`](./three_module_base/README.md) | `ver9.4B2` | **3모듈 통합 (`ver7` 백본)**: `Line` + `Belief` + `Pool` 기본형 | `0.8272` (`0.5729`) | `0.8297` | `0.5900` (`59/120`, `17`) |
| [`three_module_base/`](./three_module_base/README.md) | **`ver3_B2`** | **3모듈 통합 (`SimCLR` 백본)**: `SimCLR` + `Line` + `Belief` + `Pool` | `0.8251` (`0.5221`) | **`0.8640`** | `0.6204` (`67/120`, `24`) |
| [`three_module_stabilized/`](./three_module_stabilized/README.md) | **`ver9.4`** | **3모듈 + 안정화 레시피 (`ver7` 백본)**: 2-seed 편차 `±0.0001` 달성 | `0.8433` (`0.6024`) | **`0.8527`** *(재현 s0 `0.8504`)* | **`0.6777`** *(재현 s0 `0.6513`)* |
| [`three_module_stabilized/`](./three_module_stabilized/README.md) | **`ver9.4_simclr`** | **3모듈 + 안정화 레시피 (`SimCLR` 백본)**: 전체 Macro F1 최고 | **`0.8531`** (**`0.6349`**) | **`0.8674`** *(재현 s0 `0.8611`)* | `0.6585` *(재현 s0 `0.6639`)* |

> 참고: 기준선 `SimCLR (ver3)` = Val `0.8202` (`Scratch 0.5526`), Test `0.8391` (`Scratch 0.6161`); `ver9 레퍼런스 (ver7)` = Val `0.8184` (`Scratch 0.4464`), Test `0.8314`, Scratch `0.4766` (`56/120`, `n→S=44`).  
> 각 모듈 기본형(`ver9.70`, `ver9.80`, `ver9.90`)은 단독 성능보다 **3개 병목을 동시에 연결할 때(`ver9.4B2`: `0.8479`, `ver9.7B_B2`: `0.8598`, `ver9.8_star3`: `0.8524`) 시너지의 기반 블록**으로 동작합니다.
