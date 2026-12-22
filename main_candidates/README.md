# Main Merge 후보 보관소 (`main_candidates`)

`feat/hanbandoche` 브랜치에서 진행한 실험들 중 **`main` 브랜치로 반영할지 검토·선별하기 위해 거치는 후보 모듈/실험 아카이브**입니다.

- 기존 학습/실험 코드(`wafer/models.py`, `wafixmatch.py`)는 변경하지 않고 그대로 둡니다.
- 각 폴더에는 **독립 실행/테스트 가능한 모듈 코드(.py)**, **설계·역할 요약(README.md)**, 그리고 **실측 결과(`metrics.json`)**를 함께 보관합니다.

## 디렉터리 구성
- [`ver9/`](./ver9/README.md): `ver9.1x` 공간 어텐션 탐색 및 `Line` / `Belief` / `Pool` 기본형 모듈 후보
