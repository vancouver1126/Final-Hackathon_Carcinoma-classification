# TEAM05 | 유전체 변이 기반 암종 분류

## 1. 프로젝트 기준

이 프로젝트는 **V12 combo 단일 Logistic Regression**의 협업용 재구성이다.
기존 V12 기록의 OOF Macro F1은 **0.4754772479**이다.
1차 제출에 사용한 V14 원본이 정확히 복원된 것은 아니다. V14 추정 코드의 OOF 0.466149와 혼동하지 않는다.
앙상블, 외부 데이터, 전이학습은 사용하지 않는다.

## 2. 팀원 실행 방법

Git, uv가 필요하다. uv 설치 안내: https://docs.astral.sh/uv/getting-started/installation/

저장소를 최초로 내려받는 팀원은 GitHub의 실제 저장소 URL을 사용한다.

```bash
git clone -b dev https://github.com/vancouver1126/Final-Hackathon_Carcinoma-classification.git
cd Final-Hackathon_Carcinoma-classification/261217_logistic_regression
uv sync --locked
```

이미 저장소가 있다면 해당 브랜치에서 업데이트한다.

```bash
git switch dev
git pull --ff-only
cd 261217_logistic_regression
uv sync --locked
```

Python은 3.12 계열을 사용한다. 필요하면 먼저 `uv python install 3.12` 실행.
`uv sync`는 `.venv`를 만들고 필요한 라이브러리를 설치한다.
`uv sync --locked`는 커밋된 lock 파일과 일치하는 환경으로 설치하며, lock 파일을 임의로 수정하지 않는다.
Mac, Windows, Linux에서 동일한 명령을 사용한다. 플랫폼, 네트워크, 설치 권한에 따라 추가 조치가 필요할 수 있다.

### 데이터 준비

대회에서 개별적으로 받은 원본 CSV를 아래 위치에 복사한다.

```text
data/raw/train.csv  # ID, SUBCLASS, 유전자 컬럼 (예: TP53, ATRX, RB1)
data/raw/test.csv   # 제출 파일 생성 시에만 필요 (ID, 유전자 컬럼)
```

원본 CSV와 환자별 예측 파일은 Git에 올리지 않는다.
파일 이름이 다르면 명령의 경로를 지정할 수 있다.

### 재학습 (5-fold CV)

```bash
uv run --locked python train.py
```

다른 파일명을 사용할 때:

```bash
uv run --locked python train.py --train "data/raw/train(3).csv"
```

제출 파일도 만들고 싶을 때만 test 경로를 지정한다.

```bash
uv run --locked python train.py --test data/raw/test.csv
```

test 라벨을 사용하지 않으며 CV가 끝난 뒤 전체 train으로 별도 모델을 학습한다.
대회 sample_submission의 ID 및 컬럼 순서가 맞는지도 제출 전에 반드시 점검한다.

### 데이터 없이 기본 코드 테스트

```bash
uv run --locked python -m unittest discover -s tests -v
```

## 3. 프로젝트 구성

| 파일 | 역할 |
| --- | --- |
| `features.py` | 변이 파싱, binary, burden, AASP, entropy, gene-specific AASP, 세 유전자 조합 |
| `train.py` | 데이터 로딩, Group CV, LR 학습, 결과 저장, 선택적 test 예측 |
| `pyproject.toml` | Python 버전 범위, 직접 의존성 및 uv 프로젝트 설정 |
| `uv.lock` | 전이 의존성을 포함한 정확한 패키지 버전 및 배포 파일 정보 |
| `.python-version` | Python 3.12 선택 |
| `.gitignore` | 원본 데이터, 예측, 가상환경을 Git에서 제외 |
| `tests/` | 작은 가상 입력을 이용한 파싱·피처 테스트 |
| `reference/` | 기존 기준 성능 및 원본 코드 계보 |

## 4. 모델의 데이터 흐름

1. WT와 변이 토큰을 구분한다. 셀 내 중복 토큰을 제거한다.
2. Binary (4,384개), log1p 변이 유전자 수 / 5 (1개)를 만든다.
3. 방향성 치환 380종의 global AASP와 고정 hotspot 목록을 제외한 AASP 380종을 계산한다. 각 블록에서 5 × 치환 수 / (블록의 치환 수 + 10)을 계산하고 모델 입력에서 추가로 2배 스케일한다.
4. 변이 유전자별 토큰 entropy, 정규화 entropy, 치환 방향 entropy (3개)를 추가한다.
5. Gene-specific AASP 존재 여부: fold의 훈련 데이터에서 10명 이상 관찰된 조합만 사용한다. 개수는 fold별로 다르다.
6. TP53, ATRX, RB1 동반 변이 및 변이량 조합 7개 추가.
7. Logistic Regression: C=0.1, L2, lbfgs, balanced, max_iter=400.
8. 원본 변이 행의 문자열 전체 일치 기준으로 그룹을 만들고 StratifiedGroupKFold(5, seed=0) 사용.

원본과 같은 CV를 재현하는 것을 우선한다. 원본 문자열 그룹은 토큰 순서가 다르거나 동일 유전자 구성인 샘플의 교차 fold 배치를 막지 못할 수 있으므로 일반화 평가에는 정규화 그룹 등 추가 검증이 필요하다.
고정 hotspot 목록은 원본의 예시 목록이지 종양학적으로 완전한 목록이 아니다.

## 5. 결과 파일

실행하면 `outputs/v12/`에 생성된다. 입력 파일로 필요하지 않다.

| 파일 | 내용 |
| --- | --- |
| metrics.json | OOF Macro F1, fold 점수, feature 수, 모델 설정, 데이터 SHA256, 환경 정보 |
| oof_predictions.csv | 각 학습 샘플의 검증 fold, 정답, 예측 |
| class_metrics.csv | 암종별 precision, recall, F1, support |
| submission.csv | --test 옵션 지정 시에만 생성 |

OOF Macro F1은 모든 샘플의 out-of-fold 예측을 모아 계산한다. fold Macro F1 평균과 다를 수 있다. CV 점수는 리더보드 점수와 동일하지 않다.
JSON은 실험을 비교하기 위한 기록이며 학습 모델이나 가중치 파일이 아니다.

## 6. GitHub 협업 방법

코드 및 환경 파일을 저장소에 올린 후 팀원은 pull한다.
의존성을 수정하려면 `uv add 패키지명` 또는 pyproject 수정 후 `uv lock`을 실행하고 pyproject.toml과 uv.lock을 함께 커밋한다.
실험은 별도 브랜치에서 진행하고, 버전·CV·OOF 결과를 PR에 기록한다.
