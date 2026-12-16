# Train-only genomic EDA — Python reproducibility

기존 `src/train_eda.py`, `src/train_eda_extended.py`를 유지하고 `src/eda/`에 후속 EDA 코드를 추가한다. HTML, Streamlit, 원본 데이터, 학습 결과 및 모델 가중치는 배포하지 않는다.

## 실행 환경

Python 3.12, NumPy, pandas, SciPy, scikit-learn, statsmodels, matplotlib, NetworkX. 기존 프로젝트의 uv 환경을 사용한다.

```bash
uv add numpy pandas scipy scikit-learn statsmodels matplotlib networkx
uv run python src/eda/run_eda.py --list
```

## 실행 방법

프로젝트 루트에서 실행한다. 기본 입력은 `data/raw/train.csv`이다. Test 데이터 및 외부 참조 데이터를 사용하지 않는다.

```bash
# 모델 학습 없는 탐색·전처리 감사: 기존 기본 EDA + 신규 3개 분석
uv run python src/eda/run_eda.py --stage descriptive
# 개별 분석
uv run python src/eda/run_eda.py --stage outlier
uv run python src/eda/run_eda.py --stage domain
# 모델 비교는 별도로 실행 (계산량이 큼)
uv run python src/eda/run_eda.py --stage ablation
uv run python src/eda/run_eda.py --stage advanced
uv run python src/eda/run_eda.py --stage extensions
uv run python src/eda/run_eda.py --stage revalidation
# 전체 순서대로 실행
uv run python src/eda/run_eda.py --stage all
```

| Stage | Script | 분석 |
|---|---|---|
| core | 기존 src/train_eda.py | 결측, 희소성, 중복, 레이블 충돌, MI, 동반 변이, PCA/SVD |
| extended | 기존 src/train_eda_extended.py | Jaccard, 치환 분포, 변이량 |
| outlier | train_outlier_eda.py | IQR/MAD, log, Isolation Forest, 다중 변이 |
| preprocessing | train_preprocessing.py | Binary/Count/Type/Position, 희귀 표현 유지율, AA Spectrum |
| domain | train_domain_eda.py | 변이 표기, 참조 AA, 동의·비동의, 위치 |
| ablation | train_domain_ablation.py | 세 가지 도메인 표현 비교 (5-fold LR) |
| advanced | audit_fast.py | 변이량 보정 MI, coverage, NN, entropy, gene network, top60 LR |
| extensions | model_extensions_convergence.py | 조건부·조합 비교, learning curve, hierarchy, uncertainty, 반복 한도 2000 |
| revalidation | revalidate.py | 전체 후보 sparse feature block 비교, LR 수렴 진단 |

결과는 `results/eda_reproduction/` 아래 JSON/CSV/그림으로 저장한다. `extensions`는 같은 출력 폴더의 `advanced` 집계 JSON을 읽어 갱신한다. 다른 Train 파일이나 코드 버전을 비교할 때는 별도 `--out` 경로를 사용한다. 실행 중간에 작성된 결과는 완료 결과가 아닐 수 있으므로 로그 및 status 확인이 필요하다.

## 검증·제약

- 신규 7개 분석 스크립트는 기존 재현 코드에서 가져온 원본이다. 실행 경로를 통합하는 runner만 추가했다. 기존 분석별 parser 정책은 서로 다를 수 있으므로 집계 분모와 버전을 확인한다.
- 전처리/도메인 표현 감사 일부는 fold 0만 사용한다. 전체 Train의 군집·통계·암종별 이상치 기준은 탐색 전용이다. 모델에 쓰는 vocabulary, feature selection, scale, graph는 training fold에서 학습한다. 실제 조절 네트워크나 기능적 epistasis를 입증하지 않는다.
- 학습 Fold에서 처음 등장한 binary pattern 순서로 그룹 ID를 생성한다. 전체 Train에서 그룹을 구성하되 train/validation 분할에만 사용한다. 기존 baseline.py에서 np.unique로 그룹을 정렬했다면 seed가 같아도 Fold 배정이 달라질 수 있다. 비교 전 row별 Fold 배열 일치를 확인한다. 기존 core의 fold_assignments_local.csv는 로컬 전용이다.
- OOF를 반복 사용해 모델을 선택한 결과는 독립적인 일반화 성능이 아니다. 논문·외부 DB의 유전자 관계나 점수는 Feature로 사용하지 않는다.
- 신규 패키지의 소스 문법 검사 및 parser 예시 검증은 수행했다. 전체 Train 모델 재학습이나 사용자 Mac에서의 실행은 이번 패키징 작업에서 수행하지 않았다. 기존 결과와 정확한 수치 재현은 라이브러리 버전 및 환경에 따라 달라질 수 있다.

## GitHub 공유

원본 `data/`, `results/`, `.venv/`, `__pycache__/`를 추적하지 않는다. `git add src/eda docs/EDA_CODE_README.md`처럼 필요한 경로만 지정한다. 원본 데이터, row별 fold 배정, 환자별 예측 및 모델 가중치는 커밋하지 않는다.
