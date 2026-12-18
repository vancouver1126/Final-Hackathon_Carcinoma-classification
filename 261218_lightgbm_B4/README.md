# TEAM05 | B4 — LightGBM 단일 모델 (extra_trees, seed 5개 평균)

## 1. 개요

- **모델:** B3 feature + LightGBM(extra_trees) 단일 모델 구성. 같은 설정에서 샘플링 seed만 다른 5개 모델의 확률을 평균한다. 다른 모델(LR 등)과의 앙상블은 하지 않는다.
- **파일:** `train_predict_B4.py` 하나로 전처리, 학습, 검증(`--cv`), 추론, 제출 파일 생성까지 한다. 다른 코드를 불러오지 않는다.
- 외부 데이터와 사전학습 모델을 쓰지 않는다.

## 2. 실행 방법

### 2-1. uv로 실행 (권장)

이 폴더의 `pyproject.toml`·`uv.lock`으로 환경을 만든다. 버전은 팀 공통 환경(V12)과 같고 lightgbm만 추가했다. 이 폴더 안에서만 적용되며, 다른 폴더(예: `261217_logistic_regression`)의 환경에는 영향이 없다.

**데이터 준비:** 대회에서 받은 원본 CSV를 이 폴더의 `data/raw/`에 복사한다. 원본 CSV는 Git에 올리지 않는다(`.gitignore`로 제외, `data/raw/.gitkeep`만 올린다).

```text
261218_lightgbm_B4/data/raw/train.csv              # --cv에 필요
261218_lightgbm_B4/data/raw/test.csv               # 제출 파일 생성 시에만 필요
261218_lightgbm_B4/data/raw/sample_submission.csv  # 제출 파일 생성 시에만 필요
```

```bash
cd 261218_lightgbm_B4
uv sync --locked                     # 처음 한 번: 환경 설치 (.venv 생성)

# 검증: train만으로 group 5-fold OOF (test를 읽지 않는다)
uv run --locked python train_predict_B4.py --data-dir data/raw --cv

# 검증 + OOF 확률 저장 (블렌딩·검증용, GitHub 업로드 금지)
uv run --locked python train_predict_B4.py --data-dir data/raw --cv --oof-out outputs/oof_B4.csv

# 제출 파일 생성: 전체 train으로 학습 후 test 추론 (test.csv, sample_submission.csv 필요)
uv run --locked python train_predict_B4.py --data-dir data/raw --out outputs/submission_B4.csv
```

- Python 3.12가 필요하다. 없으면 `uv python install 3.12`를 먼저 실행한다.
- macOS는 처음에 `brew install libomp`가 필요하다(LightGBM이 OpenMP를 쓴다).
- 데이터 위치가 다르면 `--data-dir`만 바꾼다(예: 팀 V12 폴더의 데이터를 그대로 쓰려면 `--data-dir ../261217_logistic_regression/data/raw`).
- `uv sync --locked`는 커밋된 `uv.lock`과 같은 버전으로 설치하며 lock 파일을 수정하지 않는다.

### 2-2. 다른 Python 환경에서 실행

```bash
pip install numpy pandas scipy scikit-learn lightgbm==4.7.0 joblib
python train_predict_B4.py --data-dir <데이터 폴더> --cv
```

### 2-3. 옵션

- `--data-dir` 기본값은 `/data`다. 이 폴더에 `train.csv`, `test.csv`, `sample_submission.csv`가 있어야 한다(`--cv`는 `train.csv`만 필요).
- `--out` 기본값은 `/data/submission_B4.csv`다. 위 예시처럼 `outputs/` 아래로 지정하는 것을 권장한다.
- `--model-out <경로.joblib>`: 학습한 전처리·모델을 저장한다(선택).
- `--oof-out <경로.csv>`: `--cv`에서 OOF 확률을 저장한다(검증용, 선택).
- train.csv의 SHA-256이 팀 기준과 다르면 경고를 출력한다.
- 단일 스레드로 실행한다. `--cv`는 약 15분, 제출 파일 생성은 약 5분 걸린다(개발 환경 기준).

### 2-4. 라이브러리 버전

| 라이브러리 | uv 환경 (이 폴더의 `uv.lock`, 재현 확인됨) | 개발 검증 환경 (재현 확인됨) |
|---|---|---|
| Python | 3.12 | 3.13.18 |
| numpy | 2.3.5 | 2.5.3 |
| pandas | 2.2.3 | 3.0.5 |
| scipy | 1.17.0 | 1.18.1 |
| scikit-learn | 1.8.0 | 1.9.1 |
| lightgbm | 4.7.0 | 4.7.0 |
| joblib | 1.6.0 | 1.6.0 |

- 두 환경에서 `--cv` 결과가 같다: seed 42 fold F1과 OOF 0.4899가 같고, OOF 예측이 100% 일치하며 확률 차이가 0이다(Linux x86_64에서 확인). macOS 등 다른 OS에서의 실행 결과는 따로 확인하지 않았다.

## 3. 모델의 데이터 흐름

1. **P1 표기 정규화** (행 단위 고정 규칙, fit 없음)
   - 셀 앞뒤 공백, 소문자 `wt` → `WT`, 구분자 `; , |` → 공백, `p.`·`p.( )` 제거, 세 글자 아미노산 → 한 글자(`Arg132His` → `R132H`), `Ter` → `*`, 대소문자, frameshift 전체 표기(`K16Rfs*5` → `K16fs`)를 기존 파서 형식으로 맞춘다.
   - 이미 파서가 인식하는 토큰은 바꾸지 않는다. 변환 결과가 인식될 때만 채택한다. 결측은 결측 그대로 둔다.
   - `X` 표기는 바꾸지 않는다(원문 유지 → Other). `*261*`, 음수 위치 frameshift(`-287fs`)도 Other로 둔다.
   - train에 적용하면 바뀌는 셀이 0개다. 따라서 CV 결과는 정규화 전과 같다.
2. **파서:** 셀을 공백으로 나누고 같은 셀 안의 중복 토큰을 제거한다. 유형: missense, synonymous, nonsense(`R213*`), frameshift(`K16fs`), inframe_indel, complex, other. `WT`는 변이 없음, 빈 값·NaN은 WT와 같이 처리한다.
3. **feature** (어휘·최소 인원은 train으로만 fit, test에는 transform만)
   - 유전자 × 변이 유형 4그룹(mis / trunc / syn / oth) 0/1, 학습 데이터 3명 이상
   - exact hotspot(missense·nonsense 정확한 치환) 0/1, 학습 데이터 5명 이상
   - 샘플별 변이량 16개(변이 유전자 수, 토큰 수, 유형별 개수·비율, log 토큰 수, all-WT 여부). all-WT의 비율은 NaN
   - 아미노산 치환 개수(ref→alt, 표준 20종 missense) 고정 380열
   - 유전자 × 표기상 위치(missense) 0/1, 학습 데이터 5명 이상
4. **모델:** LightGBM multiclass, num_leaves 7, min_child_samples 10, reg_lambda 1, n_estimators 100, learning_rate 0.1, **extra_trees=True, colsample_bytree 0.8**, zero_as_missing=False, deterministic=True, force_col_wise=True, num_threads 1, random_state 42. `feature_fraction_seed`·`bagging_seed`·`extra_seed`를 42~46으로 바꾼 5개 모델의 확률 평균으로 예측한다.
5. test 행은 서로 독립적으로 변환·예측한다(다른 test 행의 정보, 행 수, 분포를 쓰지 않는다). ID와 행 순서는 feature로 쓰지 않는다.

## 4. 검증 결과 (OOF Macro F1, train만 사용)

- CV: 변이 유무(0/1) 패턴 기준 StratifiedGroupKFold(5, shuffle, seed), all-WT 샘플은 각자 개별 그룹. 같은 분할에서 비교했다.

| 분할 seed | B3 (이전 제출 모델) | **B4** | 차이 | B4가 나은 fold |
|---|---:|---:|---:|---:|
| 42 | 0.4783 | **0.4899** | +0.0116 | 5/5 |
| 7 | 0.4804 | **0.4919** | +0.0115 | 5/5 |
| 13 | 0.4792 | **0.4883** | +0.0091 | 5/5 |
| 평균 | 0.4793 | **0.4900** | +0.0107 | 15/15 |

- seed 42 fold F1: 0.4732 / 0.5003 / 0.5118 / 0.4679 / 0.4855, 정확도 0.4962.
- 과적합 지표(3개 분할 평균, B3 → B4): 학습−OOF F1 격차 0.326 → 0.290, OOF log loss 1.606 → 1.581, 최대 확률 0.7 이상이면서 틀린 예측의 비율(전체 대비) 1.95~2.08% → 1.29~1.37%.
- seed 7·13 분할은 이전 모델 선택에도 쓴 분할이라 완전히 독립적인 검증은 아니다.
- CV 점수는 리더보드 점수와 같지 않다(B3: CV 0.478, public 0.320).

## 5. 출력 파일과 GitHub 업로드

| 파일 | 생성 시점 | GitHub |
|---|---|---|
| `train_predict_B4.py`, `README.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `data/raw/.gitkeep` | - | 올린다 |
| `.venv/` | `uv sync` 시 | **올리지 않는다** |
| `outputs/` 폴더 전체 | 실행 시 | **올리지 않는다** (커밋 전에 `git status`로 확인) |
| 제출 파일(`--out`) | 제출 파일 생성 시 | **올리지 않는다** (개별 예측) |
| 모델 파일(`--model-out`) | 선택 | **올리지 않는다** |
| OOF 확률(`--oof-out`) | 선택 | **올리지 않는다** (행 단위 산출물) |
| 원본 데이터(`data/raw/*.csv`) | 사용자가 복사 | **올리지 않는다** (`data/raw/.gitkeep`만 올린다) |

## 6. 참고

- 레이블 충돌(KIRC↔KIPAN, LGG↔GBMLGG) 때문에 train에서도 최소 511행은 어떤 모델로도 틀린다(경험적 정확도 상한 91.76%).
- 26개 클래스를 모두 유지하고, 동일 패턴·레이블 충돌 샘플을 삭제하지 않는다.
- 클래스 가중치(balanced), 비-missense 위치, 유전자 역할 점수, hotspot·위치 블록 동시 제거, 정규화 파라미터 조정은 시험했으나 개선이 없어 넣지 않았다.
