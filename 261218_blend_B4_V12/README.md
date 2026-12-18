# TEAM05 | 블렌딩 — B4 LightGBM + V12 Logistic Regression (산술 평균 50:50)

## 1. 개요

- **모델:** B4(LightGBM)와 V12(팀 공통 Logistic Regression)의 test 예측 확률을 0.5 : 0.5로 산술 평균한 뒤, 확률이 가장 큰 암종을 예측한다. 가중치는 미리 정한 값이며 탐색하지 않았다.
- **파일:** `train_predict_blend.py` 하나로 전처리, 두 모델 학습, 검증(`--cv`), 추론, 결합, 제출 파일 생성까지 한다. 다른 코드를 불러오지 않는다.
  - B4 부분은 `261218_lightgbm_B4/train_predict_B4.py`, V12 부분은 팀 V12 `features.py`·`train.py`의 함수와 설정을 그대로 옮겼다(V12 함수에는 `v12_` 접두사를 붙였다).
- **12/18 제출본:** 표기 정규화(P1)는 **끈 상태**로 제출했다. public 리더보드 0.37173.
- 외부 데이터와 사전학습 모델을 쓰지 않는다.

## 2. 실행 방법

### 2-1. uv로 실행 (권장)

이 폴더의 `pyproject.toml`·`uv.lock`으로 환경을 만든다. 패키지 버전은 `261218_lightgbm_B4` 폴더와 같다(팀 공통 V12 환경 + lightgbm). 이 폴더 안에서만 적용된다.

**데이터 준비:** 대회에서 받은 원본 CSV를 이 폴더의 `data/raw/`에 복사한다. 원본 CSV는 Git에 올리지 않는다(`data/raw/.gitkeep`만 올린다).

```text
261218_blend_B4_V12/data/raw/train.csv              # --cv에 필요
261218_blend_B4_V12/data/raw/test.csv               # 제출 파일 생성 시에만 필요
261218_blend_B4_V12/data/raw/sample_submission.csv  # 제출 파일 생성 시에만 필요
```

```bash
cd 261218_blend_B4_V12
uv sync --locked                     # 처음 한 번: 환경 설치 (.venv 생성)

# 검증: train만으로 group 5-fold OOF (test를 읽지 않는다)
uv run --locked python train_predict_blend.py --data-dir data/raw --cv

# 검증 + OOF 확률 저장 (결합 OOF와 B4·V12 각각의 OOF, GitHub 업로드 금지)
uv run --locked python train_predict_blend.py --data-dir data/raw --cv --oof-out outputs/oof_blend.csv

# 제출 파일 생성: 전체 train으로 학습 후 test 추론 (12/18 제출본과 같은 설정)
uv run --locked python train_predict_blend.py --data-dir data/raw --out outputs/submission_blend.csv

# test 결합 확률도 저장
uv run --locked python train_predict_blend.py --data-dir data/raw --out outputs/submission_blend.csv --proba-out outputs/proba_blend.csv
```

- Python 3.12가 필요하다. 없으면 `uv python install 3.12`를 먼저 실행한다.
- macOS는 처음에 `brew install libomp`가 필요하다(LightGBM이 OpenMP를 쓴다).
- 데이터 위치가 다르면 `--data-dir`만 바꾼다(예: `--data-dir ../261218_lightgbm_B4/data/raw`).

### 2-2. 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--data-dir` | `/data` | `train.csv`, `test.csv`, `sample_submission.csv`가 있는 폴더(`--cv`는 `train.csv`만 필요) |
| `--out` | `/data/submission_blend.csv` | 제출 파일 경로. `outputs/` 아래로 지정하는 것을 권장한다 |
| `--proba-out` | 없음 | test 결합 확률 저장(선택) |
| `--cv` | 꺼짐 | test 없이 train group 5-fold 검증만 실행 |
| `--oof-out` | 없음 | `--cv`에서 결합 OOF 저장. 같은 폴더에 `_B4`, `_V12` OOF도 저장한다 |
| `--normalize` | 꺼짐 | P1 표기 정규화를 B4·V12 입력 모두에 적용한다(아래 3-1 참고) |

- train.csv의 SHA-256이 팀 기준과 다르면 경고를 출력한다.
- 단일 스레드로 실행한다. `--cv`는 약 15분, 제출 파일 생성은 약 3분 걸린다(Linux x86_64 기준).

## 3. 모델의 데이터 흐름

1. **입력 읽기:** B4는 기본 방식으로, V12는 원본과 같이 모든 열을 문자열로(기본 결측 문자열 변환 없이) 읽는다. 두 표의 ID 순서가 같은지 확인한다.
2. **B4** (자세한 내용은 `261218_lightgbm_B4/README.md`)
   - 팀 공통 파서(missense, synonymous, nonsense, frameshift, inframe_indel, complex, other)
   - feature: 유전자 × 변이 유형 4그룹(학습 데이터 3명 이상) + exact hotspot(5명 이상) + 샘플별 변이량 16개 + 아미노산 치환 개수 380열 + 유전자 × 위치(5명 이상)
   - LightGBM(num_leaves 7, min_child_samples 10, reg_lambda 1, 100트리, lr 0.1, extra_trees, colsample 0.8) × 샘플링 seed 42~46 확률 평균
3. **V12** (팀 공통 모델 원본 설정)
   - 파서: `WT`가 아닌 셀의 토큰을 공백으로 나누고 중복 제거. missense(`R132H`)·synonymous·stop(`*숫자*`)·other로 구분
   - feature: 유전자 Binary + log 변이량, 아미노산 치환 비율 2종(전체·고정 hotspot 12개 제외), entropy 3종, 유전자별 치환 0/1(학습 데이터 10명 이상), TP53·ATRX·RB1 조합 7종
   - LogisticRegression(C 0.1, class_weight balanced, lbfgs, max_iter 400), 단일 스레드
4. **결합:** `0.5 × B4 확률 + 0.5 × V12 확률` → argmax. 두 모델의 클래스 순서(알파벳 순 26개)가 같은지 확인한다.
5. 어휘·최소 인원·유전자별 치환 선택은 모두 train(검증 시에는 학습 fold)으로만 정한다. test 행은 서로 독립적으로 변환·예측한다. ID와 행 순서는 feature로 쓰지 않는다.

### 3-1. 표기 정규화(P1) 정책

- 12/18 제출본은 **P1을 끈 상태**다(B4·V12 모두 정규화 없음).
- `--normalize`로 켜면 `261218_lightgbm_B4`의 P1 규칙(공백·소문자 `wt`, 구분자, `p.` 접두사, 세 글자 아미노산, `Ter`, 대소문자, frameshift 전체 표기)을 B4와 V12 입력에 똑같이 적용한다. `X` 표기는 바꾸지 않는다.
- P1은 train에서 바뀌는 셀이 0개라 켜도 train 학습·CV 결과는 같다. test 예측만 달라질 수 있다.
- 켤지 여부는 팀 정책 결정 사항이다(DACON 문의 예정). `--normalize`를 켠 V12 경로는 train에서 결과가 같다는 것만 확인했고, test 제출로는 쓰지 않았다.

## 4. 검증 결과 (OOF Macro F1, train만 사용)

- CV: 변이 유무(0/1) 패턴 기준 StratifiedGroupKFold(5, shuffle), all-WT 샘플은 각자 개별 그룹. 같은 분할에서 B4·V12를 학습하고 결합했다.

| 분할 seed | B4 | V12 | **결합 50:50** |
|---|---:|---:|---:|
| 42 | 0.4899 | 0.4783 | **0.5169** |
| 7 | 0.4919 | 0.4768 | **0.5172** |
| 13 | 0.4883 | 0.4775 | **0.5144** |
| 21 (새 분할, 모델·가중치 선택에 쓰지 않음) | 0.4861 | 0.4766 | **0.5165** |
| 평균 | 0.4890 | 0.4773 | **0.5163** |

- seed 42 결합 fold F1: 0.5110 / 0.5281 / 0.5380 / 0.4771 / 0.5234, 정확도 0.5143 (B4 0.4962, V12 0.4699).
- 결합은 네 분할 모두에서 두 단독 모델보다 높다. seed 21은 어떤 선택에도 쓰지 않은 분할이라 선택 편향이 없는 확인이다.
- 시험했으나 채택하지 않은 것: 기하 평균, 가중치 탐색, 클래스별 확률 배율, 스태킹, V15·개선 V12(Gene × Type 추가) 결합. 단독 성능은 오르지만 B4와 겹치는 정보라 결합 성능이 오르지 않았다.
- CV 점수는 리더보드 점수와 같지 않다(12/18 제출: CV 약 0.516, public 0.37173).

## 5. 재현 확인

- `--cv`(seed 42): fold 지문 `6418215a70f1`, B4·V12·결합 OOF가 개발 실험의 OOF와 같다(B4 확률 최대 차이 3.3e-16, V12 0, 결합 예측 100% 일치). OOF Macro F1 B4 0.4899 / V12 0.4783 / 결합 0.5169.
- 제출 파일 생성: 12/18 제출 파일과 **바이트 단위로 같다.** test 결합 확률은 개별 실행(B4 정규화 끔, V12 원본)의 결합과 최대 차이 2.2e-16.
- 확인 환경: Linux x86_64, Python 3.12.3, 이 폴더의 `uv.lock`. macOS 등 다른 OS는 따로 확인하지 않았다.

## 6. 출력 파일과 GitHub 업로드

| 파일 | 생성 시점 | GitHub |
|---|---|---|
| `train_predict_blend.py`, `README.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `data/raw/.gitkeep` | - | 올린다 |
| `.venv/` | `uv sync` 시 | **올리지 않는다** |
| `outputs/` 폴더 전체 | 실행 시 | **올리지 않는다** (커밋 전에 `git status`로 확인) |
| 제출 파일(`--out`), test 확률(`--proba-out`) | 제출 파일 생성 시 | **올리지 않는다** (개별 예측) |
| OOF 확률(`--oof-out`) | 선택 | **올리지 않는다** (행 단위 산출물) |
| 원본 데이터(`data/raw/*.csv`) | 사용자가 복사 | **올리지 않는다** |

## 7. 참고

- 레이블 충돌(KIRC↔KIPAN, LGG↔GBMLGG) 때문에 train에서도 최소 511행은 어떤 모델로도 틀린다(경험적 정확도 상한 91.76%).
- 26개 클래스를 모두 유지하고, 동일 패턴·레이블 충돌 샘플을 삭제하지 않는다.
- V12의 고정 hotspot 12개와 TP53·ATRX·RB1 조합은 원본 V12의 도메인 지식 기반 설정이다(팀 결정에 따라 유지).
