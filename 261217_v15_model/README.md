# TEAM05 V15 Logistic Regression 공유 코드

V15 = **V12 전체 피처 + Gene × Mutation Type**. V41의 M2 추가 모델이나 V36 앙상블이 아니다. 원본 `TEAM05_V15_feature_experiments.zip`의 피처 코드 3개와 패키지 lock을 그대로 보존하고, V15만 실행하는 `run_v15.py`를 추가했다.

## 실행

이 폴더로 이동한 뒤 Python 3.12와 uv를 사용한다.

```bash
uv sync --locked
uv run python run_v15.py --train /path/to/train.csv --out outputs/v15_binary_seed42
```

기본값: 원본 전체 Binary 변이 유전자 패턴 기준 StratifiedGroupKFold 5-fold, seed42, LR C=.1/balanced/lbfgs/max_iter400. All-WT 행도 하나의 동일 그룹으로 유지한다. ID와 그룹 키는 모델 입력에서 제외한다.

```bash
# 학습 없이 파서/그룹/피처 열 수만 점검
uv run python run_v15.py --train /path/to/train.csv --audit-only --out outputs/audit

# 한 Fold만 실행 후 나머지 이어서 실행
uv run python run_v15.py --train /path/to/train.csv --folds 1 --out outputs/v15_binary_seed42
uv run python run_v15.py --train /path/to/train.csv --out outputs/v15_binary_seed42

# 예전 raw-string group, seed0 비교
uv run python run_v15.py --train /path/to/train.csv --split raw --seed 0 --out outputs/v15_raw_seed0
```

동일 데이터·코드·설정·버전의 완료 Fold 체크포인트는 재사용한다. 하나라도 다르면 덮어쓰지 않고 중단하므로 새 출력 폴더를 사용한다. 일부 Fold만 실행했을 때 `metrics.json`의 `is_full_oof=false`이며 전체 OOF로 비교하면 안 된다. 원본 Train은 본인이 보유한 데이터를 지정한다. Test 추론/제출 코드는 포함하지 않았다.

## 피처 구성

| 블록 | V15 사용 |
|---|---|
| 유전자별 Binary 변이 여부, 변이 유전자 수 | 포함 |
| Global AASP와 non-hotspot AASP | 포함, 각각 10k/(n+10) |
| Entropy 3개 | 포함 |
| Gene-specific AASP | 포함, 훈련 Fold carrier>=10 |
| TP53/ATRX/RB1 관련 조합 7개 | 포함 |
| Gene × Type (miss/syn/trunc/other) | 추가, 훈련 Fold carrier>=3 |

피처 지원도는 각 outer training Fold에서만 선택한다. validation에서 관찰된 빈도로 열을 선택하지 않는다. 기본 파서에서는 셀 내 공백 분리 후 동일 토큰 중복 제거를 유지한다. 다른 정규화/복합 변이 파서를 추가하지 않는다.

### HOTSPOTS는 유지된다

`v12_features.py`의 12개 고정 목록:

- IDH1 R132H, BRAF V600E
- TP53 R175H, R248Q, R248W, R273H, R273C
- PIK3CA E545K, E542K, H1047R
- POLE P286R, V411L

별도 hotspot 여부 이진 피처는 아니다. **non-hotspot AASP를 계산할 때 이 목록의 변이를 제외하는 기준**이다. Global AASP에는 해당 missense도 포함된다. 전체 암종의 모든 hotspot 목록이라는 뜻은 아니다.

### TP53/ATRX/RB1 조합도 유지된다

1. ATRX 또는 RB1 변이 여부
2. TP53 × RB1
3. TP53 × ATRX
4. ATRX × RB1
5. ATRX × log1p(변이 유전자 수)/5
6. RB1 × log1p(변이 유전자 수)/5
7. TP53 × log1p(변이 유전자 수)/5

## 파일과 산출물

- `run_v15.py`: V15 전용 실행/체크포인트/OOF/암종별 평가.
- `v12_features.py`: 원본 V12 피처 모듈, 수정 없음.
- `extra_features.py`: 원본 Gene×Type/Gene×Position 모듈, 수정 없음. V15 실행은 `run_v15.py`를 사용한다.
- `experiment.py`: 원본 의존 모듈. 직접 실행하면 과거 여러 후보 실험이 실행되므로 V15만 재현하려면 전용 스크립트를 사용한다.
- `pyproject.toml`, `uv.lock`: 원본 Python3.12/pinned package 환경.
- `source_provenance.json`: 원본 코드 일치/파일 SHA256와 공유본 검증 범위.

학습 출력: `fold1.npz`~`fold5.npz`, `fold_metrics.csv`, `feature_audit.csv`, `config.json`, `oof.csv`, `oof_probabilities.csv`, `class_metrics.csv`, `metrics.json`. 확률 CSV는 **ID + 26개 암종 확률**, true/fold/pred는 별도 OOF CSV다. Fold 선택 열은 체크포인트의 pair_columns/type_columns에 저장한다. 학습 classifier 자체의 저장/최종 전체Train 추론은 이 실행 코드 범위에 포함하지 않는다.

## 기존 성능과 검증 범위

원본 V15 기록: raw-string group seed0 OOF Macro F1 **0.48680363**, Binary group seed42 **0.49207523**. 새 공유 폴더에서 재학습하여 만든 점수가 아니다. source_provenance.json에 공유본의 코드/전처리 검증 내용을 기록했다. OS/Python/수치 라이브러리에 따라 완전히 같은 예측이 보장되지는 않는다.

팀원 모델과 정식 앙상블 비교를 하려면 같은 Train 및 ID별 outer Fold를 사용하고, 전처리·피처 선택도 training Fold에서만 수행해야 한다. OOF 파일 형식만으로 누수 없는 생성 과정이 증명되지는 않는다. repeated CV 기반 모델 선택은 독립 외부 검증이 아니다.

원본 데이터, OOF/예측/체크포인트와 개인 로컬 경로는 GitHub에 포함하지 않았다.
