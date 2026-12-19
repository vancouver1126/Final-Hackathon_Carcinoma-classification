# Logistic Regression

체세포 유전자 변이 정보를 활용한 26개 암종 분류 모델입니다.

## Feature Engineering

- Gene Binary 및 유전자별 Nonsense/Frameshift
- Global·Non-hotspot·Gene-specific amino acid substitution pattern (AASP)
- Gene × Mutation Type, Count, Position, Exact Variant
- 표준 유전암호 기반 Codon Spectrum 및 Mutation Type Shrinkage
- 희소·모호 변이 패턴의 암종별 유사도 및 희귀 변이 근거
- Mutation Burden, Entropy 및 Gene Interaction

피처 선택은 학습 Fold 내부에서 수행하며, 조회 피처는 Group Cross-fitting을 적용합니다.

## Model Configuration

| Parameter | Value |
| --- | --- |
| Model | Multinomial Logistic Regression |
| Penalty | L2 |
| Solver | lbfgs |
| C | 0.1 |
| Class weight | balanced |
| Max iterations | 400 |

## Cross-validation

| Metric | Result |
| --- | ---: |
| Mean OOF Macro F1 (5 seeds × 5 folds) | **0.496239** |
| Baseline 대비 개선 | +0.009229 |
| 개선 Fold | 23/25 |

StratifiedGroupKFold (Binary 변이 패턴 기반 그룹), seeds: 42, 7, 13, 21, 2026.

## Usage

```bash
cd 261219_logistic_regression
python -m pip install -r requirements_submission.txt

# Cross-validation
python make_common_folds.py --train /path/to/train.csv --verify-only
python prepare_cv_metadata.py --train /path/to/train.csv
for seed in 42 7 13 21 2026; do
  python kit/run_lr_hierarchy.py --train /path/to/train.csv --seed "$seed" --folds 0 1 2 3 4 --workers 2 --cases Q07_AllCombined
done

# Full-train fit and inference
python kit/fit_predict_q07.py --train /path/to/train.csv --test /path/to/test.csv --sample /path/to/sample_submission.csv --out ./reproduced_submission
```

실행 환경: Python 3.13.5, Linux (CV multiprocessing: fork). 원본 데이터와 행 단위 예측 결과는 저장소에 포함하지 않습니다.

상세 검증 결과 및 제한 사항: [REPORT.md](REPORT.md) · [CV_SUMMARY.csv](CV_SUMMARY.csv).
