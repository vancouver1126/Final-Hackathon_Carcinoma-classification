# TEAM05 | Logistic Regression — 2026-12-19

단일 multinomial LR (L2, lbfgs, C=0.1, balanced, max_iter=400). 공통 5 seeds × 5 folds SGKF 평균 OOF Macro F1 **0.496239**, C00 대비 **+0.009229**, 우세 23/25. 최종 후보이며 공식 팀 승인 및 공통 강건성 검증은 아직 미완료입니다. 자세한 조건과 한계는 [REPORT.md](REPORT.md), seed별 집계는 [CV_SUMMARY.csv](CV_SUMMARY.csv)를 참고하세요.

## 재현
원본 데이터는 저장소 밖에 준비합니다. 실행 기록 환경은 Python 3.13.5이며 팀 지정 3.12 재검증은 남았습니다. CV runner는 Linux fork 기반입니다.

```bash
cd model_261219
python -m pip install -r requirements_submission.txt
python make_common_folds.py --train /path/to/train.csv --verify-only
python prepare_cv_metadata.py --train /path/to/train.csv
for seed in 42 7 13 21 2026; do
  python kit/run_lr_hierarchy.py --train /path/to/train.csv --seed "$seed" --folds 0 1 2 3 4 --workers 2 --cases Q07_AllCombined
done
python kit/fit_predict_q07.py --train /path/to/train.csv --test /path/to/test.csv --sample /path/to/sample_submission.csv --out ./reproduced_submission
```

`prepare_cv_metadata.py`는 기존 검증용 메타데이터를 Train에서 재생성하는 배포용 보조 코드이며, 기존 Logistic Regression 학습·피처·추론 소스는 변경하지 않았습니다. 원본 데이터, 행 단위 OOF, Test 확률 및 submission, checkpoint, 학습된 lookup reference는 GitHub에 포함하지 않습니다. 로컬 산출물 역시 비공개 공유만 하세요. 기존 실험 ID(`Q07_AllCombined`)는 동일 설정 재현을 위해 코드에서 유지합니다. 보고서의 기존 ZIP 전용 집계 명령은 공개 패키지에 포함되지 않습니다.
