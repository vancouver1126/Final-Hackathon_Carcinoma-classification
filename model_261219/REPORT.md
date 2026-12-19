# TEAM05 Logistic Regression 제출 후보 · 2026-12-19

## 결론 및 범위
- 최종 알고리즘: 단일 multinomial Logistic Regression (L2, lbfgs, C=0.1, balanced, max_iter=400, 기본 tol=1e-4). 모델 내부 random_state=None (lbfgs); inner SGKF seed=42. 앙상블, 블렌딩, 라벨 강제 보정 없음.
- 원본 Train 6,201행, 26 클래스, 4,384 유전자. SHA-256: `92418b8441d058cfc68e939dd88725610750be4bc8edc51253cffc72fc4fc0ab`.
- 5개 seed 각각 5-fold SGKF, Binary MD5 그룹(5,703개), All-WT 94개 각각 별도 그룹. Fold hash: 42 `6418215a70f1`, 7 `5d5802be5e6e`, 13 `f19720e5e1d8`, 21 `3050a685d169`, 2026 `1a52f89083bc`. 모두 팀 기준과 일치. 777 미사용.
- C00 원래 V12+M2 LR 대비 5 seed 평균 pooled OOF Macro F1 +0.0092292456, 23/25 fold 엄격 우세: 팀 수치 기준 통과. LR 선정 후 추가 튜닝하지 않고 전체 Train으로 동일 설정 재학습.
- 팀 강건성 스크립트 미확보(공통 브랜치 해당 폴더에 없음), 강건성 점수 미측정. 팀 지정 Python 3.12에서의 재실행 미완료. 현재 Python 3.13.5에서 공통 hash 일치. 표준 유전암호표와 지도학습 조회 피처의 팀 규정 허용 확인 필요. **따라서 모든 조건 완료 또는 최종 공식 승인으로 표시하지 않음.**
- 과거 V45의 Test 사후 분석 이력이 이전 연구 기록에 존재함. 이번 LR의 학습/CV/설정 선택 과정에는 Test를 읽지 않았으며, 모델 고정 후 최종 추론 및 산출물 정합성 확인만 수행. 과거 분석이 연구 판단에 영향을 주지 않았음을 완전히 독립적으로 증명할 수는 없음.

## 공통 CV 결과
|Seed|C00 OOF|LR OOF|Δ|우세 Fold|
|---:|---:|---:|---:|---:|
|42|0.491413|0.499402|+0.007989|5/5|
|7|0.482487|0.490807|+0.008319|5/5|
|13|0.487960|0.495157|+0.007197|4/5|
|21|0.485391|0.498764|+0.013372|5/5|
|2026|0.487798|0.497067|+0.009269|4/5|
|평균|0.487010|0.496239|+0.009229|23/25|

- LR 평균 Log Loss 1.686402 (C00 1.779951), 평균 CV 피처 6,584.4개, 평균 train-validation Macro F1 gap 0.299927, LR 수렴 경고 0/25.
- P00 경량화 대조군은 15/25 fold까지만 완료. 정식 채택 수치 비교는 전체 25 fold가 있는 C00 대비임.
- 같은 분할에서 탐색한 설정 수: 보존된 NPZ의 distinct case ID 기준 최소 54/9/5/4/4개 (seed 42/7/13/21/2026 순). seed42는 폴더+case ID 기준 55개(동일 이름 재사용 포함). 저장된 fit 기록 수 147/37/25/20/20. 이는 중복 재현 체크포인트를 포함할 수 있고 NPZ 없이 끝난 파일럿·실패 시도는 포함하지 않은 하한. Seed42에서 반복 설정 탐색이 있었으므로 선택 낙관 편향 가능성. 나머지 seed 역시 같은 Train 재분할이지 독립 외부 검증이 아님.

## 피처와 추론
기존 P00(V12+M2, Binary support>=5) + 유전자별 type 120, count 30, position 100, exact 100, 코돈 7, 조회 54, 유형 shrinkage 5. 학습 fold support>=5 및 chi-square 선별, 동일 학습 열 제거. 표기 정규화 미적용, 정확한 토큰 중복 제거만. 코돈은 가능한 단일염기 경로의 대리 표현, 실제 DNA 서열 또는 관측된 SBS 아님. 조회는 암종별 유사도·희귀 변이 근거와 gate만 사용하며 train은 inner group cross-fit, valid는 outer train 참조, full-train 추론은 train 참조를 고정하고 각 query의 동일 Binary 그룹 및 정확한 지문을 점수에서 제외. Test 행끼리 참조하지 않음. 새 추론 reference 구현을 Train의 group-disjoint held-out 12행에서 CV reference와 대조했고, Test 두 행의 단일/배치 조회 출력 일치 확인(형식 또는 분포 탐색 아님). 전체 파이프라인의 모든 Test 행에 대한 단일/배치 동등성 테스트는 수행하지 않음.

최종 7,232개: Binary 4,171, Nonsense/Frameshift 1,331, Gene-specific AASP 543, Global/Non-hotspot AASP 각 380, type/count/position/exact 350, interaction 7, codon 7, shrinkage 5, lookup 54, entropy 3, burden 1. Full train에서 같은 support 기준을 만족하는 열이 증가해 6,500개 목표를 넘었으나 재조정하지 않음. 190 iterations, convergence warning 0. 학습/추론 코드는 `kit/fit_predict_q07.py`.

## 공유 자료 및 검증
- OOF: `lr_hierarchy/Q07_oof_s{seed}_PRIVATE.csv`, 각 6,201행, ID/fold/y_true/y_pred + 알파벳 순 26 확률, ID 고유, 결측 0, 합계 1(최대 오차 2.11e-15).
- Test: `submission_candidate/TEAM05_고은_Q07_pred_proba.csv` 2,546행, ID + 알파벳 순 26 확률, sample_submission ID 순서, 결측 0, 합계 1(최대 오차 2.22e-15).
- 최종 라벨 파일: `submission_candidate/TEAM05_Q07_submission.csv`, ID/SUBCLASS, 확률 argmax와 일치. 제출 사이트에 업로드하지 않음. LB 미측정.
- SHA-256 submission: `11bb07d9d20c882f5ed58037a8abeccbdc11105041b3c2444bd6a2f331f2c817`; pred_proba: `190f394799000aaa276f62fe37859798c865797d1681b54bae1e1d44e6ac0558`.
- 실행 환경: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3. 팀 Python 3.12의 동일 패키지 환경에서 `--verify-only` 재실행 필요. 환경이 달라 결과가 달라지면 보고하고 재현 검증.
- 행 단위 OOF와 Test 확률/제출, NPZ는 비공개 Discord 공유용. GitHub에는 소스와 비행 단위 집계 보고서만 공유. 원본 Train/Test는 ZIP에 포함하지 않음.

## 재현 방법 (ZIP 루트)
```bash
python -m pip install -r requirements_submission.txt
python make_common_folds.py --train /path/to/train.csv --verify-only
# CV는 기존 NPZ가 있으면 해당 fold를 skip. 독립 재실행 시 Q07 NPZ를 별도 보관한 뒤 실행.
for seed in 42 7 13 21 2026; do
  python kit/run_lr_hierarchy.py --train /path/to/train.csv --seed "$seed" --folds 0 1 2 3 4 --workers 2 --cases Q07_AllCombined
done
python kit/fit_predict_q07.py --train /path/to/train.csv --test /path/to/test.csv --sample /path/to/sample_submission.csv --out ./reproduced_submission
```
CV 재실행은 Linux fork 환경에서 수행. macOS에서는 팀 환경에서 fork 지원과 메모리 확인. OOF 집계 재실행은 `lr_hierarchy/update_replication.py --prior-zip <이전 Q07 replication ZIP>` 사용. 전체 Train inference 재실행은 prior ZIP 없이 위 학습·추론 코드로 가능. 강건성 공통 스크립트는 확보 후 동일 설정에서 validation만 변형하여 별도 평가하고, 선정 모델은 튜닝하지 않음.
