# arang OOF 예측 확률 (5조)

## 검증 방식
- StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
- 그룹 = 이진 변이 패턴 (유전자별 WT=0 / 변이=1 패턴이 같은 환자는 같은 그룹, 처음 나온 순서대로 번호 매김. 변이가 하나도 없는 환자는 각자 개별 그룹)
- 지표: OOF 전체 Macro F1 (6,201명)

## 파일
| 파일 | 모델 | OOF Macro F1 |
|---|---|---|
| TEAM05_arang_exp10b_xgb_oof.csv | 실험 10-2 XGBoost (이진 변이 4,384열 + 변이 수 2열 + 변이 유형 10열 + 미스센스 아미노산 방향 비율 380열 = 4,776열, balanced sample_weight) | 0.4736 |
| TEAM05_arang_exp11_lr_oof.csv | 실험 11-1 로지스틱 회귀 (같은 4,776열, MaxAbsScaler + C=0.1, class_weight='balanced') | 0.4080 |
| TEAM05_arang_exp11_ens_oof.csv | 앙상블: 0.4 × 10-2 XGB 확률 + 0.6 × 11-1 LR 확률 | 0.4845 |

## 열 구성
- `ID`: train.csv의 ID (train.csv와 같은 행 순서)
- `fold`: 이 환자가 검증셋이었던 fold 번호 (1~5)
- 26개 클래스 확률: 열 이름 = 클래스 코드 (ACC, BLCA, ... UCEC, 알파벳 순)
- `pred`: 확률이 가장 큰 클래스

## 정답 붙이기
정답(SUBCLASS) 열은 넣지 않았습니다. train.csv를 `ID` 기준으로 붙여서 쓰면 됩니다.

```python
oof = pd.read_csv('TEAM05_arang_exp11_ens_oof.csv')
oof = oof.merge(train[['ID', 'SUBCLASS']], on='ID', how='left')
```
