# 재현 기준 및 출처

- 원본: v9_experiments.py의 build() / v11.py의 combo 설정.
- 과거 실행 기록: v12_rerun.json. 원본에는 fold별 행 인덱스와 예측이 들어 있어 공유용 저장소에는 점수 집계만 남겼다.
- V14 원본은 확인되지 않았으므로 여기에는 포함하지 않는다.
- 기존 원본에서 V12 combo에 사용하지 않는 실험 분기, 별도 기능군, hotspot indicator, synonymous 요약 계산은 제거했다. 피처 수식 및 학습 조건은 유지했다.
- 이 기록 파일은 학습 시 읽지 않는다.

## 이번 검증 결과

- Linux / Python 3.12.16 / uv 0.13.15에서 실제 `uv sync --locked` 성공.
- 원본 6,201개 샘플로 `uv run --locked python train.py` 실행, OOF 0.4754772479049209.
- 과거 V12 예측 6,201/6,201 및 fold 배정 6,201/6,201 일치.
- 단위 테스트 2개 성공, 가상 데이터로 test 제출 파일 생성 성공.
- 실제 test 데이터와 다른 OS에서 실행한 것은 아니다.
- retraining_verified.json에 이번 실행 집계·환경·해시 기록을 보존했다.
