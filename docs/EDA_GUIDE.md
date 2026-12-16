# Team 05 — 암종 분류 Train-only EDA

## 연구 목표
유전체 변이의 유전자·유형·위치·정확 치환·동반 변이·변이량 정보가 26개 SUBCLASS 분류에 기여하는지 확인한다. 생물학적 중요성과 모델 분류력은 구분한다.

## 분석 목록
| STEP | 분석 | 목적 | 상태 |
|---|---|---|---|
| 01 | Data quality / sparsity / constant features | 결측, 중복 ID, WT 비율과 상수 열 | 기존 보고서 및 코드 |
| 02 | Class imbalance | 클래스별 표본 수, Macro F1 필요성 | 기존 보고서 및 코드 |
| 03 | Duplicate / label conflict / accuracy bound | 동일 입력의 분류 한계, encoding 정보 손실 | 기존 보고서 및 코드 |
| 04 | Mutation burden | 변이 유전자 수의 암종별 분포 | 기존 보고서 및 코드 |
| 05 | Mutation type / parser validation | 유형 분류와 예외 표기 검증 | 기존 보고서 및 코드 |
| 06 | Gene frequency / pan-cancer | 유전자별 변이 보유 샘플 빈도 | 기존 보고서 및 코드 |
| 07 | One-vs-Rest / pairwise | 암종별 빈도 차이와 유사 암종 비교 | 기존 보고서 및 코드 |
| 08 | Recurrence / position / singleton | 정확 치환과 위치의 반복성 및 희소성 | 기존 보고서 및 코드 |
| 09 | Co-occurrence / exclusivity | Fisher, OR, BH FDR, CMH 및 민감도 분석 | 기존 보고서 및 코드 |
| 10 | PCA / SVD / L2-SVD | 설명분산, loading, 변이량 상관, silhouette | 기존 보고서 및 코드 |
| 11 | Jaccard similarity | WT 공유를 제외한 변이 집합 유사도 | 이번 원본 재실행 완료 |
| 12 | UMAP + Jaccard | 비선형 이웃 구조 | 선택 실행 코드, 미실행 |
| 13 | Amino acid substitution spectrum | 단백질 치환 유형별 분포 | 이번 원본 재실행 완료; SBS96 대체 기술통계 |
| 14 | Observed mutation burden | 변이 유전자 수, 토큰 수, missense 수 | 이번 원본 재실행 완료; 임상 TMB 아님 |

기존 STEP 01–10은 기존 스크립트와 HTML을 보존하였다. 이번 패키지 작성 시 STEP 01–10 전체를 새로 실행한 것은 아니다. STEP 11, 13, 14는 업로드된 train(2).csv로 재실행하였다. STEP 12는 umap-learn 설치 후 수행한다. 정식 SBS96 분석에는 DNA 치환 및 주변 염기 정보가, 임상 TMB에는 적격 체세포 변이 수와 분석 가능 영역이 필요하다.

## 핵심 해석
- 기존 보고서에 따르면 동일 입력과 서로 다른 레이블의 충돌이 존재한다. 완전히 동일한 원본은 파생 feature로 구분할 수 없다. 그룹화는 레이블 통합이 아니라 검증 분할을 위한 것이다.
- TP53, BRAF, IDH1 등 공통 변이의 존재 여부만으로 암종을 확정하지 않는다. 변이 위치·정확 치환·다른 유전자 조합의 추가 정보량을 검증한다.
- 변이량, 표본 수, 중복, 코호트 차이는 유전자 연관성을 교란할 수 있다. Fisher/CMH 결과는 인과성이나 생물학적 상호작용의 증거가 아니다.
- 반복 관찰 변이는 생물학적으로 검증된 hotspot과 동일하지 않다. WT는 기록된 변이가 없다는 의미이며 전체 염기에서 변이 부재가 확인된 것은 아니다.
- PCA/SVD loading은 지도학습 중요도가 아니다. L2-SVD의 설명분산은 정규화된 입력 기준이다.
- 재실행한 추가 분석: 6201개 행, 4384개 유전자, all-zero binary 94개, missense 토큰 161051개, 아미노산 치환 유형 241종.

## 대회 및 검증 원칙
1. Test는 최종 추론에만 사용. Test EDA, Test 간 비교, Test 집계 및 ID/행 순서 활용 금지.
2. 외부 논문은 해석용. 외부 유전자/경로/물리화학 수치표를 모델에 적용하기 전 운영진 확인. 이전 Test 열람 이력에 대해서도 운영진에 확인 권장.
3. 모든 전처리 fit, 반복 변이 기준, feature selection, 튜닝은 학습 fold 안에서 수행.
4. Binary 동일 패턴 기준 StratifiedGroupKFold(5, seed 42)를 공통 검증 후보로 사용. 클래스 분포와 그룹 겹침 확인. 일반 stratified CV는 비교용.
5. 전체 Train을 탐색한 이후 만든 holdout은 완전 미탐색 독립 데이터라고 주장할 수 없다. 모델 선택/평가 분리, OOF Macro F1, 클래스별 F1 및 혼동행렬 보고.
6. 원본 데이터 및 샘플 단위 산출물/노트북 출력은 공개 저장소에 올리지 않는다. 운영진이 허용한 경우에만 집계 결과를 공유한다.

## STEP 15–23 추가 연구 계획 (미실행)
| STEP | 분석 | 실행 설계 |
|---|---|---|
| 15 | Amino acid physicochemical | 전하/극성/소수성 변화. 외부 수치표/분류표의 허용 범위 확인 후 적용. 병원성 단정 금지 |
| 16 | Mutual information | Binary discrete MI, 클래스 불균형 고려, permutation null 및 학습 fold 내 선정 |
| 17 | Conditional mutation | 공통 변이 보유자 중 다른 유전자 비교: Fisher/BH, 효과 크기, 표본 수 및 변이량 보정. 완전 동일 입력은 분류 불가 |
| 18 | Burden-adjusted gene analysis | 대상 유전자를 제외한 변이량으로 층화 CMH 또는 회귀, FDR, CI, 희소/분리 문제 표시 |
| 19 | Feature stability | Group CV 학습 fold별 MI/빈도차/반복 변이 순위, 선정 횟수와 순위 변동. 동일 CV의 재선정 편향 방지 |
| 20 | Entropy / hotspot concentration | 유전자·위치의 Shannon entropy, 최빈 위치 비율, 표본 수 및 단백질 영역 정보 부족 고려 |
| 21 | Truncating-like / multi-hit | nonsense-like, frameshift-like 비율과 동일 유전자 복수 토큰. biallelic hit으로 단정 금지 |
| 22 | Near-duplicate | nonempty Jaccard 기준별 유사 쌍 및 레이블 불일치. 그룹 연결 시 거대 성분 위험 확인 |
| 23 | Higher-order co-mutation | 학습 fold 내 제한된 후보 및 최소 support, 3개 조합의 추가 분류력과 다중검정 확인 |

## 모델링 순서
Dummy → 변이량 단독 → 공식 OrdinalEncoder/XGBoost → Binary XGBoost/희소 Logistic Regression → 변이 유형 → 위치 → 정확 치환 → 아미노산 치환 구성 → 조합. 동일 Fold에서 OOF Macro F1을 비교하고 차이는 검증 결과로 판단한다. 정확도 상한은 현재 Train에서 동일 입력에 동일 예측을 하는 결정론적 분류기의 경험적 한계이며, Test 또는 Macro F1 상한은 아니다.
