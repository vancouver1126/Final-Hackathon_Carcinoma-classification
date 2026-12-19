# 공통 group 5-fold 생성 코드

모든 팀원이 같은 분할에서 OOF를 만들기 위한 단독 실행 파일이다. seed 번호만 맞추면 그룹 생성 방식이나 라이브러리 버전 차이로 분할이 달라질 수 있으므로, 이 코드로 fold를 만들고 **fold 배열 해시**로 같은 분할인지 확인한다.

## 규칙

- **그룹:** 유전자 열(`ID`, `SUBCLASS` 제외, train.csv 열 순서 그대로)을 변이 있음 1 / 없음 0으로 바꾸고, 0/1 패턴을 `np.packbits`로 묶은 md5가 같은 샘플을 한 그룹으로 둔다. 변이 있음은 결측이 아니고 앞뒤 공백을 지운 값이 `""`·`WT`가 아닌 셀이다. 표기 정규화는 하지 않는다.
- **all-WT:** 변이가 하나도 없는 샘플(94명)은 각자 개별 그룹이다.
- **분할:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, 층화 기준 `SUBCLASS`. fold 번호는 0~4.
- **fold 배열 해시:** train 행 순서의 fold 배열을 int64 바이트로 만든 SHA-256의 앞 12자리.

## 공통 seed와 해시

| 분할 seed | fold 배열 해시 | fold 크기 |
|---:|---|---|
| 42 | `6418215a70f1` | 1241, 1240, 1240, 1240, 1240 |
| 7 | `5d5802be5e6e` | 1242, 1241, 1239, 1239, 1240 |
| 13 | `f19720e5e1d8` | 1241, 1240, 1240, 1240, 1240 |
| 21 | `3050a685d169` | 1240, 1241, 1240, 1240, 1240 |
| 2026 | `1a52f89083bc` | 1240, 1241, 1240, 1240, 1240 |

- 그룹 5,703개, 모든 seed에서 모든 fold에 26개 클래스가 들어 있다(fold별 최소 7명).
- seed 42는 기존 B4·지수·아랑 OOF의 fold와 같다. seed 42·7·13·21 해시는 기존 기록과 같다.
- **팀 확인용 seed(예: 777)는 최종 앙상블 후보를 정할 때까지 만들지 않는다.** 코드도 777은 건너뛴다.

## 실행

```bash
python make_common_folds.py                                   # /data/train.csv → /data/folds/
python make_common_folds.py --train ./data/train.csv --out-dir ./folds
python make_common_folds.py --verify-only                     # 파일 저장 없이 해시만 확인
python make_common_folds.py --seeds 42 7                      # 일부 seed만
```

- 출력: `folds_group_s<seed>.csv`(`ID, fold`), `fold_hashes.json`(train SHA-256, 그룹 수, seed별 해시·fold 크기).
- 종료 코드: 기준 해시가 모두 일치하면 0, 하나라도 다르면 1.
- 내 OOF가 공통 분할인지 확인하려면 OOF의 fold 열(0~4, train 행 순서)을 같은 방식으로 해시해 비교한다.

```python
import hashlib, numpy as np
hashlib.sha256(fold.astype(np.int64).tobytes()).hexdigest()[:12]
```

## 환경

- 확인 환경: scikit-learn 1.8.0, numpy 2.3.5, pandas 2.2.3 (Python 3.13.18). 팀 환경(Python 3.12, 같은 라이브러리 버전)에서도 해시가 같은지 실행해 확인한다.
- scikit-learn 버전이 다르면 shuffle 결과가 달라질 수 있다. 버전이 다르면 경고를 출력하고, 해시로 판정한다.
- train SHA-256 `92418b84…c0ab`가 아니면 경고를 출력한다.

## 공유 규칙

- 코드, README, `fold_hashes.json`은 GitHub에 올린다.
- fold CSV(`ID` 포함)는 공유하지 않는다. 각자 이 코드로 생성한 뒤 해시로 확인한다. 같은 train·같은 라이브러리 버전이면 누가 실행해도 같은 분할이 나온다.
- 해시가 다르게 나오고 원인을 바로 찾지 못할 때만 비공개 디스코드로 임시 공유한다. 이 경우에도 해시가 다른 원인(train 파일, 라이브러리 버전 등)은 따로 확인한다.
- fold CSV와 OOF 등 행 단위 파일은 GitHub에 올리지 않는다(`.gitignore`로 `*.csv` 제외).
- 공유하는 OOF 파일에는 fold 열이 들어 있으므로, 위 해시 방식으로 어느 분할을 썼는지 확인할 수 있다.
