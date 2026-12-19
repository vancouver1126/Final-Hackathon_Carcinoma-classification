# -*- coding: utf-8 -*-
"""Team 05 | 공통 group 5-fold 생성 코드.

모든 팀원이 같은 분할로 OOF를 만들기 위한 단독 실행 파일이다. 다른 프로젝트 코드를 불러오지 않는다.

그룹 규칙
  - 각 샘플의 유전자 열(ID, SUBCLASS 제외, train.csv 열 순서 그대로)을 "변이 있음 = 1, 아니면 0"으로 바꾼다.
    변이 있음 = 결측이 아니고, 앞뒤 공백을 지운 값이 "" 또는 "WT"가 아닌 셀이다. 표기 정규화는 하지 않는다.
  - 0/1 패턴을 np.packbits로 묶어 md5를 계산하고, 같은 md5를 가진 샘플은 같은 그룹이다.
  - 변이가 하나도 없는 all-WT 샘플은 각자 개별 그룹이다(allwt_<행 번호>).
분할 규칙
  - sklearn StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed), 층화 기준은 SUBCLASS.
  - fold 번호는 0~4이며 split()이 돌려주는 검증 fold 순서다.
fold 배열 해시
  - train 행 순서의 fold 번호 배열을 int64 바이트로 만든 SHA-256의 앞 12자리. 같은 해시면 같은 분할이다.

사용
  python make_common_folds.py                                   # /data/train.csv, 공통 seed 5개
  python make_common_folds.py --train ./data/train.csv --out-dir ./folds
  python make_common_folds.py --seeds 42 7                      # 일부 seed만
  python make_common_folds.py --verify-only                     # 파일 저장 없이 해시만 확인

주의
  - 팀 확인용 분할 seed(예: 777)는 최종 앙상블 후보를 정할 때까지 만들지 않는다.
  - 출력 CSV(ID, fold)는 행 단위 정보이므로 GitHub에 올리지 않는다.
  - scikit-learn 버전에 따라 shuffle 결과가 달라질 수 있다. 팀 환경(scikit-learn 1.8.0)에서 실행하고 해시로 확인한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

TRAIN_SHA256 = "92418b8441d058cfc68e939dd88725610750be4bc8edc51253cffc72fc4fc0ab"
COMMON_SEEDS = (42, 7, 13, 21, 2026)
EXPECTED_HASH = {                                      # 팀 기록과 이 코드로 확인한 fold 배열 해시
    42: "6418215a70f1",
    7: "5d5802be5e6e",
    13: "f19720e5e1d8",
    21: "3050a685d169",
    2026: "1a52f89083bc",                              # 12/19 이 코드로 처음 계산했다
}
N_SPLITS = 5


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mutated_matrix(genes: pd.DataFrame) -> np.ndarray:
    """셀마다 변이 있음(True)/없음(False). 결측, 빈 문자열, WT(앞뒤 공백 무시)는 없음으로 본다."""
    arr = genes.to_numpy(dtype=object)
    out = np.zeros(arr.shape, dtype=bool)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            out[i, j] = not (isinstance(v, str) and v.strip() in ("", "WT"))
    return out


def make_groups(train: pd.DataFrame) -> np.ndarray:
    genes = train.drop(columns=["ID", "SUBCLASS"])
    M = mutated_matrix(genes)
    keys = [hashlib.md5(np.packbits(r).tobytes()).hexdigest() if r.any() else f"allwt_{i}" for i, r in enumerate(M)]
    return pd.factorize(pd.Series(keys))[0], int((~M.any(axis=1)).sum())


def make_folds(y_label: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    classes = np.array(sorted(set(y_label)))
    y = np.searchsorted(classes, y_label)
    fold = np.full(len(y), -1, dtype=np.int64)
    X_dummy = np.zeros((len(y), 1))
    for k, (_, va) in enumerate(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=seed).split(X_dummy, y, groups)):
        fold[va] = k
    assert (fold >= 0).all(), "fold가 배정되지 않은 행이 있다"
    return fold


def fold_hash(fold: np.ndarray) -> str:
    return hashlib.sha256(fold.astype(np.int64).tobytes()).hexdigest()[:12]


def check_fold(fold: np.ndarray, groups: np.ndarray, y_label: np.ndarray) -> dict:
    """같은 그룹이 두 fold에 걸치지 않는지, fold 크기와 fold별 클래스 수를 확인한다."""
    g2f = pd.Series(fold).groupby(groups).nunique()
    assert (g2f == 1).all(), "한 그룹이 여러 fold에 걸쳐 있다"
    ct = pd.crosstab(fold, y_label)
    return {"fold_sizes": np.bincount(fold, minlength=N_SPLITS).tolist(),
            "min_class_count_per_fold": int(ct.to_numpy().min()),
            "classes_in_every_fold": bool((ct.to_numpy() > 0).all())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/data/train.csv")
    ap.add_argument("--out-dir", default="/data/folds")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(COMMON_SEEDS))
    ap.add_argument("--verify-only", action="store_true", help="CSV를 저장하지 않고 해시만 확인한다")
    a = ap.parse_args()

    print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}, Python {sys.version.split()[0]}")
    if sklearn.__version__ != "1.8.0":
        print("경고: 팀 환경(scikit-learn 1.8.0)과 버전이 달라 분할이 다를 수 있다. 해시로 확인한다.", file=sys.stderr)
    p = Path(a.train)
    sha = sha256_file(p)
    print(f"train SHA-256 {sha[:8]}…{sha[-4:]} {'(팀 기준 일치)' if sha == TRAIN_SHA256 else '(팀 기준과 다름!)'}")
    train = pd.read_csv(p, encoding="utf-8")
    groups, n_allwt = make_groups(train)
    y_label = train["SUBCLASS"].to_numpy()
    print(f"행 {len(train)}, 그룹 {groups.max() + 1}, all-WT {n_allwt}(각자 개별 그룹)")

    out = Path(a.out_dir)
    results, ok = {}, True
    for seed in a.seeds:
        if seed == 777:
            print("seed 777은 팀 확인용이라 만들지 않는다."); continue
        fold = make_folds(y_label, groups, seed)
        h = fold_hash(fold)
        exp = EXPECTED_HASH.get(seed)
        status = "기준 없음" if exp is None else ("일치" if h == exp else f"불일치(기준 {exp})")
        ok &= exp is None or h == exp
        info = check_fold(fold, groups, y_label)
        results[seed] = {"fold_hash": h, **info}
        print(f"seed {seed}: 해시 {h} [{status}] fold 크기 {info['fold_sizes']}, fold별 최소 클래스 수 {info['min_class_count_per_fold']}")
        if not a.verify_only:
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"ID": train["ID"], "fold": fold}).to_csv(out / f"folds_group_s{seed}.csv", index=False, encoding="utf-8")
    if not a.verify_only:
        meta = {"train_sha256": sha, "n_groups": int(groups.max() + 1), "n_allwt": n_allwt, "sklearn": sklearn.__version__,
                "seeds": results}
        (out / "fold_hashes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"저장: {out}")
    print("모든 기준 해시 일치" if ok else "기준 해시 불일치가 있다. 환경과 train 파일을 확인한다.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
