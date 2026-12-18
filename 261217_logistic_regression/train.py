"""TEAM05 V12 combo: 교차검증 및 선택적 전체 학습/제출 파일 생성."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from features import build_features, make_matrix, parse_records, select_pairs


def load_csv(path, training=True):
    if not path.is_file():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {path}. README.md를 확인하세요.")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"ID", "SUBCLASS"} if training else {"ID"}
    if not required.issubset(frame):
        raise ValueError(f"{path}: 필수 열 누락: {required - set(frame)}")
    if frame.ID.duplicated().any():
        raise ValueError(f"{path}: 중복 ID가 있습니다.")
    return frame


def new_model():
    # C가 작을수록 L2 정규화가 강함. 불균형 암종은 balanced 가중치 적용.
    return LogisticRegression(C=0.1, max_iter=400, class_weight="balanced", solver="lbfgs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--test", type=Path, help="지정한 경우에만 전체 train 학습 후 제출 파일 생성")
    parser.add_argument("--out", type=Path, default=Path("outputs/v12"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frame = load_csv(args.train)
    genes = [col for col in frame if col not in ("ID", "SUBCLASS")]
    y, ids = frame.SUBCLASS.to_numpy(), frame.ID.to_numpy()
    labels = sorted(set(y))
    n = len(y)
    records, groups = parse_records(frame, genes)
    del frame
    features = build_features(records, genes)
    print(f"샘플 {n:,} / 유전자 {len(genes):,} / 암종 {len(labels)}", flush=True)

    # 원본 문자열 전체가 같은 행은 반드시 동일 fold에 배정한다.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    predictions = np.empty(n, dtype=object)
    fold_ids = np.zeros(n, dtype=int)
    folds = []
    for f, (tr, va) in enumerate(cv.split(np.zeros(n), y, groups), 1):
        assert not set(groups[tr]).intersection(groups[va])
        keep = select_pairs(features, tr)
        X = make_matrix(features, keep)
        model = new_model()
        with threadpool_limits(1):
            model.fit(X[tr], y[tr])
            predictions[va] = model.predict(X[va])
        fold_ids[va] = f
        score = f1_score(y[va], predictions[va], labels=labels, average="macro", zero_division=0)
        folds.append({"fold": f, "macro_f1": float(score), "n_train": len(tr),
                      "n_valid": len(va), "pair_count": len(keep), "features": X.shape[1],
                      "iterations": int(model.n_iter_.max())})
        print(f"Fold {f}: Macro F1 {score:.6f} / 피처 {X.shape[1]}", flush=True)

    assert np.all(fold_ids > 0)
    oof = f1_score(y, predictions, average="macro", labels=labels, zero_division=0)
    p, r, f1, support = precision_recall_fscore_support(y, predictions, labels=labels, zero_division=0)
    pd.DataFrame({"ID": ids, "fold": fold_ids, "true": y, "pred": predictions}).to_csv(
        args.out / "oof_predictions.csv", index=False)
    pd.DataFrame({"SUBCLASS": labels, "precision": p, "recall": r, "f1": f1,
                  "support": support}).to_csv(args.out / "class_metrics.csv", index=False)

    # JSON은 재학습의 입력이 아니라 이번 실행의 기록. 기존 점수를 재사용하지 않는다.
    scores = [fold["macro_f1"] for fold in folds]
    results = {
        "model": "V12 combo", "oof_macro_f1": float(oof),
        "fold_mean": float(np.mean(scores)), "fold_sd": float(np.std(scores)),
        "folds": folds, "n_samples": n, "n_genes": len(genes), "n_classes": len(labels),
        "cv": {"group": "raw_mutation_row", "seed": 0, "folds": 5},
        "model_params": new_model().get_params(), "pair_min_samples": 10,
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ["numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl"]},
    }
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"OOF Macro F1: {oof:.8f}", flush=True)

    if args.test:
        # 제출 목적일 때만 test 사용. pair 선택과 학습은 전체 train만으로 수행.
        test = load_csv(args.test, training=False)
        if set(test.columns) - {"ID"} != set(genes):
            raise ValueError("train/test 유전자 컬럼이 일치하지 않습니다.")
        test_records, _ = parse_records(test, genes)
        keep = select_pairs(features, np.arange(n))
        X_train = make_matrix(features, keep)
        X_test = make_matrix(build_features(test_records, genes), keep)
        with threadpool_limits(1):
            model = new_model().fit(X_train, y)
            pred = model.predict(X_test)
        pd.DataFrame({"ID": test.ID, "SUBCLASS": pred}).to_csv(args.out / "submission.csv", index=False)
        print(f"제출 파일: {args.out / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    main()
