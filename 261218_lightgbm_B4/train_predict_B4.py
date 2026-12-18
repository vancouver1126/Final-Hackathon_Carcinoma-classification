# -*- coding: utf-8 -*-
"""Team 05 | 암종 분류 단일 모델 B4 — 학습부터 추론까지 하나로 묶은 실행 파일.

모델 B4 (= B3 feature + extra_trees LightGBM, 샘플링 seed 5개 확률 평균)
  전처리: P1 표기 정규화(행 단위 고정 규칙, fit 없음) → 팀 공통 파서
    - P1: 셀 앞뒤 공백·소문자 wt, 구분자(; , |), p. 접두어, 세 글자 아미노산, Ter, 대소문자, fs 전체 표기를
          기존 파서 형식으로 맞춘다. 이미 인식되는 토큰은 건드리지 않고, 변환 결과가 인식될 때만 채택한다.
          결측은 결측 그대로 둔다. X 표기는 바꾸지 않는다(원문 유지 → Other). train에는 적용해도 바뀌는 셀이 없다.
  입력: FE-04(G3H5) + AA-01(아미노산 치환 개수 380열) + AA-04(유전자 × 표기상 위치, 5명 이상)
    - FE-04: 유전자 × 변이 유형 4그룹(mis/trunc/syn/oth, 학습 데이터 3명 이상)
             + exact hotspot(missense·nonsense, 학습 데이터 5명 이상) + 샘플별 변이량 16개
  모델: LightGBM 단일 모델 구성 (다른 모델과의 앙상블 없음). 같은 설정에서 샘플링 seed만 다른 5개의 확률 평균.
        num_leaves 7, min_child_samples 10, reg_lambda 1, n_estimators 100, learning_rate 0.1,
        extra_trees=True, colsample_bytree 0.8, feature_fraction_seed·bagging_seed·extra_seed = 42~46,
        zero_as_missing=False, deterministic=True, force_col_wise=True, num_threads 1, random_state 42

데이터 규칙
  - 외부 데이터와 사전학습 모델을 쓰지 않는다.
  - 모든 전처리 기준(어휘, 최소 인원)은 train으로만 fit한다. test에는 transform·predict만 한다.
  - test 행은 서로 독립적으로 변환한다(다른 test 행의 정보·행 수·분포를 쓰지 않는다).
  - ID와 행 순서는 feature로 쓰지 않는다.

사용
  python train_predict_B4.py                       # /data/train.csv, /data/test.csv, /data/sample_submission.csv
  python train_predict_B4.py --data-dir ./data --out ./submission_B4.csv
  python train_predict_B4.py --cv                  # train만으로 group 5-fold OOF 검증 (test 미사용)

필요 라이브러리 (개발 검증 환경): Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1,
  lightgbm 4.7.0. macOS는 LightGBM 실행에 `brew install libomp`가 필요하다.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"                                   # 단일 스레드로 고정 (재현성)
os.environ.setdefault("PYTHONHASHSEED", "42")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
from scipy import sparse  # noqa: E402

SEED = 42
TRAIN_SHA256 = "92418b8441d058cfc68e939dd88725610750be4bc8edc51253cffc72fc4fc0ab"
LGB_PARAMS = dict(objective="multiclass", n_estimators=100, learning_rate=0.1, num_leaves=7, max_depth=-1,
                  min_child_samples=10, reg_lambda=1.0, zero_as_missing=False, deterministic=True,
                  force_col_wise=True, num_threads=1, random_state=SEED, verbose=-1,
                  extra_trees=True, colsample_bytree=0.8)
SAMPLING_SEEDS = (42, 43, 44, 45, 46)                      # 샘플링 seed만 바꾼 5개 모델의 확률 평균
FE = dict(min_gene_type=3, min_hotspot=5, min_position=5)

# ============================================================ 1. 변이 문자열 파서 (팀 공통 규칙)
AA = "ACDEFGHIKLMNPQRSTVWY"                                # 표준 아미노산 20종
TYPES = ("missense", "synonymous", "nonsense", "frameshift", "inframe_indel", "complex", "other")
_SYN = re.compile(rf"^([{AA}])(\d+)\1$")
_MIS = re.compile(rf"^([{AA}])(\d+)([{AA}])$")
_NON = re.compile(rf"^([{AA}])(\d+)\*$")
_FS = re.compile(rf"^([{AA}]+)(\d+)fs$")
_COMPLEX = re.compile(r"^\d+_\d+[A-Z*]+>[A-Z*]+$")
_INDEL = re.compile(r"(del|ins|dup)")


def is_mutated(v) -> bool:
    """WT도 결측도 아닌 셀이면 True."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return False
    return not (isinstance(v, str) and v.strip() in ("", "WT"))


def split_cell(v) -> list:
    """셀 → 고유 토큰 목록(등장 순서 유지, 같은 셀 안 중복 제거)."""
    if not is_mutated(v):
        return []
    seen, out = set(), []
    for tok in str(v).split():
        if tok not in seen:
            seen.add(tok); out.append(tok)
    return out


def parse_token(tok: str):
    """(ref, 위치, alt, 유형). 문자열 규칙일 뿐 기능 변화를 뜻하지 않는다."""
    m = _SYN.match(tok)
    if m:
        return m.group(1), int(m.group(2)), m.group(1), "synonymous"
    m = _MIS.match(tok)
    if m:
        return m.group(1), int(m.group(2)), m.group(3), "missense"
    m = _NON.match(tok)
    if m:
        return m.group(1), int(m.group(2)), "*", "nonsense"
    m = _FS.match(tok)
    if m:
        return m.group(1)[0], int(m.group(2)), None, "frameshift"
    if _COMPLEX.match(tok):
        return None, None, None, "complex"
    if _INDEL.search(tok):
        return None, None, None, "inframe_indel"
    return None, None, None, "other"


# ------------------------------------------------------------ 1-1. P1 표기 정규화 (행 단위 고정 규칙, fit 없음)
_AA3 = ["Ala", "Cys", "Asp", "Glu", "Phe", "Gly", "His", "Ile", "Lys", "Leu", "Met", "Asn", "Pro", "Gln", "Arg", "Ser", "Thr", "Val", "Trp", "Tyr"]
_T3 = {a.upper(): b for a, b in zip(_AA3, AA)}
_C3 = "(?:" + "|".join(_AA3) + ")"
_R3 = re.compile(rf"^((?:{_C3})+)(\d+)({_C3}|Ter|\*|=)?(fs.*)?$", re.I)
_SEP = re.compile(r"[\s;,|]+")
_ONE = re.compile(rf"^([{AA}]+)(\d+)([{AA}]|\*)?(FS.*)?$")


def _three_to_one(t: str):
    m = _R3.match(t)
    if not m:
        return None
    ref3, pos, alt, fs = m.groups()
    ref = "".join(_T3[ref3[i:i + 3].upper()] for i in range(0, len(ref3), 3))
    if fs:
        return f"{ref}{pos}fs"
    if alt is None:
        return f"{ref}{pos}"
    a = alt.upper()
    return f"{ref}{pos}{'*' if a in ('TER', '*') else (ref if a == '=' else _T3[a])}"


def norm_token(t: str) -> str:
    """이미 인식되는 토큰은 그대로, other 토큰만 변환을 시도하고 결과가 인식될 때만 채택한다. X는 바꾸지 않는다."""
    if parse_token(t)[3] != "other":
        return t
    u = t
    if u[:2].lower() == "p.":
        u = u[2:]
        if u.startswith("(") and u.endswith(")"):
            u = u[1:-1]
    c = _three_to_one(u)
    if c is None:
        c = re.sub(r"(?i)ter$", "*", u).upper()
        m = _ONE.match(c)
        if m and m.group(4):
            if not re.fullmatch(r"FS(\*\d+|\*\?|TER\d+)?", m.group(4)):
                return t
            c = f"{m.group(1)}{m.group(2)}fs"
    return c if parse_token(c)[3] != "other" else t


def norm_cell(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or not isinstance(v, str):
        return v                                           # 결측·비문자열은 그대로 (문자열로 바꾸지 않음)
    s = v.strip()
    if s == "":
        return v
    if s.upper() == "WT":
        return "WT"
    out = " ".join(norm_token(t) for t in _SEP.split(s) if t)
    return v if out == v else out


def normalize_frame(X: pd.DataFrame) -> pd.DataFrame:
    return X.map(norm_cell)


_is_mut_vec = np.vectorize(is_mutated, otypes=[bool])


def token_table(X: pd.DataFrame) -> pd.DataFrame:
    """비-WT 셀을 토큰 단위 표로: (row, gene, token, ref, pos, alt, type). row는 입력 안의 위치(0부터)."""
    arr = X.to_numpy(dtype=object)
    r, c = np.nonzero(_is_mut_vec(arr))
    cols = np.asarray(X.columns)
    rows = []
    for ri, ci in zip(r, c):
        for tok in split_cell(arr[ri, ci]):
            rows.append((ri, cols[ci], tok, *parse_token(tok)))
    return pd.DataFrame(rows, columns=["row", "gene", "token", "ref", "pos", "alt", "type"])


# ============================================================ 2. feature 블록
TYPE_GROUP = {"missense": "mis", "nonsense": "trunc", "frameshift": "trunc", "synonymous": "syn"}
BURDEN_COLUMNS = (["n_genes", "n_tokens"] + [f"n_{t}" for t in TYPES]
                  + ["r_missense", "r_synonymous", "r_nonsense", "r_frameshift", "r_truncating", "log_n_tokens", "all_wt"])
SUBST_KEYS = [f"{a}{b}" for a in AA for b in AA if a != b]   # 고정 380열
_SUBST_IDX = {k: i for i, k in enumerate(SUBST_KEYS)}


class VocabBlock:
    """(row, key) 표에서 fit 데이터 기준 서로 다른 샘플 min_count명 이상인 key만 0/1 열로 쓴다."""

    def __init__(self, kind: str, min_count: int):
        self.kind, self.min_count = kind, min_count

    def keys(self, T: pd.DataFrame) -> pd.DataFrame:
        if self.kind == "gene_type":                       # 예: TP53__trunc
            k = T["gene"] + "__" + T["type"].map(TYPE_GROUP).fillna("oth")
            return pd.DataFrame({"row": T["row"], "key": k})
        if self.kind == "hotspot":                         # 예: hs_BRAF_V600E (missense·nonsense)
            S = T[T["type"].isin(["missense", "nonsense"])]
            return pd.DataFrame({"row": S["row"], "key": "hs_" + S["gene"] + "_" + S["token"]})
        if self.kind == "position":                        # 예: pos_BRAF_600 (missense)
            S = T[T["type"] == "missense"]
            return pd.DataFrame({"row": S["row"], "key": "pos_" + S["gene"] + "_" + S["pos"].astype(int).astype(str)})
        raise ValueError(self.kind)

    def fit(self, T: pd.DataFrame):
        vc = self.keys(T).drop_duplicates()["key"].value_counts()
        self.vocab_ = pd.Index(sorted(vc[vc >= self.min_count].index))
        return self

    def transform(self, T: pd.DataFrame, n_rows: int) -> sparse.csr_matrix:
        K = self.keys(T).drop_duplicates()
        K = K[K["key"].isin(self.vocab_)]
        return sparse.csr_matrix((np.ones(len(K), dtype=np.float32), (K["row"].to_numpy(), self.vocab_.get_indexer(K["key"]))),
                                 shape=(n_rows, len(self.vocab_)))


def burden_block(X: pd.DataFrame) -> sparse.csr_matrix:
    """샘플별 변이량 16개. 각 행만 보고 계산한다. all-WT의 비율 값은 NaN."""
    out = []
    for row in X.itertuples(index=False, name=None):
        n_genes, cnt = 0, dict.fromkeys(TYPES, 0)
        for v in row:
            toks = split_cell(v)
            if toks:
                n_genes += 1
                for tk in toks:
                    cnt[parse_token(tk)[3]] += 1
        n = sum(cnt.values())
        ratio = (lambda k: cnt[k] / n) if n else (lambda k: np.nan)
        trunc = (cnt["nonsense"] + cnt["frameshift"]) / n if n else np.nan
        out.append([n_genes, n] + [cnt[t] for t in TYPES]
                   + [ratio("missense"), ratio("synonymous"), ratio("nonsense"), ratio("frameshift"), trunc,
                      np.log1p(n), float(n == 0)])
    return sparse.csr_matrix(np.asarray(out, dtype=np.float32))


def subst_count_block(T: pd.DataFrame, n_rows: int) -> sparse.csr_matrix:
    """AA-01: 표준 missense의 ref→alt별 개수(고정 380열). 다른 유전자·위치의 같은 치환은 각각 센다."""
    M = T[T["type"] == "missense"]
    col = (M["ref"] + M["alt"]).map(_SUBST_IDX).to_numpy()
    out = sparse.csr_matrix((np.ones(len(M), dtype=np.float32), (M["row"].to_numpy(), col)), shape=(n_rows, len(SUBST_KEYS)))
    out.sum_duplicates()
    return out


class B3Features:
    """FE-04 + AA-01 + AA-04 (B4도 같은 feature). fit은 train으로만 한다. 열 순서: 유전자×유형 | hotspot | 변이량 16 | 치환 380 | 위치."""

    def fit(self, X: pd.DataFrame):
        T = token_table(X)
        self.genes_ = list(X.columns)
        self.gene_type_ = VocabBlock("gene_type", FE["min_gene_type"]).fit(T)
        self.hotspot_ = VocabBlock("hotspot", FE["min_hotspot"]).fit(T)
        self.position_ = VocabBlock("position", FE["min_position"]).fit(T)
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        if list(X.columns) != self.genes_:
            raise ValueError("입력 유전자 컬럼 순서가 학습 때와 다르다")
        T, n = token_table(X), len(X)
        return sparse.hstack([self.gene_type_.transform(T, n), self.hotspot_.transform(T, n), burden_block(X),
                              subst_count_block(T, n), self.position_.transform(T, n)], format="csr")

    def feature_names(self) -> list:
        return (list(self.gene_type_.vocab_) + list(self.hotspot_.vocab_) + [f"burden__{c}" for c in BURDEN_COLUMNS]
                + [f"aac_{k[0]}>{k[1]}" for k in SUBST_KEYS] + list(self.position_.vocab_))


# ============================================================ 3. 데이터 입출력
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / name, encoding="utf-8")           # 개발 코드(src/data.py)와 같은 읽기 방식


def environment() -> dict:
    return {"python": platform.python_version(), "os": platform.platform(), "machine": platform.machine(),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__, "lightgbm": lgb.__version__}


# ============================================================ 4. 모델 (샘플링 seed 5개 확률 평균)
class SeedAvgLGBM:
    """같은 설정에서 feature_fraction_seed·bagging_seed·extra_seed만 바꾼 LightGBM들의 확률 평균."""

    def __init__(self, seeds=SAMPLING_SEEDS):
        self.seeds = seeds

    def fit(self, X, y):
        self.models_ = [lgb.LGBMClassifier(**LGB_PARAMS, feature_fraction_seed=s, bagging_seed=s, extra_seed=s).fit(X, y)
                        for s in self.seeds]
        self.classes_ = self.models_[0].classes_
        assert all(np.array_equal(m.classes_, self.classes_) for m in self.models_)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ============================================================ 5. 실행
def run_cv(train: pd.DataFrame, oof_out=None) -> None:
    """train만으로 팀 공통 group 5-fold OOF 검증. 그룹 = 변이 유무(0/1) 패턴, all-WT는 개별 그룹."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    X, y_lab = normalize_frame(train.drop(columns=["ID", "SUBCLASS"])), train["SUBCLASS"].to_numpy()
    classes = np.array(sorted(set(y_lab))); y = np.searchsorted(classes, y_lab)
    M = _is_mut_vec(X.to_numpy(dtype=object))
    keys = [hashlib.md5(np.packbits(r).tobytes()).hexdigest() if r.any() else f"allwt_{i}" for i, r in enumerate(M)]
    groups = pd.factorize(pd.Series(keys))[0]
    oof = np.full(len(y), -1); P = np.zeros((len(y), len(classes))); fold = np.full(len(y), -1)
    for k, (tr, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, groups)):
        fe = B3Features().fit(X.iloc[tr])
        m = SeedAvgLGBM().fit(fe.transform(X.iloc[tr]), y[tr])
        pv = m.predict_proba(fe.transform(X.iloc[va]))
        P[np.ix_(va, m.classes_)] = pv; oof[va] = m.classes_[pv.argmax(1)]; fold[va] = k
        print(f"fold {k}: Macro F1 {f1_score(y[va], oof[va], average='macro'):.4f}", flush=True)
    print(f"fold 지문 {hashlib.sha256(fold.astype(np.int64).tobytes()).hexdigest()[:12]}")
    print(f"OOF Macro F1 {f1_score(y, oof, average='macro'):.4f} | Accuracy {(oof == y).mean():.4f}")
    if oof_out:                                            # 검증용 OOF 확률 (행 단위 산출물, GitHub 업로드 금지)
        Path(oof_out).parent.mkdir(parents=True, exist_ok=True)
        pd.concat([train[["ID"]], pd.DataFrame(P, columns=classes)], axis=1).to_csv(oof_out, index=False, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data", help="train.csv, test.csv, sample_submission.csv가 있는 폴더")
    ap.add_argument("--out", default="/data/submission_B4.csv")
    ap.add_argument("--model-out", default=None, help="학습된 전처리·모델 저장 경로(.joblib)")
    ap.add_argument("--cv", action="store_true", help="test 없이 train group 5-fold 검증만 실행")
    ap.add_argument("--oof-out", default=None, help="--cv에서 OOF 확률 저장 경로(검증용)")
    a = ap.parse_args()
    d = Path(a.data_dir)
    t0 = time.time()
    print("환경:", environment())

    sha = sha256_file(d / "train.csv")
    if sha != TRAIN_SHA256:
        print(f"경고: train.csv SHA-256이 팀 기준과 다르다 ({sha})", file=sys.stderr)
    train = load(d, "train.csv")
    if a.cv:
        run_cv(train, a.oof_out); return 0

    # 4-1. 전체 train으로 전처리 fit + 모델 학습
    X = normalize_frame(train.drop(columns=["ID", "SUBCLASS"]))
    classes = np.array(sorted(train["SUBCLASS"].unique())); y = np.searchsorted(classes, train["SUBCLASS"].to_numpy())
    fe = B3Features().fit(X)
    Xtr = fe.transform(X)
    model = SeedAvgLGBM().fit(Xtr, y)
    print(f"학습 완료: 행 {Xtr.shape[0]}, feature {Xtr.shape[1]}, 클래스 {len(classes)}")

    # 4-2. test: transform + predict만 (전처리 기준은 train에서 고정)
    test = load(d, "test.csv")
    sub = pd.read_csv(d / "sample_submission.csv")
    if list(test.columns[1:]) != list(X.columns):
        raise ValueError("test 유전자 컬럼이 train과 다르다")
    Xte = fe.transform(normalize_frame(test.drop(columns=["ID"])))
    assert Xte.shape[1] == Xtr.shape[1]
    pred = classes[model.predict(Xte)]

    # 4-3. sample_submission 순서대로 제출 파일 작성
    p = pd.Series(pred, index=test["ID"].to_numpy())
    out = pd.DataFrame({sub.columns[0]: sub[sub.columns[0]], sub.columns[1]: p.reindex(sub[sub.columns[0]]).to_numpy()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"제출 파일: {a.out} ({len(out)}행)")

    if a.model_out:
        Path(a.model_out).parent.mkdir(parents=True, exist_ok=True)
        # 직접 실행해도 다른 코드에서 `import train_predict_B3` 후 불러올 수 있도록 클래스 모듈 이름을 고정한다
        for cls_ in (B3Features, VocabBlock, SeedAvgLGBM):
            cls_.__module__ = "train_predict_B4"
        sys.modules.setdefault("train_predict_B4", sys.modules[__name__])
        joblib.dump({"features": fe, "model": model, "classes": classes, "lgb_params": LGB_PARAMS, "sampling_seeds": SAMPLING_SEEDS, "fe_params": FE,
                     "feature_names": fe.feature_names(), "environment": environment(), "train_sha256": sha}, a.model_out)
        print(f"모델 저장: {a.model_out}")
    print(json.dumps({"seconds": round(time.time() - t0, 1), "n_features": int(Xtr.shape[1])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
