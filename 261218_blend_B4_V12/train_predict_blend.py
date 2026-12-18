# -*- coding: utf-8 -*-
"""Team 05 | 암종 분류 블렌딩 모델 (B4 LightGBM + V12 Logistic Regression) — 학습부터 추론까지 하나로 묶은 실행 파일.

구성 (12/18 제출본)
  최종 확률 = 0.5 × B4 확률 + 0.5 × V12 확률 (산술 평균, 가중치는 사전 고정, 탐색하지 않음) → argmax
  B4  : B3 feature(FE-04 G3H5 + AA-01 치환 380 + AA-04 위치) + LightGBM(extra_trees, colsample 0.8)
        × 샘플링 seed 42~46 확률 평균. 원본: 261218_lightgbm_B4/train_predict_B4.py (함수·설정 그대로 옮김)
  V12 : 팀 공통 V12 (Binary + 변이량 + AASP 2종 + entropy + 유전자별 치환 + 조합 7종) + LR(C 0.1, balanced, lbfgs, 400)
        원본: 팀 V12 features.py / train.py (함수·설정 그대로 옮김)
  표기 정규화(P1): 기본 꺼짐(12/18 제출 기준). --normalize로 켜면 B4·V12 입력 모두에 같은 규칙을 적용한다.
        P1은 train에서 바뀌는 셀이 0개라 켜도 train 학습·CV 결과는 같다. 적용 여부는 팀 정책 결정 사항이다.

데이터 규칙
  - 외부 데이터와 사전학습 모델을 쓰지 않는다.
  - 모든 전처리 기준(어휘, 최소 인원, 유전자별 치환 선택)은 train으로만 fit한다. test에는 transform·predict만 한다.
  - test 행은 서로 독립적으로 변환한다(다른 test 행의 정보·행 수·분포를 쓰지 않는다).
  - ID와 행 순서는 feature로 쓰지 않는다.

사용
  python train_predict_blend.py                          # /data/train.csv, /data/test.csv, /data/sample_submission.csv
  python train_predict_blend.py --data-dir ./data/raw --out ./outputs/submission_blend.csv
  python train_predict_blend.py --cv                     # train만으로 group 5-fold OOF 검증 (test 미사용)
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
from collections import Counter  # noqa: E402
from scipy import sparse  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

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



# ============================================================ 5. V12 (팀 공통 LR) — features.py·train.py에서 그대로 옮김, 이름 앞에 v12_를 붙였다
V12_DIRECTIONS = [f"{a}>{b}" for a in AA for b in AA if a != b]          # 방향성 치환 380종
V12_DIRECTION_INDEX = {d: i for i, d in enumerate(V12_DIRECTIONS)}
V12_MISSENSE = re.compile(rf"^([{AA}])(\d+)([{AA}])$")
V12_STOP = re.compile(r"^\*\d+\*$")
# 기존 V12에서 사용한 고정 목록. 전체 암종의 모든 hotspot을 나타내는 것은 아니다.
V12_HOTSPOTS = {
    ("IDH1", "R132H"), ("BRAF", "V600E"), ("TP53", "R175H"),
    ("TP53", "R248Q"), ("TP53", "R248W"), ("TP53", "R273H"),
    ("TP53", "R273C"), ("PIK3CA", "E545K"), ("PIK3CA", "E542K"),
    ("PIK3CA", "H1047R"), ("POLE", "P286R"), ("POLE", "V411L"),
}
V12_PAIR_MIN = 10


def v12_load(data_dir: Path, name: str) -> pd.DataFrame:
    """V12 원본과 같은 읽기 방식(모든 열 문자열, 기본 결측 문자열 변환 없음)."""
    return pd.read_csv(data_dir / name, dtype=str, keep_default_na=False)


def v12_parse_token(token):
    """R132H -> miss, R132R -> syn. 나머지 토큰은 원본 V12 규칙 그대로 처리한다."""
    match = V12_MISSENSE.fullmatch(token)
    if match:
        if match[1] == match[3]:
            return "syn", None
        return "miss", V12_DIRECTION_INDEX[match[1] + ">" + match[3]]
    if V12_STOP.fullmatch(token):
        return "stop", None
    return "other", None


def v12_entropy(values):
    """Shannon entropy (log2). 0인 항목은 제외한다."""
    values = np.asarray(values, dtype=float)
    values = values[values > 0]
    p = values / values.sum() if len(values) else values
    return float(-(p * np.log2(p)).sum()) if len(values) else 0.0


def v12_csr(rows, cols, values, shape):
    return sparse.csr_matrix((np.asarray(values, dtype=np.float32), (rows, cols)), shape=shape)


def v12_ratios(counts):
    # 수축 보정: 5 * 방향별 치환 수 / (전체 치환 수 + 10)
    return 5 * counts / (counts.sum(1, keepdims=True) + 10)


def v12_parse_records(frame: pd.DataFrame, genes):
    """WT 제외, 유전자별 중복 토큰 제거."""
    records = []
    for row in frame[genes].to_numpy():
        idx = np.flatnonzero(row != "WT")
        records.append([(int(j), tuple(sorted(set(row[j].split())))) for j in idx])
    return records


def v12_build_features(records, genes):
    """Binary, burden, AASP 2종, entropy 3종, gene-specific AASP, 조합 7종 생성. 각 행만 보고 계산한다."""
    n, g = len(records), len(genes)
    rows, cols, pair_rows, pair_cols, pair_values = [], [], [], [], []
    all_counts = np.zeros((n, 380), np.float32)
    nonhot_counts = all_counts.copy()
    stats = np.zeros((n, 3), np.float32)
    for i, record in enumerate(records):
        gene_count, pairs = Counter(), Counter()
        for j, tokens in record:
            for token in tokens:
                kind, direction = v12_parse_token(token)
                gene_count[j] += 1                          # 동의 변이 등도 binary/burden/유전자 entropy에는 포함한다
                if kind == "miss":
                    all_counts[i, direction] += 1
                    pairs[j * 380 + direction] += 1
                    if (genes[j], token) not in V12_HOTSPOTS:
                        nonhot_counts[i, direction] += 1
        rows.extend([i] * len(gene_count))
        cols.extend(gene_count)
        for pair, count in pairs.items():
            pair_rows.append(i); pair_cols.append(pair); pair_values.append(count)
        e = v12_entropy(list(gene_count.values()))
        k = len(gene_count)
        stats[i] = [e, e / math.log2(k) if k > 1 else 0, v12_entropy(all_counts[i])]
    binary = v12_csr(rows, cols, np.ones(len(rows)), (n, g))
    burden = np.asarray(binary.sum(1)).ravel()
    base = sparse.hstack([binary, sparse.csr_matrix(np.log1p(np.asarray(binary.sum(1))) / 5)], format="csr")
    pair = v12_csr(pair_rows, pair_cols, pair_values, (n, g * 380))
    pair.data[:] = 1                                        # 원본 V12는 유전자별 치환을 존재 여부(0/1)로 사용
    gene_index = {gene: i for i, gene in enumerate(genes)}

    def gene(name):
        return binary[:, gene_index[name]].toarray().ravel() if name in gene_index else np.zeros(n)

    p53, atrx, rb1 = map(gene, ["TP53", "ATRX", "RB1"])
    combos = np.column_stack([                              # 세 유전자의 동반 변이 및 변이량과의 상호작용
        np.maximum(atrx, rb1), p53 * rb1, p53 * atrx, atrx * rb1,
        atrx * np.log1p(burden) / 5, rb1 * np.log1p(burden) / 5, p53 * np.log1p(burden) / 5,
    ])
    return {"base": base, "all_aasp": v12_ratios(all_counts), "nonhot_aasp": v12_ratios(nonhot_counts),
            "entropy": stats, "pair": pair, "combos": combos}


def v12_select_pairs(features, train_idx, minimum=V12_PAIR_MIN):
    """학습 데이터에서 minimum명 이상 관찰된 유전자-치환 조합만 선택한다(검증·test 정보 미사용)."""
    return np.flatnonzero(np.asarray(features["pair"][train_idx].sum(0)).ravel() >= minimum)


def v12_make_matrix(features, keep):
    """V12 블록 순서 및 스케일을 그대로 유지한다."""
    return sparse.hstack([
        features["base"],
        sparse.csr_matrix(features["all_aasp"] * 2),
        sparse.csr_matrix(features["nonhot_aasp"] * 2),
        sparse.csr_matrix(features["entropy"]),
        features["pair"][:, keep],
        sparse.csr_matrix(features["combos"]),
    ], format="csr")


def v12_new_model():
    # C가 작을수록 L2 정규화가 강함. 불균형 암종은 balanced 가중치 적용.
    return LogisticRegression(C=0.1, max_iter=400, class_weight="balanced", solver="lbfgs")


def v12_frame(frame: pd.DataFrame, genes, normalize: bool) -> pd.DataFrame:
    """V12 입력 프레임. --normalize이면 B4와 같은 P1 규칙을 적용한다(기본 꺼짐)."""
    return normalize_frame(frame[genes]) if normalize else frame[genes]


# ============================================================ 6. 결합
BLEND_W_B4 = 0.5                                            # 사전 고정 가중치 (탐색하지 않음)


def blend(p_b4: np.ndarray, p_v12: np.ndarray) -> np.ndarray:
    return BLEND_W_B4 * p_b4 + (1 - BLEND_W_B4) * p_v12


def macro_f1(y, pred, n_classes):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, labels=np.arange(n_classes), average="macro", zero_division=0)


# ============================================================ 7. 실행
def group_folds(X_b4: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """팀 공통 group 5-fold (seed 42). 그룹 = 변이 유무(0/1) 패턴, all-WT는 개별 그룹. 레이블은 층화에만 쓴다."""
    from sklearn.model_selection import StratifiedGroupKFold
    M = _is_mut_vec(X_b4.to_numpy(dtype=object))
    keys = [hashlib.md5(np.packbits(r).tobytes()).hexdigest() if r.any() else f"allwt_{i}" for i, r in enumerate(M)]
    groups = pd.factorize(pd.Series(keys))[0]
    fold = np.full(len(y), -1)
    for k, (_, va) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_b4, y, groups)):
        fold[va] = k
    return fold


def run_cv(d: Path, normalize: bool, oof_out=None) -> None:
    """train만으로 B4·V12·결합의 group 5-fold OOF 검증. test는 읽지 않는다."""
    train = load(d, "train.csv"); train_s = v12_load(d, "train.csv")
    assert train["ID"].tolist() == train_s["ID"].tolist()
    genes = [c for c in train.columns if c not in ("ID", "SUBCLASS")]
    X0 = train[genes]
    X = normalize_frame(X0) if normalize else X0
    y_lab = train["SUBCLASS"].to_numpy(); classes = np.array(sorted(set(y_lab))); y = np.searchsorted(classes, y_lab)
    fold = group_folds(X, y)
    print(f"fold 지문 {hashlib.sha256(fold.astype(np.int64).tobytes()).hexdigest()[:12]}", flush=True)
    v12_feats = v12_build_features(v12_parse_records(v12_frame(train_s, genes, normalize), genes), genes)
    P_b4 = np.zeros((len(y), len(classes))); P_v12 = np.zeros_like(P_b4)
    for k in range(5):
        tr, va = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        fe = B3Features().fit(X.iloc[tr])
        m = SeedAvgLGBM().fit(fe.transform(X.iloc[tr]), y[tr])
        P_b4[np.ix_(va, m.classes_)] = m.predict_proba(fe.transform(X.iloc[va]))
        keep = v12_select_pairs(v12_feats, tr)
        Z = v12_make_matrix(v12_feats, keep)
        with threadpool_limits(1):
            lr = v12_new_model().fit(Z[tr], y_lab[tr])
            assert np.array_equal(lr.classes_, classes)
            P_v12[va] = lr.predict_proba(Z[va])
        f = [macro_f1(y[va], P[va].argmax(1), len(classes)) for P in (P_b4, P_v12, blend(P_b4, P_v12))]
        print(f"fold {k}: B4 {f[0]:.4f} | V12 {f[1]:.4f} | 결합 {f[2]:.4f} | V12 반복 {int(lr.n_iter_.max())}", flush=True)
    P = blend(P_b4, P_v12)
    for name, Q in (("B4", P_b4), ("V12", P_v12), ("결합", P)):
        print(f"OOF Macro F1 {name} {macro_f1(y, Q.argmax(1), len(classes)):.4f} | Accuracy {(Q.argmax(1) == y).mean():.4f}")
    if oof_out:                                             # 검증용 OOF 확률 (행 단위 산출물, GitHub 업로드 금지)
        Path(oof_out).parent.mkdir(parents=True, exist_ok=True)
        out = pd.DataFrame({"ID": train["ID"], "fold": fold, "y_true": y_lab, "y_pred": classes[P.argmax(1)]})
        out = pd.concat([out, pd.DataFrame(P, columns=classes)], axis=1)
        out.to_csv(oof_out, index=False, encoding="utf-8")
        for name, Q in (("B4", P_b4), ("V12", P_v12)):     # 구성 모델 OOF도 같은 폴더에 저장
            pd.concat([train[["ID"]], pd.DataFrame(Q, columns=classes)], axis=1).to_csv(
                Path(oof_out).with_name(Path(oof_out).stem + f"_{name}.csv"), index=False, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/data", help="train.csv, test.csv, sample_submission.csv가 있는 폴더")
    ap.add_argument("--out", default="/data/submission_blend.csv")
    ap.add_argument("--proba-out", default=None, help="test 결합 확률 저장 경로(행 단위 산출물, GitHub 업로드 금지)")
    ap.add_argument("--cv", action="store_true", help="test 없이 train group 5-fold 검증만 실행")
    ap.add_argument("--oof-out", default=None, help="--cv에서 OOF 확률 저장 경로(검증용)")
    ap.add_argument("--normalize", action="store_true", help="P1 표기 정규화를 B4·V12 입력에 적용 (기본 꺼짐)")
    a = ap.parse_args()
    d = Path(a.data_dir)
    t0 = time.time()
    print("환경:", environment(), "| 표기 정규화:", "켬" if a.normalize else "끔")
    sha = sha256_file(d / "train.csv")
    if sha != TRAIN_SHA256:
        print(f"경고: train.csv SHA-256이 팀 기준과 다르다 ({sha})", file=sys.stderr)
    if a.cv:
        run_cv(d, a.normalize, a.oof_out); return 0

    # 7-1. 전체 train으로 전처리 fit + 두 모델 학습
    train = load(d, "train.csv"); train_s = v12_load(d, "train.csv")
    assert train["ID"].tolist() == train_s["ID"].tolist()
    genes = [c for c in train.columns if c not in ("ID", "SUBCLASS")]
    X0 = train[genes]
    X = normalize_frame(X0) if a.normalize else X0
    y_lab = train["SUBCLASS"].to_numpy(); classes = np.array(sorted(set(y_lab))); y = np.searchsorted(classes, y_lab)
    fe = B3Features().fit(X); Xtr = fe.transform(X)
    b4 = SeedAvgLGBM().fit(Xtr, y)
    assert np.array_equal(b4.classes_, np.arange(len(classes)))
    v12_feats = v12_build_features(v12_parse_records(v12_frame(train_s, genes, a.normalize), genes), genes)
    keep = v12_select_pairs(v12_feats, np.arange(len(y)))
    Ztr = v12_make_matrix(v12_feats, keep)
    with threadpool_limits(1):
        lr = v12_new_model().fit(Ztr, y_lab)
    assert np.array_equal(lr.classes_, classes)
    print(f"학습 완료: 행 {len(y)}, B4 feature {Xtr.shape[1]}, V12 feature {Ztr.shape[1]} (반복 {int(lr.n_iter_.max())}), 클래스 {len(classes)}")

    # 7-2. test: transform + predict만 (전처리 기준은 train에서 고정)
    test = load(d, "test.csv"); test_s = v12_load(d, "test.csv")
    sub = pd.read_csv(d / "sample_submission.csv")
    if list(test.columns[1:]) != genes or list(test_s.columns[1:]) != genes:
        raise ValueError("test 유전자 컬럼이 train과 다르다")
    assert test["ID"].tolist() == test_s["ID"].tolist()
    Xte0 = test[genes]
    Xte = fe.transform(normalize_frame(Xte0) if a.normalize else Xte0)
    assert Xte.shape[1] == Xtr.shape[1]
    p_b4 = b4.predict_proba(Xte)
    Zte = v12_make_matrix(v12_build_features(v12_parse_records(v12_frame(test_s, genes, a.normalize), genes), genes), keep)
    with threadpool_limits(1):
        p_v12 = lr.predict_proba(Zte)
    P = blend(p_b4, p_v12)
    pred = classes[P.argmax(1)]

    # 7-3. sample_submission 순서대로 제출 파일 작성
    ids = sub[sub.columns[0]].to_numpy()
    p = pd.Series(pred, index=test["ID"].to_numpy())
    out = pd.DataFrame({sub.columns[0]: ids, sub.columns[1]: p.reindex(ids).to_numpy()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8")
    print(f"제출 파일: {a.out} ({len(out)}행)")
    if a.proba_out:
        Path(a.proba_out).parent.mkdir(parents=True, exist_ok=True)
        pr = pd.DataFrame(P, columns=classes, index=test["ID"].to_numpy()).loc[ids]
        pr.index.name = "ID"; pr.reset_index().to_csv(a.proba_out, index=False, encoding="utf-8")
        print(f"test 결합 확률: {a.proba_out}")
    print(json.dumps({"seconds": round(time.time() - t0, 1), "b4_features": int(Xtr.shape[1]), "v12_features": int(Ztr.shape[1])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
