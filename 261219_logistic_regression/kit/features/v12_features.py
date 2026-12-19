"""V12의 변이 파싱과 피처 엔지니어링. 샘플별 계산에는 암종 라벨을 사용하지 않는다."""
import math
import re
from collections import Counter

import numpy as np
from scipy import sparse

# 아미노산 20종의 방향성 치환: 20 * 19 = 380종 (A>A 같은 동의 치환 제외)
AA = "ACDEFGHIKLMNPQRSTVWY"
DIRECTIONS = [f"{a}>{b}" for a in AA for b in AA if a != b]
DIRECTION_INDEX = {direction: i for i, direction in enumerate(DIRECTIONS)}
MISSENSE_PATTERN = re.compile(rf"^([{AA}])(\d+)([{AA}])$")
STOP_PATTERN = re.compile(r"^\*\d+\*$")

# 기존 V12에서 사용한 고정 목록. 전체 암종의 모든 hotspot을 나타내는 것은 아니다.
HOTSPOTS = {
    ("IDH1", "R132H"), ("BRAF", "V600E"), ("TP53", "R175H"),
    ("TP53", "R248Q"), ("TP53", "R248W"), ("TP53", "R273H"),
    ("TP53", "R273C"), ("PIK3CA", "E545K"), ("PIK3CA", "E542K"),
    ("PIK3CA", "H1047R"), ("POLE", "P286R"), ("POLE", "V411L"),
}


def parse_token(token):
    """R132H -> miss, R132R -> syn. 나머지 토큰은 원본 V12 규칙 그대로 처리."""
    match = MISSENSE_PATTERN.fullmatch(token)
    if match:
        if match[1] == match[3]:
            return "syn", None
        return "miss", DIRECTION_INDEX[match[1] + ">" + match[3]]
    if STOP_PATTERN.fullmatch(token):
        return "stop", None
    return "other", None


def entropy(values):
    """Shannon entropy (log2). 0인 항목은 제외한다."""
    values = np.asarray(values, dtype=float)
    values = values[values > 0]
    p = values / values.sum() if len(values) else values
    return float(-(p * np.log2(p)).sum()) if len(values) else 0.0


def csr(rows, cols, values, shape):
    return sparse.csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)), shape=shape
    )


def ratios(counts):
    # 수축 보정: 5 * 방향별 치환 수 / (전체 치환 수 + 10)
    return 5 * counts / (counts.sum(1, keepdims=True) + 10)


def parse_records(frame, genes):
    """WT 제외, 유전자별 중복 토큰 제거. CV 그룹은 정규화 이전 원본 문자열."""
    records, groups = [], []
    for row in frame[genes].to_numpy():
        idx = np.flatnonzero(row != "WT")
        records.append([(int(j), tuple(sorted(set(row[j].split())))) for j in idx])
        groups.append("|".join(row))
    return records, np.array(groups, dtype=object)


def build_features(records, genes):
    """Binary, burden, AASP 2종, entropy 3종, gene-specific AASP, 조합 7종 생성."""
    n, g = len(records), len(genes)
    rows, cols, pair_rows, pair_cols, pair_values = [], [], [], [], []
    all_counts = np.zeros((n, 380), np.float32)
    nonhot_counts = all_counts.copy()
    stats = np.zeros((n, 3), np.float32)

    for i, record in enumerate(records):
        gene_count, pairs = Counter(), Counter()
        for j, tokens in record:
            for token in tokens:
                kind, direction = parse_token(token)
                # 동의 변이 등도 binary/burden/유전자 entropy에는 포함한다.
                gene_count[j] += 1
                if kind == "miss":
                    all_counts[i, direction] += 1
                    pairs[j * 380 + direction] += 1
                    if (genes[j], token) not in HOTSPOTS:
                        nonhot_counts[i, direction] += 1

        rows.extend([i] * len(gene_count))
        cols.extend(gene_count)
        for pair, count in pairs.items():
            pair_rows.append(i)
            pair_cols.append(pair)
            pair_values.append(count)

        e = entropy(list(gene_count.values()))
        k = len(gene_count)
        stats[i] = [e, e / math.log2(k) if k > 1 else 0, entropy(all_counts[i])]

    binary = csr(rows, cols, np.ones(len(rows)), (n, g))
    burden = np.asarray(binary.sum(1)).ravel()
    base = sparse.hstack(
        [binary, sparse.csr_matrix(np.log1p(np.asarray(binary.sum(1))) / 5)],
        format="csr",
    )
    pair = csr(pair_rows, pair_cols, pair_values, (n, g * 380))
    # 원본 V12는 gene-specific AASP를 횟수가 아닌 존재 여부(0/1)로 사용.
    pair.data[:] = 1

    gene_index = {gene: i for i, gene in enumerate(genes)}

    def gene(name):
        return binary[:, gene_index[name]].toarray().ravel() if name in gene_index else np.zeros(n)

    p53, atrx, rb1 = map(gene, ["TP53", "ATRX", "RB1"])
    # 세 유전자의 동반 변이 및 변이량과의 상호작용. 생물학적 가설 기반 피처.
    combos = np.column_stack([
        np.maximum(atrx, rb1), p53 * rb1, p53 * atrx, atrx * rb1,
        atrx * np.log1p(burden) / 5, rb1 * np.log1p(burden) / 5,
        p53 * np.log1p(burden) / 5,
    ])
    return {
        "base": base,
        "all_aasp": ratios(all_counts),
        "nonhot_aasp": ratios(nonhot_counts),
        "entropy": stats,
        "pair": pair,
        "combos": combos,
    }


def select_pairs(features, train_idx, minimum=10):
    """훈련 fold에서 10명 이상 관찰된 유전자-치환 조합만 선택 (검증 정보 미사용)."""
    return np.flatnonzero(
        np.asarray(features["pair"][train_idx].sum(0)).ravel() >= minimum
    )


def make_matrix(features, keep):
    """V12 combo 모델의 블록 순서 및 스케일을 정확히 유지."""
    return sparse.hstack([
        features["base"],
        sparse.csr_matrix(features["all_aasp"] * 2),
        sparse.csr_matrix(features["nonhot_aasp"] * 2),
        sparse.csr_matrix(features["entropy"]),
        features["pair"][:, keep],
        sparse.csr_matrix(features["combos"]),
    ], format="csr")
