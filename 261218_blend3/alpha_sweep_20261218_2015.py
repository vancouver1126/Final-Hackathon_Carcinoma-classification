# -*- coding: utf-8 -*-
"""
=============================================================================
 암환자 유전체 변이 기반 26개 암종 분류 (DACON x 오즈코딩스쿨)
 TEAM 05
=============================================================================
 실행   : python train_predict.py
 산출물 : ./outputs/  (파일명에 실행 날짜·시각·버전·설정이 자동으로 붙는다)

 [버전 이력]
   v1  2026-12-17 14:23  유전자 0/1 + 유전자x유형 + hotspot + 변이량 17
                         다항 로지스틱 C=10                      OOF 0.4422
   v2  2026-12-17 16:42  + 아미노산 치환 380칸 (독립 블록 L2 정규화)   OOF 0.4924
   v3  2026-12-17 18:11  + One-vs-Rest C=1 (동등하지만 10배 빠름)    OOF 0.4974
   v4  2026-12-17 19:30  + LightGBM 과 블렌딩 (LogReg 0.8 : LGBM 0.2)  OOF 0.5128
   s-lr  2026-12-18 15:45  [단독] LogisticRegression 전용. AA 조건부 끔 (선형 모델에는 손해)
   v7  2026-12-18 15:00  + fold 앙상블 (fold 모델 5개의 test 예측을 평균)
                         + AA 조건부 적용 (미스센스 적은 샘플은 AA 블록 비움)
   v6  2026-12-18 14:00  + 파서 정규화 — 같은 뜻의 다른 표기를 같게 읽는다
                         (p. 접두어 / 세 글자 아미노산 / 대소문자 / Ter / 세미콜론)
                         train 에는 이런 표기가 0건이라 결과는 바뀌지 않는다.
                         근거: 팀 스트레스 테스트에서 표기만 바꿔도 예측 90% 이상 변동
   v5  2026-12-17 21:40  [버그 수정] 빈칸 셀을 "변이 있음"으로 세던 문제
                         [버그 수정] 유전자명에 FS 가 든 프레임시프트 13개 오분류
                         + n_jobs=1 로 고정해 실행할 때마다 같은 점수가 나오게 함

 [데이터 누수 방지 설계]
 - test.csv 는 7단계(추론)에서 처음 읽으며, 그 이후 어떤 fit() 도 호출하지 않는다.
 - 모든 어휘(vocabulary), 스케일러, 사전확률은 "학습 데이터"에서만 만든다.
   · 교차검증 중에는 학습 fold 에서만
   · 최종 학습 시에는 train.csv 전체에서
 - test 에 적용하는 연산은 (1) 행 단위 문자열 파싱, (2) 학습에서 만든 규칙의 적용뿐이다.
   행 단위 연산은 대회 규정의 허용 사례에 해당한다.
 - 외부 데이터(유전자 목록, 경로 주석 등)는 모델 입력에 사용하지 않는다.
=============================================================================
"""

import re
import time
from datetime import datetime
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, normalize

warnings.filterwarnings("ignore")

# =============================================================================
# 0. 설정 — 재현성을 위해 모든 값을 여기 모아 고정한다
# =============================================================================
from datetime import datetime

VERSION = "s-lr"                                   # 이 코드의 버전 (헤더 이력 참고)
RUN_TS  = datetime.now().strftime("%Y%m%d_%H%M")   # 실행 시각. 산출물 파일명에 붙는다
# --- 경로 ---------------------------------------------------------------
# 이 파일을 프로젝트 최상위(cancer-subtype-classification/)에 두고 실행한다.
#   data/raw/train.csv , data/raw/test.csv , data/sample_submission.csv
DATA_DIR = Path("./data")              # sample_submission.csv 위치
RAW_DIR  = Path("./data/raw")          # train.csv / test.csv 위치
OUT_DIR  = Path("./outputs")           # 제출 파일 저장 위치 (없으면 자동 생성)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 실행 시각 — 산출물 파일명 끝에 붙여 버전을 구분한다 (예: ..._20261217_1815.csv)

def stamp(kind: str, model: str, ext: str) -> Path:
    """산출물 파일명을 만든다.
       형식: <종류>_<YYMMDD>_<HHMM>_<버전>_<모델>_<설정>.<확장자>
       예  : submission_261217_1830_v3_logreg_aa-ovr.csv
       같은 이름으로 덮어쓰는 일이 없도록 실행 시각과 설정을 모두 넣는다."""
    cfg = []
    if USE_POSITION: cfg.append("pos")
    if USE_AA:       cfg.append("aa")
    if model == "logreg": cfg.append(MULTICLASS)
    tail = ("_" + "-".join(cfg)) if cfg else ""
    return OUT_DIR / f"{kind}_{RUN_TS}_{VERSION}_{model}{tail}.{ext}"


def find(name: str) -> Path:
    """data/raw/ 와 data/ 두 곳을 모두 뒤져서 파일을 찾는다.
       폴더 구성이 달라도 동작하도록 하기 위한 안전장치."""
    for d in (RAW_DIR, DATA_DIR):
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(
        f"{name} 을(를) 찾을 수 없습니다. 다음 위치를 확인하세요:\n"
        f"  {RAW_DIR / name}\n  {DATA_DIR / name}"
    )

SEED        = 42                   # 난수 고정 (fold 분할, 모델 초기화)
N_SPLITS    = 5                    # 교차검증 fold 수
ALPHA       = 0.3                  # 사전확률 보정 강도 (0=보정없음, 1=완전균형)
MIN_GENETYPE = 3                   # 유전자x유형 feature 최소 관찰 샘플 수
MIN_HOTSPOT  = 5                   # 정확치환(hotspot) feature 최소 관찰 샘플 수
MIN_POSITION = 5                   # 유전자×위치 feature 최소 관찰 샘플 수

LOGREG_C = 1.0                     # 규제 강도. ovr 은 1, multinomial 은 10 이 최적

# --- 성능 향상 방안 조합 스위치 -------------------------------------------
# 2026-12-17 실험 결과 (OOF Macro F1, group CV):
#   기준                      0.4421
#   + 위치        (①)         0.4351   -0.007  → 끔
#   + 아미노산치환 (②)         0.4924   +0.050  → 켬
#   + ① + ②                  0.4860   -0.006  → ① 은 함께 써도 손해
#   C=3 / C=30               0.4437 / 0.4377   차이 없음 → 10 유지
USE_POSITION = False   # ① 유전자×단백질위치 feature
USE_AA       = True    # ② 아미노산 치환 구성 380칸

# 로지스틱 회귀의 다중분류 방식
#   "ovr"         : 26개를 "이 암이냐 아니냐" 26개 문제로 분리. C=1  → OOF 0.4986, 7초
#   "multinomial" : 26개를 한 번에 푸는 기본 방식.        C=10 → OOF 0.4924, 75초
#   두 값의 차이 0.0062 는 fold 분산(0.0034)의 두 배로, 판정선 0.008 아래다.
#   = 통계적으로 동등. 속도가 빨라 ovr 을 기본값으로 둔다.
MULTICLASS = "ovr"

# --- 블렌딩 -----------------------------------------------------------------
# 서로 다른 모델의 예측 확률을 가중평균한다. 각 모델이 잘하는 구간이 다르기 때문이다.
#   변이 1~5개 구간  : LogReg   0.186 > LightGBM 0.157
#   변이 101개 이상  : LightGBM 0.303 > LogReg   0.278
# 가중치 0.8 은 OOF 를 반으로 갈라 20회 검증해 정한 값이다
# (평균 이득 +0.0110, 20회 중 19회 양수, 선택 가중치 중앙값 0.80).
# fold 앙상블 — 전체 train 모델 하나로 추론하는 대신, 교차검증에서 만든 fold
# 모델 5개의 test 예측까지 함께 평균한다. 각 모델은 서로 다른 80% 를 보므로
# 평균하면 분산이 준다. OOF 로는 효과를 잴 수 없다 (리더보드에서만 확인 가능).
FOLD_ENSEMBLE = True
# AA 블록을 미스센스가 이 개수 미만인 샘플에서 0 으로 비운다. 0 이면 끔.
# 미스센스 2~3개로 380칸 조성을 추정하는 것은 노이즈이기 때문이다. 행 단위 규칙.
# 측정: 전체 +0.0017 (5 seed 중 4 양수) / SARC(육종) +0.039 (5 seed 전부 양수)
AA_MIN_MISSENSE = 0

BLEND        = False     # False 면 LightGBM 도 건너뛰어 전체가 1분 안에 끝난다     # True 면 LogReg + LightGBM 블렌딩 제출 파일을 추가로 만든다
BLEND_W      = 0.8      # LogisticRegression 비중. LightGBM 은 1 - BLEND_W

LGBM_PARAMS = dict(     # 희소 데이터에 맞춘 설정. 기본값(0.4659)보다 0.025 높다
    n_estimators=500, learning_rate=0.05, num_leaves=15,
    min_child_samples=5, colsample_bytree=0.3, reg_lambda=1.0,
    random_state=SEED, n_jobs=1, verbose=-1,
)

print("=" * 70)
print("실행 환경")
print(f"  numpy {np.__version__} / pandas {pd.__version__}")
import sklearn; print(f"  scikit-learn {sklearn.__version__}")
import sys;     print(f"  python {sys.version.split()[0]}")
print("=" * 70)


def read_table(path):
    """CSV 를 읽고 컬럼명의 앞뒤 공백을 제거한다.
       파일에 따라 'ID       ' , ' A2M    ' 처럼 자리맞춤 공백이 섞여 들어올 수
       있다. 공백은 이름의 일부가 아니므로 떼어내고 맞춘다. 셀 값의 공백은
       파서(tokenize)가 이미 처리한다. train/test 에 똑같이 적용하는 입력 규칙이다."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[])
    df.columns = [c.strip() for c in df.columns]
    return df


# =============================================================================
# 1. 변이 문자열 파서
#    셀 값 예: "R273H"  "V600E L597Q"  "Q162*"  "A12fs"  "WT"
#    한 셀 안에서만 동작하는 행 단위 연산 → test 에 그대로 적용해도 누수가 아니다.
# =============================================================================
_SUB  = re.compile(r"^([A-Z])(\d+)([A-Z])$")        # R273H  : 아미노산 치환
_STOP = re.compile(r"^([A-Z])(\d+)(\*|X|Ter)$", re.I)  # Q162*  : 종결(넌센스)
_POS  = re.compile(r"^([A-Z])(\d+)")               # 위치 숫자만 뽑기

# --- 표기 정규화 -------------------------------------------------------------
# 같은 변이를 여러 방식으로 쓸 수 있다. 단백질 변이의 국제 표준 표기(HGVS)는
# p.Arg273His 처럼 쓰고, 우리 train 은 R273H 로 쓴다. 어느 쪽으로 들어오든
# 같은 변이로 읽도록 입력 계약을 정의한다.
#
# train 에는 p. 접두어 0건, 세 글자 표기 0건, Ter 0건, 세미콜론 0건, wt 변형 0건,
# 빈칸 0건이므로 이 정규화로 train 결과는 한 글자도 바뀌지 않는다.
# 즉 test 를 보고 맞춘 것이 아니라, 정의되지 않았던 입력을 정의한 것이다.
#
# 필요성의 근거는 팀 스트레스 테스트다. train 을 인위적으로 다른 표기로 바꾸면
# 예측의 90% 이상이 달라지고 F1 이 0.86 에서 0.03 까지 떨어진다.
_AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
        "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
        "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
        "TYR": "Y", "VAL": "V"}
_T3 = "|".join(_AA3)
_P  = re.compile(r"^p\.", re.I)                                   # p. 접두어
_END = r"(?:Ter|X|\*)"                                            # 종결 표기 3종
# 토큰 "전체"가 치환 표기일 때만 바꾼다. 일부만 보고 바꾸면 LLYSRLE683fs 의
# LYS 를 아미노산으로 착각해 LKRLE683fs 가 되어버린다. (실제로 겪은 버그)
_N3 = re.compile(rf"^({_T3})(\d+)(({_T3})|{_END})$", re.I)         # Arg273His
_N1 = re.compile(rf"^([A-Za-z])(\d+)(([A-Za-z])|{_END})$", re.I)   # r273h / Q162Ter
_SPLIT = re.compile(r"[\s;,]+")          # 공백 · 세미콜론 · 쉼표를 모두 구분자로
def _is_fs(t: str) -> bool:
    """끝이 fs 면 frameshift. 단 721_722LA>FS 처럼 치환 결과가 Phe-Ser 인
       delins 표기는 제외한다 (대문자 FS 를 frameshift 로 오인한 적이 있다)."""
    if ">" in t or "_" in t:
        return False
    return t.lower().endswith("fs")

def normalize_token(token: str) -> str:
    """같은 뜻의 다른 표기를 한 가지 형태로 모은다. 토큰 하나짜리 행 단위 연산.
       어느 패턴에도 안 맞으면 원문을 그대로 둔다 (섣불리 건드리지 않는다)."""
    t = _P.sub("", token.strip())
    if not t:
        return ""
    for pat, three in ((_N3, True), (_N1, False)):
        m = pat.match(t)
        if not m:
            continue
        a, pos, b = m.group(1), m.group(2), m.group(3)
        a = _AA3[a.upper()] if three else a.upper()
        b = "*" if b.upper() in ("TER", "X", "*") else (
            _AA3[b.upper()] if three else b.upper())
        return f"{a}{pos}{b}"
    return t

def tokenize(cell: str):
    """셀 문자열을 변이 토큰 집합으로 분리한다. 같은 셀 안의 중복은 제거.
       WT · wt · 빈칸 · 공백만 있는 셀은 모두 '변이 없음' 으로 본다."""
    out = set()
    for raw in _SPLIT.split(cell):
        t = normalize_token(raw)
        if t and t.upper() != "WT":
            out.add(t)
    return out             # 끝이 fs = frameshift (대소문자 무시)

def classify(token: str) -> str:
    """토큰 하나를 변이 유형으로 분류한다.
       mis = 미스센스(아미노산 바뀜)   syn = 동의(안 바뀜)
       non = 넌센스(종결)             fs  = 프레임시프트·스플라이스
       oth = 기타·복합표기
       ※ 넌센스와 프레임시프트를 나누는 이유: LAML(급성 골수성 백혈병)은
          프레임시프트 비율이 15.1%로 다른 암종과 뚜렷이 다르다."""
    t = token
    if "splice" in t.lower():
        return "fs"
    if _is_fs(t):                          # frameshift
        return "fs"
    if _STOP.match(t):
        return "non"
    m = _SUB.match(t)
    if m:
        return "syn" if m.group(1) == m.group(3) else "mis"
    return "oth"

# 유전자x유형 feature 에서는 넌센스와 프레임시프트를 "절단형(tr)" 하나로 합친다.
# (유전자별로 쪼개면 희소해져서 학습이 어려워진다. 변이량 쪽에서는 나눠서 쓴다.)
TR_MERGE = {"mis": "mis", "syn": "syn", "non": "tr", "fs": "tr", "oth": "oth"}


# =============================================================================
# 2. 원본 테이블 -> 모델 재료로 1회 변환
#    (행 단위 연산만 하므로 train/test 모두에 동일하게 적용 가능)
# =============================================================================
TYPES = ["mis", "syn", "non", "fs", "oth"]   # 변이량 집계용 (5종)

# 20개 표준 아미노산의 모든 치환 쌍 380가지. 생물학 상수이지 외부 데이터가 아니다.
_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_PAIRS = [f"{a}>{b}" for a in _AAS for b in _AAS if a != b]
AA_INDEX = {p: i for i, p in enumerate(AA_PAIRS)}

def extract(df: pd.DataFrame, gene_cols: list):
    """반환값
       binary     : (n, 유전자수) 0/1 희소행렬 — 해당 유전자에 변이가 있는가
       gt_sets    : 행별 {"유전자|유형"} 집합  — 유형 정보 보존
       hs_sets    : 행별 {"유전자|정확치환"} 집합 — 반복 변이(hotspot) 후보
       pos_sets   : 행별 {"유전자|위치"} 집합 — ① 위치 feature 재료
       aa_mat     : (n, 380) 아미노산 치환 종류별 개수 (20x19 고정) — ② AA feature 재료
       burden     : (n, 17) 변이량 집계 — 변이 유전자 수, 토큰 수, 유형별 개수·비율 등
    """
    A = df[gene_cols].to_numpy(dtype=object)
    n = len(df)

    rows, cols = [], []        # binary 희소행렬 좌표
    gt_sets, hs_sets, pos_sets, burden = [], [], [], []
    aa_rows = []

    for i, r in enumerate(A):
        gt, hs, pos, types, aas = set(), set(), set(), [], []
        n_gene = 0
        for gi, cell in enumerate(r):
            # 변이 토큰이 하나도 없으면 변이 없음으로 본다.
            # 예전에는 cell != "WT" 만 보았기 때문에, 빈칸이나 공백만 있는 셀이
            # "변이는 있는데 내용을 모르는 유전자" 로 집계되어 변이량이 부풀려졌다.
            # train 에는 빈칸이 0개라 결과가 바뀌지 않지만, 입력이 어떻게 들어오든
            # 같은 뜻으로 해석되도록 규칙을 완전하게 만든 것이다. (행 단위 연산)
            toks = tokenize(cell)      # WT · wt · 빈칸은 tokenize 가 이미 걸러낸다
            if not toks:
                continue
            n_gene += 1
            rows.append(i); cols.append(gi)
            for t in toks:
                ty = classify(t)
                types.append(ty)
                gt.add(f"{gene_cols[gi]}|{TR_MERGE[ty]}")
                hs.add(f"{gene_cols[gi]}|{t}")
                mp = _POS.match(t)
                if mp:
                    pos.add(f"{gene_cols[gi]}|{mp.group(2)}")
                ms = _SUB.match(t)
                if ms and ms.group(1) != ms.group(3):
                    aas.append(f"{ms.group(1)}>{ms.group(3)}")   # 예: R>H
        gt_sets.append(gt); hs_sets.append(hs); pos_sets.append(pos); aa_rows.append(aas)

        # --- 변이량 집계 17개 ---
        n_tok = len(types)
        cnt   = [types.count(t) for t in TYPES]
        d     = max(n_tok, 1)                       # 0 나눗셈 방지
        burden.append([
            n_gene, np.log1p(n_gene),               # 변이 유전자 수 (원값·로그)
            n_tok,  np.log1p(n_tok),                # 변이 토큰 수   (원값·로그)
            *cnt,                                   # 유형별 개수 5개
            *[c / d for c in cnt],                  # 유형별 비율 5개
            (cnt[2] + cnt[3]) / d,                  # 절단형(넌센스+프레임시프트) 비율
            n_tok / max(n_gene, 1),                 # 유전자당 토큰 수
            float(n_gene == 0),                     # all-WT 여부 (THYM 신호)
        ])

    binary = sp.csr_matrix(
        (np.ones(len(rows), np.float32), (rows, cols)),
        shape=(n, len(gene_cols)),
    )
    # 아미노산 치환 행렬 — 20x19=380 칸 고정. train 에 안 나타난 치환도 열은 유지한다.
    aa_mat = np.zeros((n, len(AA_PAIRS)), dtype=np.float32)
    for i, lst in enumerate(aa_rows):
        for a in lst:
            j = AA_INDEX.get(a)
            if j is not None:
                aa_mat[i, j] += 1
    return binary, gt_sets, hs_sets, pos_sets, aa_mat, np.array(burden, dtype=np.float32)


# =============================================================================
# 3. Featurizer — fit 은 학습 데이터만 보고, transform 은 그 규칙을 적용만 한다
#    ★ 누수 방지의 핵심. fit() 에 들어가는 인덱스는 항상 학습용뿐이다.
# =============================================================================
class Featurizer:
    def __init__(self, linear: bool):
        self.linear = linear      # 선형 모델이면 L2 정규화 + 변이량 표준화

    def _vocab(self, sets, idx, min_count):
        """학습 행에서 min_count 번 이상 등장한 항목만 feature 로 채택."""
        c = Counter(t for i in idx for t in sets[i])
        return {t: j for j, t in enumerate([t for t, n in c.items() if n >= min_count])}

    def _encode(self, sets, vocab):
        """어휘에 있는 항목만 0/1 로 인코딩. 어휘에 없는 변이는 버린다(unknown 처리)."""
        r, c = [], []
        for i, s in enumerate(sets):
            for t in s:
                j = vocab.get(t)
                if j is not None:
                    r.append(i); c.append(j)
        return sp.csr_matrix((np.ones(len(r), np.float32), (r, c)),
                             shape=(len(sets), len(vocab)))

    def fit(self, binary, gt, hs, pos, aa, burden, idx):
        """idx = 학습에 쓸 행 번호만. 여기서만 어휘와 스케일러가 만들어진다."""
        self.gt_vocab  = self._vocab(gt,  idx, MIN_GENETYPE)
        self.hs_vocab  = self._vocab(hs,  idx, MIN_HOTSPOT)
        self.pos_vocab = self._vocab(pos, idx, MIN_POSITION) if USE_POSITION else {}
        self.scaler    = StandardScaler().fit(burden[idx])
        return self

    def transform(self, binary, gt, hs, pos, aa, burden):
        """학습에서 정한 규칙을 그대로 적용. 새 규칙을 만들지 않는다."""
        G  = self._encode(gt, self.gt_vocab)
        H  = self._encode(hs, self.hs_vocab)
        Bd = self.scaler.transform(burden) if self.linear else burden

        if self.linear:
            # 선형 모델: 블록마다 따로 L2 정규화한다.
            # ★ 중요 — AA 를 burden 과 함께 표준화해 붙이면 dense 블록이 희소 블록을
            #   압도해 성능이 0.44 → 0.37 로 무너진다(2026-12-17 확인). 반드시 별도 블록.
            parts = [normalize(binary), normalize(G), normalize(H)]
            if USE_POSITION:
                parts.append(normalize(self._encode(pos, self.pos_vocab)))
            if USE_AA:
                parts.append(normalize(sp.csr_matrix(aa)))
            parts.append(sp.csr_matrix(Bd))
        else:
            parts = [binary, G, H]
            if USE_POSITION:
                parts.append(self._encode(pos, self.pos_vocab))
            if USE_AA:
                parts.append(sp.csr_matrix(aa))
            parts.append(sp.csr_matrix(Bd))
        return sp.hstack(parts).tocsr()


# =============================================================================
# 4. 사전확률 보정
#    Macro F1 은 26개 클래스를 동등하게 평가하는데, 모델은 큰 클래스로 쏠린다.
#    확률을 (클래스 빈도)^ALPHA 로 나눠 쏠림을 완화한다.
#    ★ 빈도는 "학습 데이터"에서만 계산한다 (test 미사용).
# =============================================================================
def apply_prior(proba, y_train, n_class):
    prior = np.bincount(y_train, minlength=n_class) / len(y_train)
    return proba / (prior ** ALPHA)


# =============================================================================
# 5. 데이터 로드 (train 만) 및 교차검증 평가
# =============================================================================
print("\n[1/5] train.csv 로드")
train = read_table(find("train.csv"))
GENES = [c for c in train.columns if c not in ("ID", "SUBCLASS")]
le = LabelEncoder()
y  = le.fit_transform(train["SUBCLASS"].to_numpy())
N_CLASS = len(le.classes_)
LABELS  = np.arange(N_CLASS)
print(f"      {len(train):,}행 x {len(GENES):,}유전자 / {N_CLASS}개 클래스")

print("[2/5] 변이 문자열 파싱")
t0 = time.time()
tr_bin, tr_gt, tr_hs, tr_pos, tr_aa, tr_bd = extract(train, GENES)
if AA_MIN_MISSENSE > 0:                    # burden 5번째 열 = 미스센스 개수
    tr_aa[tr_bd[:, 4] < AA_MIN_MISSENSE] = 0
print(f"      완료 ({time.time()-t0:.0f}초)")

# --- 교차검증용 그룹: 변이 패턴이 같은 행은 같은 fold 로 묶는다 -----------------
#     같은 패턴이 학습/검증에 갈라지면 체계적 오분류가 생겨 점수가 왜곡된다.
#     all-WT 행(94명)은 비특이적이므로 각각 독립 그룹으로 둔다.
#     그룹 키 = "변이된 유전자 집합" (= Binary 패턴). 팀 공통 기준과 동일하게 맞춘다.
pat = [hash(tuple(tr_bin.indices[tr_bin.indptr[i]:tr_bin.indptr[i+1]])) for i in range(tr_bin.shape[0])]
nmut = tr_bd[:, 0]
groups, seen, nxt = np.empty(len(train), np.int64), {}, 0
for i, (k, nm) in enumerate(zip(pat, nmut)):
    if nm == 0:
        groups[i] = nxt; nxt += 1
    else:
        if k not in seen:
            seen[k] = nxt; nxt += 1
        groups[i] = seen[k]

# LogisticRegression 에 n_jobs 를 주지 않는다: sklearn 1.10 에서 제거된 인자이며
# lbfgs 다항 분류에서는 원래 효과가 없었다.
MODELS = {
    "logreg": (f"LogisticRegression({MULTICLASS})", True, lambda: (
        OneVsRestClassifier(LogisticRegression(C=LOGREG_C, max_iter=3000), n_jobs=1)
        if MULTICLASS == "ovr" else LogisticRegression(C=LOGREG_C, max_iter=2000))),
}
# 이 파일은 단독 모델 전용이다. 블렌딩하지 않으므로 모델을 하나만 둔다.
MODELS = {"logreg": MODELS["logreg"]}      # 이 파일은 단독 모델 전용

print(f"[3/5] 교차검증 ({N_SPLITS}-fold, 그룹 분할)")
cv = list(StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED).split(tr_bin, y, groups))

# --- 팀 블렌딩용 메타 정보 --------------------------------------------------
# 다른 사람의 OOF 확률과 섞으려면 (1) 행 순서 (2) fold 배정 (3) 클래스 열 순서
# 세 가지가 같아야 한다. 서로 맞는지 확인할 수 있도록 파일로 남긴다.
_fold = np.empty(len(y), dtype=int)
for _k, (_, _va) in enumerate(cv):
    _fold[_va] = _k
pd.DataFrame({"ID": train["ID"].to_numpy(), "row": np.arange(len(y)),
              "SUBCLASS": le.inverse_transform(y), "fold": _fold}
             ).to_csv(stamp("fold_assign", "meta", "csv"), index=False, encoding="UTF-8-sig")
pd.DataFrame({"col": np.arange(N_CLASS), "SUBCLASS": le.classes_}
             ).to_csv(stamp("class_order", "meta", "csv"), index=False, encoding="UTF-8-sig")
print(f"      블렌딩용 메타 저장 (fold 배정 / 클래스 열 순서)")
oof_scores = {}
oof_store  = {}      # 블렌딩에 쓸 OOF 확률 보관
fold_models = {}     # fold 앙상블용: (featurizer, 모델, 그 fold 의 학습 라벨)

for key, (name, linear, make) in MODELS.items():
    t0 = time.time()
    oof = np.zeros((len(y), N_CLASS))
    RAW = np.zeros((len(y), N_CLASS))
    PRIOR_OF_ROW = np.zeros((len(y), N_CLASS))
    for tr_idx, va_idx in cv:
        fz = Featurizer(linear).fit(tr_bin, tr_gt, tr_hs, tr_pos, tr_aa, tr_bd, tr_idx)  # ★ 학습 fold 만
        X  = fz.transform(tr_bin, tr_gt, tr_hs, tr_pos, tr_aa, tr_bd)
        m  = make().fit(X[tr_idx], y[tr_idx])
        _raw = m.predict_proba(X[va_idx])
        RAW[va_idx] = _raw
        PRIOR_OF_ROW[va_idx] = (np.bincount(y[tr_idx], minlength=N_CLASS) / len(tr_idx))
        oof[va_idx] = apply_prior(_raw, y[tr_idx], N_CLASS)
        if FOLD_ENSEMBLE:
            fold_models.setdefault(key, []).append((fz, m, y[tr_idx]))
    s = f1_score(y, oof.argmax(1), average="macro", labels=LABELS, zero_division=0)
    oof_scores[key] = s
    print(f"      {name:<20} OOF Macro F1 = {s:.4f}  ({time.time()-t0:.0f}초)")
    oof_store[key] = oof
    np.save(stamp("oof_proba", key, "npy"), oof)   # 나중에 블렌딩할 때 사용


# ===========================================================================
#  ALPHA 스윕 진단  (train 만 사용. test 는 열지 않는다)
# ===========================================================================
from sklearn.metrics import precision_recall_fscore_support
print()
print("=" * 78)
print("  ALPHA 스윕 — 희귀 암종 과잉 예측 점검")
print("=" * 78)
WATCH = ["ACC", "DLBC", "BRCA", "KIPAN"]
widx  = {c: int(np.where(le.classes_ == c)[0][0]) for c in WATCH if c in le.classes_}
rows = []
for a in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    P   = RAW / (PRIOR_OF_ROW ** a)
    pr  = P.argmax(1)
    mf1 = f1_score(y, pr, average="macro", labels=LABELS, zero_division=0)
    rec = {"alpha": a, "macroF1": round(mf1, 4)}
    p_, r_, f_, _ = precision_recall_fscore_support(
        y, pr, labels=list(range(N_CLASS)), zero_division=0)
    for c, i in widx.items():
        rec[f"{c}_예측수"] = int((pr == i).sum())
        rec[f"{c}_정밀도"] = round(float(p_[i]), 3)
        rec[f"{c}_재현율"] = round(float(r_[i]), 3)
        rec[f"{c}_F1"]     = round(float(f_[i]), 3)
    rows.append(rec)
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print()
print("  train 실제 인원:", {c: int((y == i).sum()) for c, i in widx.items()},
      f"/ 전체 {len(y)}")
print()
print("  fold 별 ACC·DLBC 예측 수 (alpha=0.30 기준)")
P30 = (RAW / (PRIOR_OF_ROW ** 0.30)).argmax(1)
for c, i in widx.items():
    per = [int(((P30 == i) & (_fold == k)).sum()) for k in range(N_SPLITS)]
    tru = [int(((y == i) & (_fold == k)).sum()) for k in range(N_SPLITS)]
    print(f"    {c:<6} 예측 {per}  실제 {tru}")
np.save(OUT_DIR / f"raw_oof_{RUN_TS}.npy", RAW)
np.save(OUT_DIR / f"prior_of_row_{RUN_TS}.npy", PRIOR_OF_ROW)
print()
print("  보정 전 확률 저장 완료 — 추후 alpha 재탐색에 재학습 불필요")
