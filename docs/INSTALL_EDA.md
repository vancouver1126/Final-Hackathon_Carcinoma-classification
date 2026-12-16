# VS Code 적용 방법

ZIP 내용을 기존 프로젝트 루트에 병합한다. `unzip -n`은 동일 이름 파일을 덮어쓰지 않는다. 원본 데이터는 포함하지 않는다.

```bash
cd ~/project/oz/ai-08/Final-Hackathon_Carcinoma-classification
unzip -n ~/Downloads/Team5_EDA_VSCode.zip -d .
uv add numpy pandas scipy scikit-learn statsmodels matplotlib
uv add --dev ipykernel
# UMAP을 실행할 경우에만:
uv add umap-learn
```

`notebooks/02_train_eda_complete.ipynb`를 열고 프로젝트 `.venv` 커널을 선택한다. 데이터 경로는 `data/raw/train.csv` 또는 `data/raw/train(2).csv`이다. 파일이 다르면 첫 셀에서 경로를 지정한다.

- `src/train_eda.py`: 기존 STEP 01–10 재현 코드
- `src/train_eda_extended.py`: STEP 11–14 재현 코드, `--umap` 옵션
- `docs/train_eda_report.html`: 기존 보고서 원본
- `docs/EDA_GUIDE.md`: 분석 목록, 결론, 다음 단계
- `results/eda_reference`: 기존 집계 결과
- `results/eda_extended`: 이번 원본 재실행 집계 결과

터미널 실행 대안:
```bash
uv run python src/train_eda.py data/raw/train.csv --out results/eda_core
uv run python src/train_eda_extended.py data/raw/train.csv --out results/eda_extended
# 선택: UMAP 설치 후
uv run python src/train_eda_extended.py data/raw/train.csv --out results/eda_extended --umap
```

STEP 01–10 실행은 데이터 크기 및 PC 사양에 따라 시간이 소요될 수 있다. UMAP은 설치 및 실제 실행 전까지 완료로 표시하지 않는다. Notebook 실행 결과는 저장/공개 전 지운다. 특히 `fold_assignments_local.csv`와 원본 행 단위 산출물은 외부 공유 금지. `.gitignore`에 `data/raw/`, `data/processed/`, `results/`, `.venv/`, `.ipynb_checkpoints/` 적용 여부 확인. 기존 파일을 무단 수정하거나 Git push 하지 않는다.
