# CORA-BN — Bangla commonsense QA research

Research code for CORA-BN (Counterfactual Option-Robust and Rationale-Aware learning for Bangla commonsense multiple-choice QA). The deliverable is a single self-contained Kaggle notebook. See `README_Kaggle.md` for the full research protocol.

## Layout

- `CORA_BN_Complete_Research_Kaggle.ipynb` — the deliverable. **Generated** — do not hand-edit; change the sources in `.build/` and rebuild.
- `.build/` — notebook sources and tooling:
  - `preparation.py`, `data_pipeline.py`, `model_engine.py`, `evaluation.py`, `orchestration.py` — code that becomes notebook cells.
  - `build_notebook.py` — assembles the notebook from those files.
  - `test_models.py` — fast synthetic model tests (tiny random encoders).
  - `test_notebook_integration.py` — runs every notebook code cell end to end in smoke mode with tiny random encoders (no downloads).
  - `test_review_gates.py` — data-pipeline-only checks that unsafe human-review CSVs are rejected.
  - `audit_workbook.py` — structural audit of the dataset.
- `data/Thesis Final Dataset-EXL.xlsx` — the dataset (sheet `gsheet`). Never modify labels.

## Commands

```bash
python3 .build/build_notebook.py              # rebuild the notebook after editing .build/*.py
python3 .build/test_models.py                 # quick synthetic tests
python3 .build/test_notebook_integration.py   # full notebook smoke run (slower)
python3 .build/test_review_gates.py           # review-CSV gate checks (no training)
python3 .build/audit_workbook.py              # dataset audit -> .build/data_audit.json
```

## Rules

- Synthetic/smoke results are code checks only — never report them as research results.
- Never change test labels based on model output; keep the fixed train/val/test split.
- Keep the notebook runnable on Kaggle (P100/T4 GPU, Python 3.10+, Transformers 4.x). Don't replace Kaggle's PyTorch.
- Cloud sessions have no GPU; dependencies (CPU PyTorch + `requirements.txt`) are installed by `.claude/hooks/session-start.sh`.
