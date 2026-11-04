# Bangla NLP research notebooks (CORA-BN and SACR-BN)

This repository holds two independent research projects. Each deliverable is a single self-contained Kaggle notebook generated from sources in `.build/`.

- **CORA-BN** — Counterfactual Option-Robust and Rationale-Aware learning for Bangla commonsense multiple-choice QA. Protocol: `README_Kaggle.md`.
- **SACR-BN** — Sarcasm-Aware Conditional Label-Relation learning for multi-task Bangla meme text classification (ECCE 2027). Protocol: `EXPERIMENT_CONFIGURATION.md`; Kaggle steps: `README_Kaggle_Instructions.md`.

## Layout

- `CORA_BN_Complete_Research_Kaggle.ipynb`, `SACR_BN_Complete_Kaggle_Experiment.ipynb` — the deliverables. **Generated** — do not hand-edit; change the sources and rebuild.
- `.build/` — CORA-BN sources and tooling:
  - `preparation.py`, `data_pipeline.py`, `model_engine.py`, `evaluation.py`, `orchestration.py` — code that becomes notebook cells.
  - `build_notebook.py` — assembles the CORA-BN notebook.
  - `test_models.py`, `test_notebook_integration.py` — tiny-random-encoder tests; `audit_workbook.py` — dataset audit.
- `.build/sacr_bn/s01_setup.py … s07_reporting.py` — SACR-BN notebook sources in percent format (`# %%` code cell, `# %% [markdown]` markdown cell written as `# ` comments). Write non-ASCII control characters as `chr(0x...)`, not `"\u..."` escapes.
- `.build/build_sacr_bn_notebook.py` — assembles the SACR-BN notebook and checks sections 1–30.
- `.build/sacr_bn_testlib.py`, `.build/test_sacr_bn_models.py`, `.build/test_sacr_bn_notebook.py` — SACR-BN tests with tiny random local encoders (no downloads); reports land in `.build/sacr_bn/*_report.json`.
- `data/Thesis Final Dataset-EXL.xlsx` (CORA-BN, sheet `gsheet`) and `data/bengali_meme_dataset.csv` (SACR-BN) — datasets. Never modify labels.

## Commands

```bash
python3 .build/build_notebook.py              # rebuild CORA-BN after editing .build/*.py
python3 .build/test_models.py                 # CORA-BN quick synthetic tests
python3 .build/test_notebook_integration.py   # CORA-BN full notebook smoke run (slower)
python3 .build/audit_workbook.py              # CORA-BN dataset audit -> .build/data_audit.json
python3 .build/build_sacr_bn_notebook.py      # rebuild SACR-BN after editing .build/sacr_bn/*.py
python3 .build/test_sacr_bn_models.py         # SACR-BN unit tests (~1 min)
python3 .build/test_sacr_bn_notebook.py       # SACR-BN end-to-end: search, smoke, resume, 2-seed full mode, guards (~15 min)
```

## Rules

- Synthetic/smoke results are code checks only — never report them as research results.
- Never change test labels based on model output; keep each project's fixed, persisted train/val/test split.
- Keep the notebooks runnable on Kaggle (P100/T4 GPU, Python 3.10+). CORA-BN targets Transformers 4.x; SACR-BN is tested with Transformers 4.44–5.x and pandas 2–3. Don't replace Kaggle's PyTorch.
- SACR-BN uses exactly three backbones (BanglaBERT, mBERT, multilingual DistilBERT); don't add others unless asked.
- SACR-BN hyperparameters are chosen only on the validation partition (search runs never touch test); never tune on test scores.
- Cloud sessions have no GPU; dependencies (CPU PyTorch + `requirements.txt`) are installed by `.claude/hooks/session-start.sh`.
