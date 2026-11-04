# SACR-BN on Kaggle — step-by-step instructions

Notebook: **`SACR_BN_Complete_Kaggle_Experiment.ipynb`** (self-contained; no other file from this repository is needed on Kaggle).
Paper: *SACR-BN: Sarcasm-Aware Conditional Label-Relation Learning for Multi-Task Bangla Meme Text Classification* (ECCE 2027).

The notebook is delivered **unexecuted and without results**. Every number, table and figure is produced by the runs you execute. Smoke-mode outputs are software diagnostics and must never be reported. See `EXPERIMENT_CONFIGURATION.md` for the full protocol.

---

## 1. Upload the dataset

1. On kaggle.com open **Datasets → New Dataset**, upload `bengali_meme_dataset.csv` **without renaming it**, and create the dataset (private is fine).
2. The notebook finds the file automatically anywhere under `/kaggle/input/**/bengali_meme_dataset.csv`. If you attach two *different* files with that name it stops and asks you to set `DATASET_PATH` in Section 3; byte-identical copies are accepted.

## 2. Import the notebook and enable GPU + Internet

1. **Code → New Notebook**, then **File → Import Notebook** and upload `SACR_BN_Complete_Kaggle_Experiment.ipynb`.
2. **Add Input** (right-hand panel) → *Your Datasets* → select the dataset from step 1.
3. **Settings → Accelerator → GPU T4 x2** (recommended). The notebook uses one GPU. A P100 also works if the PyTorch build in your Kaggle image still supports it; if Section 2 reports *“no kernel image is available”*, switch to T4.
4. **Settings → Internet → On** (requires a phone-verified Kaggle account). Internet is needed to download the three checkpoints (`csebuetnlp/banglabert`, `google-bert/bert-base-multilingual-cased`, `distilbert/distilbert-base-multilingual-cased`, about 1.7 GB in total), the official BanglaBERT normalizer (GitHub) and Captum (PyPI). Offline use is described in §8.

Kaggle interface labels change from time to time; the settings above are the ones to look for.

## 3. Run a smoke test first (recommended)

1. In **Section 3** set `RUN_MODE = "smoke"`.
2. **Run All**.
3. Smoke mode uses the *real* models and the *same persisted split*, but only 96/48/48 records per partition, one epoch of at most 6 batches and one seed, for every experiment E1–E6, A1–A5 and S1, including a 2-candidate validation-only search per experiment. It checks downloads, tokenization, model initialization, forward/backward passes, the search and its freezing, logging, saving, evaluation, plotting and export.
4. Outputs go to `/kaggle/working/SACR_BN_SMOKE_DIAGNOSTICS/` (separate from research results) and every file, table and figure is stamped `SMOKE_DIAGNOSTIC__NOT_RESEARCH_RESULTS`.
5. The final cell (Section 30) must show no `FAIL`. Smoke metrics are meaningless as research numbers.

## 4. Run the full experiment

1. In **Section 3** set `RUN_MODE = "full"` (the default).
2. Prefer **Save Version → Save & Run All (Commit)**: the notebook then runs in the background (Kaggle allows up to about 12 hours per session) and `/kaggle/working` is saved as the version's output. Interactive **Run All** also works but stops when the browser session times out.
3. The full schedule is **36 validation-only search runs** (E1–E6 × 6 candidates: encoder learning rate 2e-5 / 3e-5 / 5e-5 × weighted / unweighted BCE, seed 42) followed by **36 final runs** (12 configurations — E1–E6, A1–A5, S1; A0 = E3 and A6 = E6 are reused — × 3 seeds). Each run trains for at most 10 epochs with early stopping (patience 3), layer-wise learning-rate decay and weight averaging (EMA). Plan for many GPU hours, typically spread over two or more Kaggle sessions (§5); the exact time depends on the GPU and was not measured for this delivery. To shorten it, reduce `SEARCH_SPACE` (for example a single learning rate) before starting — the same grid must then apply to every experiment, which the notebook enforces.
4. Training cells print **validation** numbers only. Test metrics are computed once per frozen run, saved, and first shown in Section 21.

### How the hyperparameter search works

* For each of E1–E6, every candidate is trained once (seed 42). The candidate with the highest **validation** macro-F1 is frozen in `configs/selected_hyperparameters.json` before any final run of that experiment; the test partition is never loaded during the search.
* Baselines and SACR-BN models get the identical grid. A1–A5 and S1 reuse E6's selection (S1 with the other BCE variant), so the ablations stay controlled.
* Results: `metrics/hyperparameter_search_validation_results.csv`, Section 21, and `paper_tables/table_VII_hyperparameter_search` (report it in the paper as the tuning protocol).
* These steps usually move scores by a few points at most. They cannot guarantee any particular number: the labels were assigned on the full meme (image + text), some identical captions carry conflicting labels, and `violent` is rare. Do not choose settings by looking at test scores — that would invalidate the results.

### Running a subset (no code changes)

In Section 3:

```python
EXPERIMENTS_TO_RUN = ["E1", "E2", "E3", "E4", "E5", "E6"]   # session 1: main comparison
SEEDS_TO_RUN = None                                          # or [42] for one seed at a time
```

then in a later session `EXPERIMENTS_TO_RUN = ["A1", "A2", "A3", "A4", "A5", "S1"]`. `RUN_ABLATIONS` / `RUN_SUPPLEMENTARY_LOSS_STUDY` switch those groups off when `EXPERIMENTS_TO_RUN = None`. The analysis sections always use **all completed runs** found in the output folder and mark anything missing as `incomplete`.

## 5. Resume in a new Kaggle session

`/kaggle/working` is wiped when a session ends, so results carry over through the saved output of a notebook version:

1. Finish (or interrupt) a run with **Save Version** so that `/kaggle/working/SACR_BN` is stored as that version's output.
2. In the next session, **Add Input → Notebook Output Files** and select that notebook version (it appears under `/kaggle/input/<name>/`).
3. In Section 3 set `RESUME_FROM = "/kaggle/input/<name>/SACR_BN"` (use the actual path shown in the input panel).
4. Run all cells. The notebook copies the previous files into `/kaggle/working/SACR_BN` (never overwriting files already present), reloads the **persisted split** (it is never regenerated), verifies each run's configuration fingerprint and skips completed runs. Interrupted or failed runs restart from epoch 0.

If you change any hyperparameter, the fingerprints of completed runs no longer match and the notebook **stops** instead of overwriting them. Outputs of the earlier pipeline version (`sacr-bn-1.0`, without the search) cannot be resumed by this version: start it in a fresh output folder (the split is identical, so results remain comparable). Either restore the settings, start a new `OUTPUT_ROOT`, or set `ALLOW_RERUN_ON_CONFIG_MISMATCH = True` (the old run is archived under `logs/runs/_archived/`, not deleted).

## 6. Where the results are

```
/kaggle/working/SACR_BN/
├── experiment_summary.csv / .json   one row per experiment × seed: status, fingerprint, key metrics, file paths
├── README_results.md                factual summary generated from the completed runs
├── data_audit/       data-quality report, duplicate/pHash groups, EDA tables, tokenizer statistics
├── splits/           dataset_split_manifest.csv, train/val/test_indices.csv, split_statistics.csv, split_integrity_report.json
├── configs/          global_config.json, experiment_registry.csv, selected_hyperparameters.json, hyperparameter_search_results.csv,
│                     category_mapping.json, per-run thresholds, pos-weights
├── logs/             runs/<run>/run_manifest.json + history.csv (search runs: <exp>_search_<tag>_seed42), run_status.csv,
│                     integrity_checklist.csv, sacr_bn.log
├── predictions/      <run>_val.csv and <run>_test.csv (per-meme probabilities, predictions, gate/relation diagnostics)
├── metrics/          <run>_metrics.json, aggregated tables, subgroup / violence / category analyses
├── figures/          fig00–fig23 as 300-DPI PNG + vector PDF, figure_index.csv
├── ablations/        ablation_results.csv
├── explainability/   Integrated-Gradients CSV/JSON/HTML, relation-attention and gate summaries
├── error_analysis/   false positives/negatives, E3-vs-E6 and seed disagreements, sarcasm-hate and violence cases
├── statistics/       seed summaries, paired cluster-bootstrap confidence intervals
├── paper_tables/     Tables I–VII as CSV + LaTeX (booktabs); VII = validation-only hyperparameter search
├── environment/      environment.json, installed_packages.txt
└── checkpoints/      selected model weights (E3 and E6 at the reference seed by default)
```

## 7. Exporting tables and figures

* `paper_tables/*.tex` are IEEE-ready `table` / `table*` environments. Add `\usepackage{booktabs,graphicx,amssymb}` to the preamble.
* `figures/*.pdf` are vector figures with embedded TrueType fonts (use them in LaTeX); `*.png` are 300 DPI.
* `explainability/integrated_gradients_examples.html` shows the token attributions with correctly shaped Bangla text (matplotlib cannot shape Bengali conjuncts; open the HTML in a browser for the paper version of that figure).
* Section 29 writes `/kaggle/working/SACR_BN_results.zip` (checkpoints excluded unless `ZIP_INCLUDE_CHECKPOINTS = True`). Download it from the output panel, or keep the version output.

## 8. Offline sessions (Internet off)

* **Models:** download the three official model folders (config, tokenizer files and weights) elsewhere, upload each as a Kaggle dataset and set, for example, `MODEL_LOCAL_PATHS = {"banglabert": "/kaggle/input/banglabert/banglabert", ...}`. The notebook checks the model family and size and refuses anything that is not the official architecture.
* **Packages:** attach a dataset with wheels for missing packages and set `OFFLINE_WHEEL_DIR` (Section 2). For the normalizer, build a wheel from `https://github.com/csebuetnlp/normalizer` at commit `d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9` (plus `emoji==1.4.2`, `ftfy==6.0.3`, `regex`) and set `NORMALIZER_WHEEL`. Without the official normalizer, BanglaBERT experiments are refused (E1, E2, E4, E5 can still run).
* Captum is optional: without it, Section 25 uses its in-notebook Integrated-Gradients implementation and says so.

## 9. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Could not load 'csebuetnlp/banglabert' …` | Internet is off or the Hub is unreachable. Turn Internet on, or use `MODEL_LOCAL_PATHS`. The notebook never substitutes another model. |
| `… stores PyTorch .bin weights … torch.load …` | Recent Transformers only load `.bin` checkpoints with PyTorch ≥ 2.6. Choose a newer Kaggle environment image (Settings → Environment) or attach a safetensors copy of the official weights. Do not hand-upgrade CUDA wheels. |
| `a different package named 'normalizer' is installed` | Run `!pip uninstall -y normalizer` in a cell, then re-run Section 2 (it installs the official csebuetnlp package). |
| `pip` reports `ResolutionImpossible` for Captum | Installs are constrained so they cannot replace torch, NumPy, pandas, SciPy, scikit-learn, matplotlib, Transformers or tokenizers. If no compatible Captum exists, the notebook continues and uses its in-notebook Integrated-Gradients implementation. |
| The normalizer install changes `emoji`/`ftfy` versions | Expected: the official normalizer pins `emoji==1.4.2` and `ftfy==6.0.3`. Restart the kernel if those packages were already imported, then Run All. |
| `CUDA is visible … but a kernel failed` | The PyTorch build does not support the GPU (typically an old P100). Use **GPU T4 x2**. |
| `failed_oom` in the run table | Set `GRADIENT_CHECKPOINTING = True` (same optimization, not part of the fingerprint) and re-run; completed runs are skipped. Alternatively use `BATCH_SIZE = 4`, `GRADIENT_ACCUMULATION_STEPS = 4` (same effective batch) **for all runs** in a fresh `OUTPUT_ROOT`. |
| `Run … was already completed with a different configuration` | See §5. Settings changed after some runs finished; keep comparisons consistent. |
| Disk quota warnings | Keep `CHECKPOINT_POLICY = "reference_primary"` (about 1 GB; or `"none"`); predictions and metrics are always kept. `"all"` stores 36 FP32 checkpoints, roughly 18 GB, which is close to Kaggle's `/kaggle/working` limit. |
| Non-finite loss | Set `MIXED_PRECISION = "off"` to rule out FP16 overflow; the run is recorded as failed, never silently skipped. |
| Section 30 shows `INCOMPLETE` | Some planned experiment × seed runs are missing; finish them (§4–5) before writing up results. |
| Bangla tick labels show boxes | No Bengali font was found and the Noto download was blocked; the figure falls back to token indices, the CSV/HTML keep the real tokens. |

## 10. Working on the notebook in this repository

The notebook is **generated**: edit the sources in `.build/sacr_bn/*.py` and rebuild.

```bash
python3 .build/build_sacr_bn_notebook.py
```

```bash
python3 .build/test_sacr_bn_models.py
```

```bash
python3 .build/test_sacr_bn_notebook.py
```

The two test scripts use tiny random local encoders of the same model families (no downloads) and are software checks only.

## 11. What was validated before delivery, and what only Kaggle can confirm

Validated in a CPU-only cloud container (no GPU, no access to the Hugging Face Hub) with the real CSV and **tiny randomly initialised local encoders** of the three model families (software checks only, outputs stamped `SOFTWARE_TEST_ONLY`):

| Environment | Unit tests (`test_sacr_bn_models.py`) | End-to-end notebook (`test_sacr_bn_notebook.py`) |
|---|---|---|
| Python 3.13, PyTorch 2.9.1, Transformers 4.57.6, pandas 2.3.3, NumPy 2.5, scikit-learn 1.9.1, Captum 0.9.0 | 76/76 passed | 7/7 scenarios passed |
| Python 3.13, PyTorch 2.9.1, Transformers 5.22.1, pandas 3.0.5, NumPy 2.5, scikit-learn 1.9.1, Captum 0.9.0 | 76/76 passed | 7/7 scenarios passed |
| Python 3.11, PyTorch 2.9.1, Transformers 4.44.2, pandas 2.0.3, NumPy 1.26.4, scikit-learn 1.2.2, Captum 0.7.0 | 76/76 passed | 7/7 scenarios passed |

The end-to-end scenarios execute every code cell: (1) smoke mode with the validation-only search for E1–E6 (selections frozen before any final run, no test outputs from search runs), all 12 configurations, all figures and paper tables, ZIP export and a clean integrity checklist; (2) resume, where completed runs and frozen selections are verified and reused without searching again; (3) full mode with search, 2 seeds × 2 epochs for all experiments, seed aggregation and bootstrap intervals; (4) refusal to reuse runs or selections after a hyperparameter change; (5) rejection of an unknown annotation value; (6) a partial schedule (only E1) where every analysis section still runs and reports `incomplete`; (7) the search switched off. Unit tests additionally check layer-wise learning-rate decay, the weight EMA and hyperparameter inheritance. Reports: `.build/sacr_bn/test_reports/`.

**Not executed locally (first confirmed by your Kaggle smoke run):** downloading and loading the three official checkpoints and tokenizers, the official normalizer on Kaggle, CUDA execution with FP16/BF16 autocast and loss scaling (mixed-precision dtype handling was only emulated with CPU bfloat16), GPU memory and runtime, Captum on GPU and the Noto Sans Bengali download. No research metric has been produced; all SACR-BN results will come from your runs.
