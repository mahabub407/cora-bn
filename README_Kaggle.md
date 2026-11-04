# CORA-BN Kaggle notebook

Open `CORA_BN_Complete_Research_Kaggle.ipynb`. The notebook is self-contained; no local builder or Python fragment is required on Kaggle. It implements the requested three pretrained encoders, four primary configurations, review-gated auxiliary data, shared training engine and research exports. No pretrained performance results are included.

## Run on Kaggle

See the [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) for the current interface.

1. Create a Kaggle dataset containing `Thesis Final Dataset-EXL.xlsx`, preserving worksheet `gsheet` and its original columns.
2. Create or open a Kaggle notebook, use **Import Notebook** to upload the `.ipynb`, and attach the dataset through the notebook's input controls.
3. In notebook/session settings, enable an available GPU and Internet. Interface labels may differ by Kaggle version. The code detects the actual accelerator and available memory.
4. Edit the central `CONFIG` cell and run all cells in order. Start with `run_mode="smoke"`.
5. For actual experiments, switch to `standard` or `paper`, restart the kernel and Run All. Retain the fixed split and complete the configured validation protocol before interpreting test results.

The notebook automatically finds the exact filename beneath `/kaggle/input`. If multiple differing copies are present, set `dataset_path` explicitly. Locally, the notebook also searches the current directory recursively: in this repository the workbook lives at `data/Thesis Final Dataset-EXL.xlsx` and is found automatically when you run from the repository root. Otherwise set the full path in `dataset_path`.

## Modes and budgets

| Mode | Work performed |
|---|---|
| `smoke` | Architecture assertions plus one short epoch for the four real pretrained configurations and optional option-only probe; 24 train/12 validation/12 test rows by default; separate smoke output folder. |
| `standard` | All four primary configurations at seed 42, up to five epochs, validation early stopping, option-only probe, all24 permutation evaluation and exports. |
| `paper` | Primary configurations at seeds 42, 123, 2027; controlled A0–A4 ablations at seed 42; optional probes, robustness and statistical summaries. |

Smoke metrics must not be used in the paper. The locally delivered validation used explicitly test-only tiny random encoders to exercise code, not downloaded pretrained models. Notebook smoke mode uses the actual requested models by default.

Optional controls include `run_ablations`, `run_option_only`, `run_permutations`, `run_semantic_counterfactual_training`, `rationale_mode`, `run_hyperparameter_search`, `search_budget`, `permutation_limit`, and `zip_include_checkpoints`. A `None` ablation setting enables it in paper mode. All24 permutation testing is the default; a smaller limit is recorded as incomplete order coverage.

Hyperparameter search is off by default. When enabled, it uses 1–6 predefined candidates with equal baseline budgets, selects by validation accuracy and breaks ties with validation cross-entropy. CORA candidates also vary attention dropout, margin, loss weights and rationale temperature. Ablations use a common fixed budget independent of tuning. A0/A4 are retrained if tuned primary settings differ from that budget. Seed 42 is used for inference and controlled disagreement analyses, never the best test-performing seed.

## Dependencies, offline use and hardware

The setup cell installs only missing or incompatible Python packages. It does not replace Kaggle's PyTorch/CUDA installation. Use Python 3.10+ and a compatible PyTorch image. PyTorch 2.6+ is recommended for the official BanglaBERT binary weights with recent Transformers. A compatible locally converted safetensors copy can also be attached. The notebook supports the Transformers 4.x APIs listed in `requirements.txt`; exact installed versions and resolved model source revisions are saved.

For offline execution, attach:

- Complete folders for **exactly** `csebuetnlp/banglabert`, `google-bert/bert-base-multilingual-cased`, and `distilbert/distilbert-base-multilingual-cased`, including tokenizer, configuration and weights. Set `model_paths` using keys `banglabert`, `mbert`, `distilbert` and set `offline=True`.
- Missing dependency wheels built/downloaded for Kaggle's Linux architecture and Python version. Set `wheel_dir`.
- A wheel built from the official normalizer source commit `d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9` and its dependencies, including its specified `emoji` and `ftfy` versions. Set `normalizer_wheel` to that file. A generic unrelated PyPI package is not a replacement.

You can prepare a wheelhouse online with `python -m pip wheel -r requirements.txt --wheel-dir wheelhouse` in an environment matching Kaggle. Do not use macOS binary wheels on Kaggle. If setup changes an already imported package, restart the kernel and run from the top. Checkpoint-loading failures remain explicit; no alternate model is silently substituted.

A single P100/T4-class GPU is the intended target. On a 16 GB card the requested 4-question microbatch (16 question-option sequences) runs without gradient checkpointing. Memory detection reduces the microbatch, increases accumulation to keep the same effective batch, and enables gradient checkpointing only when less than 8 GiB is free. Inputs always use dynamic padding. Mixed precision uses float16 with gradient scaling on P100/T4 (compute capability < 8) and bfloat16 only on Ampere or newer GPUs; the chosen precision is recorded per run. The setup cell runs a small CUDA kernel and stops with a clear message if the installed PyTorch build does not support the assigned GPU (some recent builds drop P100 kernels); switch the accelerator to T4 in that case. OOM retries preserve selected configurations and restart from saved epoch state. Full-size GPU/AMP and OOM behavior were not locally tested. Model training is sequential; paper mode may require multiple Kaggle sessions. Inference timing includes tokenization and loading batches, excludes warm-up/model loading, uses FP32 and records the actual batch size; compare runs under equal conditions.

## Dataset and label integrity

The inspected sheet contains 1,003 rows, 993 unique raw questions and 336 unique explanations. Category counts match the supplied specification. The default grouping/splitting produced 703/150/150 rows in train/validation/test, 896 question groups and no detected group overlap. The split is fixed across models and training seeds.

There are 11 questions with repeated correct-answer choices and 13 rows in duplicate-question groups whose correct answer texts differ. Generic/repeated explanations are common. These are manual-review flags, not automatic factual judgments. Labels remain unchanged. Two of the repeated-correct-text questions fall in the test split (Excel rows 541 and 707). Their identical candidates receive tied scores, so positional accuracy on them depends on argmax tie-breaking. The notebook therefore also reports `answer_text_accuracy`, and it computes permutation robustness and hard-negative margins with option text as the answer identity. Structurally invalid rows, if introduced in another workbook, are quarantined explicitly. Never fix test labels based on model output. Character similarity does not guarantee detection of all semantic duplicates.

## Human-reviewed annotations

Run preparation cells to create CSV templates under `reviews/`. Keep `original_row_id` unchanged. To approve a record, a human reviewer must fill both `reviewer_decision` and `approval_status` with `approved`. Leave unreviewed rows pending.

- **Rationales:** The template contains training IDs only. Fill `approved_explanation`, reviewer fields and notes. Set `rationale_review_csv` and `rationale_mode="verified"`. No validation/test rationale may become training supervision. With no approvals, the rationale loss is inactive and the verified study is unavailable. Default `exploratory` uses explicitly unverified filtered explanations; 299 training rows passed the current workbook's fixed filters.
- **Semantic modifications:** Fill `revised_question`, all four `revised_option_A`–`D` values, `revised_correct_option`, `modification_type` and review fields. Set `counterfactual_review_csv`. Revisions inherit the source split. Enable `run_semantic_counterfactual_training` for a separately labelled CORA augmentation experiment; primary comparisons retain their original examples.
- **Hard distractors:** Fill the analogous hard-distractor template and set `hard_distractor_review_csv`. Approved test-source revisions are matched to the original test questions for evaluation.

Unknown IDs, invalid labels, repeated revised choices and detected cross-split revision overlaps are rejected. Template split fields cannot redirect test examples into training. Option reordering is not a semantic counterfactual. Automated filtering is not human verification.

## Outputs and paper use

Standard/paper outputs go to `/kaggle/working/CORA_BN_Results/`. Smoke outputs go to its `smoke/` subfolder. The final cell creates `CORA_BN_Results.zip` (or an explicitly named smoke ZIP). Download it from Kaggle's output/files view or save a notebook version that preserves output artifacts.

The result directory includes the quality report, split manifests/CSVs, review templates, best checkpoints, histories, per-seed and category metrics, actual ablation/robustness tables, shortcut diagnostics, detailed predictions, disagreement/error files, 300-DPI PNG/vector PDF figures, `research_summary.md`, and `experiment_manifest.json`. Required tables are generated when their experiments actually complete; disabled ablations do not receive empty fake results. Use `booktabs` and `graphicx` in the IEEE LaTeX document. Actual best values, including ties, are bolded after calculation.

Inspect failed or partial experiments before using any result. A single seed has no sample standard deviation. Paired bootstrap intervals resample question groups and are distinct from variation across training seeds. Both ordinary shared scorers and CORA attention can be permutation-equivariant; do not present invariance as a unique advantage. No paper finding is predetermined.

## Continue interrupted experiments

Keep `save_checkpoints=True`. Completed runs save portable selected weights, tokenizer and encoder configuration. Incomplete runs save epoch state containing optimizer, scheduler, scaler and RNG state. Preserve the `checkpoints/` tree by saving the Kaggle output version, downloading it separately, or setting `zip_include_checkpoints=True`. The default lightweight ZIP excludes it.

Attach the extracted previous result directory to a new session, set `resume_from` to its root, retain identical data and configuration, and Run All. Completed experiment fingerprints are checked before reuse; unfinished experiments resume at an epoch boundary. A partially executed epoch is replayed. Source paths/settings must match fingerprints; use a fresh `output_root` for a changed protocol. `resume_completed=False` or `resume_training=False` prevents accidental reuse and requires a fresh output directory when matching old artifacts exist.

Setting `save_checkpoints=False` removes selected weights after evaluation and inference demonstration. Further `predict_mcq` calls or continuation then require retaining/retraining those checkpoints. Checkpoints can consume several GB, especially during search. Training failures are retained in the manifest even when `continue_on_error=True` permits other configurations to proceed.

## Validation delivered with this notebook

Read `VALIDATION_REPORT.md` for completed local checks, exact environment and limitations. Full pretrained Kaggle training, GPU mixed precision and human annotation remain pending. The notebook contains executable code for these stages and records what actually completes.
