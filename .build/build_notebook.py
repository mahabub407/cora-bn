"""Assemble the self-contained notebook; this builder is not needed on Kaggle."""
from pathlib import Path
import ast
import json
import re
import nbformat

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".build"
cells = []
section_number = 0

def markdown(title, text):
    global section_number
    section_number += 1
    cells.append(nbformat.v4.new_markdown_cell(f"## {section_number}. {title}\n\n{text.strip()}"))

markdown("Research introduction", r"""
# CORA-BN: Counterfactual Option-Robust and Rationale-Aware Learning for Bangla Commonsense Question Answering

**XCommonsense-BN • reproducible research notebook for ECCE 2027**

This notebook implements a complete experiment, from the original Excel workbook to validation-selected checkpoints, held-out predictions and paper exports. Run cells in order. **The supplied notebook contains no pretrained performance results.** Only executing experiments produces those results.

| Configuration | Pretrained encoder | Candidate scoring |
|---|---|---|
| E1 BanglaBERT | `csebuetnlp/banglabert` | Shared masked mean pooling and linear head |
| E2 mBERT | `google-bert/bert-base-multilingual-cased` | Same baseline head |
| E3 Multilingual DistilBERT | `distilbert/distilbert-base-multilingual-cased` | Same baseline head |
| E4 CORA-BN | BanglaBERT | Option-set attention, ranking loss, optional rationale alignment |

Only three distinct pretrained backbones are used. CORA-BN is a hypothesis to test; no outcome is assumed. Answer positions A–D are not semantic classes. Accuracy and macro-category accuracy are primary; position F1 is diagnostic.

The data pipeline uses text-only exact/near-duplicate grouping and category-aware splitting. All model selection uses validation data. Explanations enter eligible training losses only. Option-order transformations are separate from human-approved semantic modifications. Unavailable verified annotations remain explicitly unavailable.
""")

NOTES = {
    "Central configuration": """Phase A: preparation. Set `run_mode` to `smoke`, `standard`, or `paper` before running. Defaults reproduce the requested initial settings. Smoke uses small subsets of the same split and writes under a separate `smoke/` directory. Standard trains the four primary configurations and the option-only probe once. Paper adds three primary seeds and controlled ablations. Optional validation search uses equal candidate counts for the baseline families.

For Kaggle, attach the Excel input, enable GPU and Internet, then Run All. Offline use requires model folders and Linux/Python-compatible dependency wheels. `model_paths` must point to the specified official models; there is no substitute checkpoint. Keep `save_checkpoints=True` for continuation and `predict_mcq`.""",
    "Environment setup and version compatibility": """Setup checks package versions before installing missing or incompatible dependencies. It preserves the existing PyTorch/CUDA installation. The official BanglaBERT normalizer is installed from its source repository at a fixed commit. Exact installed versions, source provenance and hardware are saved. If packages already imported into an interactive kernel are replaced, restart the kernel before a clean Run All.

The baseline source checkpoint can use PyTorch binary weights; use PyTorch 2.6 or newer with recent Transformers, or a locally attached equivalent safetensors copy. Select a compatible GPU image if setup reports an unsupported version. GPU quota and availability depend on the Kaggle account.""",
    "Import prior artifacts for continuation": """Attach an extracted previous result directory and set `resume_from` to its root. Selected model weights, tokenizers, encoder configurations and incomplete epoch states are copied before training. Fingerprints reject mismatched data or hyperparameters. Interrupted epochs restart from the latest completed epoch. Changing experiment settings requires a fresh `output_root`. A metrics-only ZIP cannot resume training.""",
    "Dataset import and verified schema": """The actual supplied workbook was inspected: `gsheet` has 1,003 examples, the eight requested columns, 993 unique raw questions and 336 unique raw explanations. Category counts are Causal 285, Physical 262, Intentional 234, Temporal 126, Social 96. No null cells or identical full rows were found. The code checks these claims again on every execution and reports discrepancies.

`original_row_id` encodes the source Excel row; a dataset SHA-256 identifies the exact workbook. Multiple differing files require explicit `dataset_path` selection.""",
    "Integrity checks and conservative preprocessing": """Source labels are preserved. Structurally unusable rows are quarantined with recorded reasons; review flags alone do not exclude data. The supplied file contains 11 MCQs repeating the correct answer text in multiple positions, so position-level scoring can be ambiguous. Duplicate questions with differing answer sets and correct texts are flagged for review. Heuristics cannot establish factual correctness or resolve contradictory annotations.

General preprocessing uses NFC, conservative control-character handling and whitespace cleanup. BanglaBERT additionally uses the official `normalize` function during training and inference. Numbers, meaningful punctuation and Bengali joiners are preserved by the general cleaner; no stopword removal or stemming is used.""",
    "Exploratory analysis using observed data only": """Raw descriptive summaries are not model results. Frequency plots use English pattern IDs linked to CSV tables that retain the original Bangla text, avoiding missing-glyph figures. Quality flags, answer/distractor frequencies and explanation repetition remain available for manual review.""",
    "Exact and near-duplicate grouping followed by category-aware splitting": """Character 3–5-gram TF-IDF cosine similarity with the prespecified threshold 0.88 links near-duplicates. Exact normalized matches are also linked. Connected components stay together. A deterministic category/size objective assigns whole groups to 70/15/15 splits. This text-only preprocessing sees all questions to prevent leakage; it never fits a predictive model or tunes a threshold on test performance.

With the supplied workbook and seed 42, local execution produced 703 train / 150 validation / 150 test rows, 896 groups, and a largest group of four. Tests verify zero shared IDs, normalized questions, groups, or detected similarity edges across splits. This protects against the defined lexical duplicate rule; it cannot guarantee detection of every semantic paraphrase. Freeze the manifest before model experiments.""",
    "Human review inputs and training-only rationale eligibility": """Review templates are editable annotation requests, not validated examples. Verified rationales require approved training IDs, an approved replacement explanation, and both decision and status set to `approved`. Exploratory rationales use fixed short/generic/copy heuristics and training-only repetition counts. The supplied split yields 299 eligible exploratory training rationales.

Semantic and hard-distractor revisions inherit their original source split regardless of a CSV split field. Cross-split exact/near matches are rejected. Only rows approved in both review fields are loaded. Without approvals, all primary experiments still run and reviewed benchmarks report unavailable. Semantic augmentation runs separately as `cora_bn_semantic` so the primary and ablation comparisons retain the same original training examples.""",
    "Tokenizers, native paired inputs, and dynamic padding": """Phase B/C: reusable models. Each example creates four native tokenizer `(question, option)` pairs. Dynamic padding yields `[batch, 4, length]`; the collator also remaps labels after optional shuffling. Token-type IDs are forwarded only when the encoder supports them. The option-only diagnostic tokenizes answers alone.""",
    "Shared masked mean pooling and standard MCQ baseline": r"""For each option, the shared encoder produces token representations and the attention mask defines the mean pool. A shared dropout/linear scorer produces four logits. `AutoModel` loads the encoder, including ELECTRA for BanglaBERT; no replaced-token detector head or assumed `pooler_output` is used.

$$h_i=\frac{\sum_t m_t H_{it}}{\sum_t m_t},\quad s_i=w^\top h_i+b,\quad L_{QA}=\operatorname{CE}(s,y).$$

E1, E2 and E3 share this implementation and training engine. Their pretrained backbones and native tokenizers are the only architecture-specific differences.""",
    "CORA-BN option-set attention, hard negatives, and rationale alignment": r"""Four pooled candidate vectors attend to one another through `MultiheadAttention(batch_first=True)`, a residual connection, layer normalization and a feed-forward block. No candidate-position embeddings are added. The correct candidate is excluded from hardest-negative selection.

$$L_{hard}=\max(0,m-s_y+\max_{j\ne y}s_j),\qquad L=L_{QA}+\alpha L_{hard}+\beta L_{rationale}.$$

Eligible explanations use the same encoder and a temperature-scaled cosine classification loss over candidates. Masking applies only to the auxiliary objective. Ineligible explanations do not contribute gradients. All four architectures should be permutation-equivariant in evaluation mode; this is tested, not claimed as a unique CORA-BN advantage.""",
    "Inference without rationale inputs and consistent inference timing": """Evaluation disables dropout and gradients and never encodes explanation text. Timings include tokenization, data loading and forward inference with the same requested evaluation batch and FP32 computation; warm-up is excluded in the evaluation wrapper. Actual batch size is recorded after any OOM fallback. Compare timing only when effective conditions match.""",
    "Checkpoint portability and exact experiment identity": """Selected weights, tokenizer, encoder configuration, preprocessing length, component flags, hyperparameters, seed, source revision and split identity are saved together. Reload constructs the encoder from its saved configuration and restores the custom head. Epoch states include optimizer, scheduler, scaler and RNG state. Resume only your own trusted artifacts. Memory settings cap microbatches and enable gradient checkpointing while preserving the intended accumulation budget.""",
    "Reusable training engine with validation selection and interruption recovery": """AdamW, linear warm-up/decay, CUDA mixed precision where supported, gradient clipping and weighted accumulation are shared across configurations. A final partial accumulation window is normalized by its actual example count. Rationale gradients are normalized by eligible examples. Validation accuracy selects the best epoch; validation QA loss breaks ties. Models train sequentially and release GPU state before the next load.""",
    "Offline architecture and loss tests using tiny random selected-family encoders": """These tests use small random ELECTRA, BERT and DistilBERT configurations to validate software behavior without downloading pretrained weights. They test input/output shapes, masks, cross-entropy, ranking gradients, rationale eligibility, permutation remapping/equivariance and save/reload equality. They are never included in research performance tables. The later smoke training mode still loads the three specified pretrained backbones.""",
    "Locked-test evaluation and prediction records": """Phase D: define evaluation helpers before executing experiments. Metrics include MCQ accuracy, five-category macro accuracy, QA cross-entropy, position precision/recall/F1, parameter count, timing and memory. Prediction exports retain source IDs, category, question, options, labels, all probabilities and hardest-negative margins. No function below selects a model using test results.""",
    "Option-permutation robustness": """All 24 orders are evaluated by default. Labels and predicted answer identities are mapped correctly between canonical and permuted positions. Reports include mean/worst-order accuracy, consistency, all-orders-correct rate and maximum canonical logit change. A configured partial set is explicitly labelled as such. Tied candidate scores may change argmax identity even when logits are equivariant.

Answer identity is the option *text*. The workbook has MCQs whose correct answer text is repeated in a second position; both positions receive identical inputs and tied scores, so position-based identity would measure argmax tie-breaking rather than order sensitivity. Those identical texts share one identity here, and hard-negative margins use the best-scoring option with *different* text. `answer_text_accuracy` is reported beside positional accuracy. Labels are never changed.""",
    "Human-reviewed semantic modifications and hard distractors": """Level 1 uses original held-out distractors and reports margins and confident errors. Level 2 uses approved revised examples matched to original test sources. Multiple revisions are also averaged within each source to avoid overweighting heavily edited questions. Missing reviewed examples produce explicit unavailable status, never invented benchmark values.""",
    "Shortcut diagnostics using training statistics only": """Majority-position predictions use training labels, the random-choice reference is analytically 25%, and empirical random predictions use a fixed seed. Common/rare/unseen answer buckets use a threshold derived only from training answer frequencies. The option-only learned probe reuses BanglaBERT and the baseline head.""",
    "Error analysis and model disagreement": """At a common predefined seed, exports identify agreement, shared errors, multilingual/BanglaBERT differences and CORA-BN fixes/regressions. Correctness means agreement with supplied labels. It does not certify that an answer or explanation is logically valid.""",
    "Paired, question-group bootstrap uncertainty": """The same sampled question groups are used for both models in each bootstrap replicate. Per-seed intervals describe held-out question sampling conditional on fitted weights. A separate matched-seed mean interval averages seed differences first. Seed standard deviations use `ddof=1` and remain unavailable with one completed seed. The three pairwise comparisons are exploratory and unadjusted for multiplicity.""",
    "CSV and IEEE-compatible LaTeX tables": """Tables contain computed results only. Observed best metric values are bolded after calculation, including ties. LaTeX uses `booktabs` and `graphicx`; add those packages to the IEEE document. Blank/unrun optional studies are represented by statuses rather than fake metric files.""",
    "Publication figures from measured results": """Plots use consistent academic styling and save 300-DPI PNG plus vector PDF. Training, validation, auxiliary losses, performance, categories, ablations, robustness, margins, model size, runtime, confusion matrices and error categories are drawn only from completed runs. Original Bangla examples remain in data exports.""",
    "Consolidated research outputs and factual summary": """The exporter computes seed summaries, comparisons, diagnostics and a factual `research_summary.md`. The manifest retains failed experiments and distinguishes incomplete studies. Expected filenames live under the dataset, metrics, training_logs, error_analysis, paper_tables, reviews and figures directories.""",
    "Experiment definitions and comparable training budgets": """Phase D execution. Four primary specifications use the common split and shared optimizer settings. Paper mode runs seeds 42, 123 and 2027. Optional ablations use a fixed common budget and seed. A0/A4 reuse a primary checkpoint only when its settings match that controlled budget; otherwise they train fresh. Option shuffling defaults off because both baseline scoring and CORA-BN are already order-equivariant; the same optional flag applies across configurations.""",
    "Architecture, masking, gradient and permutation checks": """Execute the software tests now. A passing report is written only after assertions finish successfully. CPU success does not establish Kaggle CUDA, mixed-precision or full-size memory behavior; the same tests run again on the active Kaggle device.""",
    "Validation-only search, sequential baseline and CORA-BN training": """This is the training execution cell for E1 BanglaBERT, E2 mBERT, E3 multilingual DistilBERT and E4 CORA-BN. Default standard mode performs one candidate per model. Enable search for up to six prespecified LR/dropout candidates with equal baseline budgets. CORA candidates additionally vary the named component settings. There is no excessive default Cartesian search. Selection completes for every requested primary run before test access.""",
    "Controlled ablations and shortcut probe": """A1 uses option attention; A2 adds hard-negative ranking; A3 adds rationale alignment; A4 includes all components; A0 is the standard encoder/head. Each new run initializes from the original pretrained checkpoint. Exploratory/verified rationale status is explicit. An absent or fully filtered rationale set yields a zero auxiliary loss and must be interpreted accordingly. The option-only probe uses the selected BanglaBERT learning settings and training budget.""",
    "Freeze selected configurations before accessing test predictions": """The selected configuration manifest and hash are saved before held-out inference. No later result changes hyperparameters, epochs, seed choice or checkpoints. Use a fresh output directory for a changed protocol, and report any exploratory changes transparently.""",
    "Locked-test evaluation, option permutations and human-reviewed benchmarks": """Evaluate each frozen checkpoint sequentially. Every failure is retained in `experiment_manifest.json`. All original test examples are shared across configurations; smoke uses a fixed smaller subset with all five reasoning categories. Optional reviewed evaluations remain associated with their source split.""",
    "Paper tables, figures, error analysis and statistical summaries": """Produce the actual CSV/LaTeX tables, figures, training history, per-question predictions, disagreement analysis, seed statistics and bootstrap intervals. Standard mode deliberately does not create a fictional ablation table. Paper mode produces it from completed controlled runs.""",
    "Reusable inference from saved selected checkpoints": """`predict_mcq(question, options, model_name)` returns four probabilities and the predicted letter/text using the fixed seed's validation-selected checkpoint. It applies saved preprocessing and never accepts a rationale. The sample Bangla prompts below demonstrate usage only; their predictions are computed and not hardcoded.""",
    "Final artifact validation and ZIP export": """Check split isolation, expected nonempty outputs, vector/raster figure exports and LaTeX structure. `CORA_BN_Results.zip` excludes large checkpoints by default; set `zip_include_checkpoints=True` to include them. Save the Kaggle output version or download checkpoint folders separately for continuation. Smoke gets its own explicitly named archive. Optional failures and missing studies remain visible in the manifest.""",
}

for filename in ["preparation.py", "data_pipeline.py", "model_engine.py", "evaluation.py", "orchestration.py"]:
    source = (BUILD / filename).read_text(encoding="utf-8")
    chunks = re.split(r"^# %% (.+)\n", source, flags=re.M)
    assert not chunks[0].strip(), filename
    for raw_title, code in zip(chunks[1::2], chunks[2::2]):
        title = re.sub(r"^\d+(?:[–-]\d+)?\.\s*", "", raw_title)
        ast.parse(code)
        markdown(title, NOTES.get(title, "Execute the following complete implementation in notebook order."))
        cells.append(nbformat.v4.new_code_cell(code.strip() + "\n", metadata={"tags": [filename.removesuffix(".py")]}))

markdown("Local validation and scope", """The supplied workbook and lightweight software behavior were validated before delivery. See `VALIDATION_REPORT.md` for the exact local checks and test environment. The delivered notebook is unexecuted so local test-only weights cannot be mistaken for research results.

Full pretrained training, Kaggle CUDA/mixed-precision execution and GPU memory recovery remain to be run in Kaggle. Human-reviewed rationales and semantic/hard-distractor annotations have not been supplied. No accuracy claim about the proposed model is justified until those actual experiments finish.""")
markdown("Research interpretation checklist", """Before reporting results, inspect the manifest for failed or incomplete runs, verify all intended seeds share the same split and hyperparameters, distinguish exploratory from verified rationale evidence, and examine repeated-answer ambiguity. Report actual winners, including unexpected baseline wins. Separate seed variation from bootstrap intervals and option permutations from semantic modifications. Keep the test set locked after the initial protocol is fixed.""")
markdown("Primary implementation references", """- [BanglaBERT model card and required normalization](https://huggingface.co/csebuetnlp/banglabert)
- [Official BanglaBERT normalizer source](https://github.com/csebuetnlp/normalizer)
- [Multilingual BERT checkpoint](https://huggingface.co/google-bert/bert-base-multilingual-cased)
- [Multilingual DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-multilingual-cased)
- [Transformers AutoModel and AutoTokenizer documentation](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/auto)
- [PyTorch automatic mixed precision documentation](https://docs.pytorch.org/docs/stable/amp.html)

Capture model commit hashes and installed package versions from the run artifacts when preparing the paper's reproducibility appendix.""")

# Stable cell IDs keep rebuilds byte-identical when sources are unchanged.
for index, cell in enumerate(cells):
    cell["id"] = f"cora-{index:03d}"
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
    "cora_bn": {"self_contained": True, "pretrained_training_executed_locally": False,
                "distinct_pretrained_backbones": 3},
})
nbformat.validate(notebook)
path = ROOT / "CORA_BN_Complete_Research_Kaggle.ipynb"
nbformat.write(notebook, path)
readback = nbformat.read(path, as_version=4)
nbformat.validate(readback)
for i, cell in enumerate(readback.cells):
    if cell.cell_type == "code":
        ast.parse(cell.source, filename=f"cell_{i}")
report = {"nbformat": "passed", "python_ast": "passed", "numbered_sections": section_number,
          "cells": len(cells), "code_cells": sum(c.cell_type == "code" for c in cells),
          "notebook": str(path.relative_to(ROOT))}
(BUILD / "structure_validation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
