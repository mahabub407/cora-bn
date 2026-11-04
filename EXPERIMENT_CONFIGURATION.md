# SACR-BN — experiment configuration and protocol

*SACR-BN: Sarcasm-Aware Conditional Label-Relation Learning for Multi-Task Bangla Meme Text Classification* — ECCE 2027 (CUET), track Artificial Intelligence and Data Science (NLP).

This document fixes the protocol implemented in `SACR_BN_Complete_Kaggle_Experiment.ipynb` (pipeline version `sacr-bn-1.1`: adds a validation-only hyperparameter search, layer-wise learning-rate decay, weight averaging and a 10-epoch budget to version 1.0). All defaults live in the notebook's Section 3; the values below are those defaults. Dataset facts were measured on the supplied `bengali_meme_dataset.csv` (SHA-256 `aef7777908566cbefadf011260fcff619d92d5e5b3d5258b167d5aa0d69f4d66`). **No model results are reported here**: none have been produced yet.

## 1. Research question and hypothesis

Does a Bangla-focused pretrained encoder augmented with (i) sarcasm-conditioned adaptive gating and (ii) input-dependent label-relation attention improve joint classification of sarcasm, humour, vulgarity, violence and hate speech over conventional independent classification heads? This is a hypothesis to test; the analysis reports whatever ranking the held-out results show, including baselines or ablations beating the full model.

SACR-BN is a task-specific combination of mechanisms on top of existing pretrained encoders, not a new pretrained language model, and its individual ingredients relate to prior work on label-wise attention, gated fusion and label-correlation modelling.

## 2. Data

| Item | Value |
|---|---|
| Records / columns | 5,126 / 12 (`meme_id, phash, width, height, bengali_text, english_translation, category, sarcasm, funny, vulgar, violent, hate_speech`) |
| Model input | `bengali_text` only (OCR text). `english_translation`, `phash`, `meme_id`, `width`, `height` are never model features; the study is text-only (no images in the CSV). |
| Labels (fixed order) | `sarcasm, funny, vulgar, violent, hate_speech`; `Yes → 1`, `No → 0`; any other value stops the notebook. |
| Positives (prevalence) | sarcasm 3,999 (78.0%), funny 3,605 (70.3%), vulgar 1,172 (22.9%), violent 354 (6.9%), hate speech 2,003 (39.1%) |
| Label cardinality | 0: 97, 1: 798, 2: 2,660, 3: 1,280, 4: 280, 5: 11 memes (mean 2.17) |
| Auxiliary category (ids 0–8) | Neutral 2,166 · Gender 760 · Study 647 · Celebrity 530 · Political 307 · Geography 278 · Sports 186 · Religion 138 · National origin 114 (mapping saved to `configs/category_mapping.json`) |
| Script mix of captions | Bangla only 3,099 · Bangla + Latin 1,628 · Latin only 398 · neither 1 |

### Data-quality findings and treatments (Section 5)

| Finding | Records | Treatment |
|---|---|---|
| Placeholder caption `No Caption` / `No caption` | 7 | Excluded from modelling (`PLACEHOLDER_POLICY="exclude"`; a text-only model has no input). Kept in the audit and manifest; labels unchanged. |
| Invalid pHash (`9.88E+15`, Excel scientific-notation corruption; meme 8403) | 1 | Treated as missing for leakage grouping. |
| Repeated valid pHash | 28 pairs (56 records) | All 28 pairs carry *different* texts; 27 have different labels and 23 different categories, i.e. the same image template with different captions. Grouped into one partition as required; labels unchanged. |
| Exact duplicate texts | 11 groups, 26 records (incl. 6 `No Caption`) | Grouped; 3 groups have conflicting labels, kept as supplied. |
| Normalized duplicate texts (NFKC, case-fold, letters/marks/digits) | 30 groups, 65 records | Grouped; 12 groups have conflicting label vectors and 5 conflicting categories, kept as supplied and flagged for manual review. |
| Duplicate `meme_id` / empty text / missing category | 0 / 0 / 0 | — |
| Line breaks; invisible format characters | 3,310 rows; 30 rows (6 BOM, 18 ZWJ, 8 ZWNJ occurrences) | Line breaks → space; BOM removed; ZWJ/ZWNJ kept (meaningful in Bangla). |

Near-duplicate pHashes (Hamming distance ≤ 2) were inspected and are mostly unrelated memes, so only identical valid pHashes link records.

## 3. Preprocessing

Shared cleaner for all backbones: Unicode NFC; line breaks/tabs/control characters → space; removal of BOM, zero-width space, soft hyphen, word joiner and bidi controls; ZWJ/ZWNJ kept; whitespace collapsed. No lower-casing, stop-word removal, stemming, transliteration or punctuation stripping (emojis, digits, hashtags, `।` and code-mixed words are kept). BanglaBERT additionally receives the official csebuetnlp `normalize()` (default arguments) at training, evaluation and explanation time. No step learns statistics from any partition.

## 4. Split protocol

* One split, seed 42, target 70/15/15, persisted in `splits/` and reused by every model, seed, ablation and session (never regenerated when a manifest exists).
* **Leakage groups**: connected components of the graph whose edges join records with the same valid pHash or the same normalized text (placeholders never link). 5,062 groups among the 5,119 modelled records.
* **Group-aware approximate multi-label stratification** (not ordinary iterative stratification, which is not group-aware): each group's count vector = five label positives, four sarcasm × hate cells, nine category counts and size. Greedy placement (largest groups first, then rare-label content, then a seeded tie-break) into the partition that least increases
  $J=\sum_s\sum_f w_f (A_{s,f}-T_{s,f})^2/\max(T_{s,f},1)$ with weights 1.0 (labels), 0.5 (joint cells), 0.5 (categories), 3.0 (size), followed by deterministic single-group moves and pairwise swaps that strictly decrease $J$.
* **Achieved split** (this dataset): train 3,583 (69.99%), validation 768 (15.00%), test 768 (15.00%); maximum label-prevalence deviation from the overall rate 0.07 percentage points; positives (train/val/test): sarcasm 2,796/599/599, funny 2,519/540/540, vulgar 818/175/175, violent 248/53/53, hate speech 1,402/300/301.
* **Verified** on every run: no shared `row_uid`, `meme_id` or group across partitions, no normalized text and no valid pHash in two partitions, every label present in every partition.

## 5. Backbones (exactly three)

| Key | Checkpoint | Loaded as | Text input |
|---|---|---|---|
| `banglabert` | `csebuetnlp/banglabert` | `ElectraModel` via `AutoModel` (the replaced-token-detection head is discarded) | official normalizer output |
| `mbert` | `google-bert/bert-base-multilingual-cased` | `BertModel` | shared cleaned text |
| `distilbert` | `distilbert/distilbert-base-multilingual-cased` | `DistilBertModel` | shared cleaned text |

Each uses its own `AutoTokenizer`; hidden size is read from the configuration; `pooler_output` is never assumed. Model identity (family, hidden size, depth) is checked and a mismatch stops execution.

## 6. Architectures

Notation: $H\in\mathbb{R}^{B\times T\times d}$ final hidden states, $m$ attention mask, $K=5$ tasks, $s$ sarcasm index.

**Standard baseline (E1–E3, A0).** $h=\sum_t m_tH_t/\sum_t m_t$; logits $=W\,\mathrm{Dropout}(h)+b\in\mathbb{R}^{5}$.

**SACR-BN (E4–E6).**

* *B. Task-specific attention:* $\alpha_{k,t}=\operatorname{softmax}_t\!\big(q_k^{\top}\tanh(W_aH_t+b_a)/\sqrt{d_a}\big)$ over unmasked tokens, $z_k=\sum_t\alpha_{k,t}H_t$, $Z\in\mathbb{R}^{B\times5\times d}$ ($d_a=d$).
* *C. Sarcasm-aware adaptive gate:* $p_s=\sigma(w_p^{\top}\mathrm{Dropout}(z_s)+b_p)$ (preliminary classifier, supervised during training with weight $\lambda_p$; predicted probability only at inference). For $i\neq s$: $g_i=\sigma(W_g[z_i;z_s;p_s]+b_g)\in(0,1)^d$, $\tilde z_i=\mathrm{LN}(z_i+g_i\odot\mathrm{Dropout}(W_sz_s))$; $\tilde z_s=z_s$. $W_g$, $W_s$, LN shared across tasks. No hard-coded sarcasm rules.
* *D. Conditional label-relation attention:* 4-head self-attention over the five task vectors, $A=\operatorname{softmax}(QK^{\top}/\sqrt{d_k}+M_{\text{diag}})$ with the diagonal masked, $r_i=\mathrm{LN}(\tilde z_i+\mathrm{Dropout}(W_O[AV]_i))$; coefficients are computed per meme.
* *E. Heads:* five independent `Dropout → Linear(d, 1)` heads → logits $[B,5]$; probabilities by element-wise sigmoid.
* *F. Auxiliary category head:* `Dropout → Linear(d, 9)` on the masked-mean-pooled $H$.
* New layers: $\mathcal{N}(0,0.02^2)$ weights, zero biases; LayerNorm (1, 0).

## 7. Losses and class imbalance

$\mathcal{L}=\frac{1}{5}\sum_k\ell_k+\lambda_{\text{cat}}\,\mathrm{CE}(\text{category})+\lambda_p\,\ell_s^{\text{prelim}}$, with $\lambda_{\text{cat}}=0.2$ (only when the category head exists) and $\lambda_p=0.5$ (only when the gate exists). Category targets that are missing would use `ignore_index=-100` (none in this dataset).

| `LOSS_TYPE` | $\ell_k$ |
|---|---|
| `weighted_bce` | `BCEWithLogitsLoss(pos_weight)`, $w_k=\min(\mathrm{neg}_k/\mathrm{pos}_k, 20)$ from the **training partition only** |
| `bce` | `BCEWithLogitsLoss` |
| `asymmetric` (optional) | ASL, $\gamma_-=4$, $\gamma_+=0$, clip 0.05 |

The loss is one of the two searched hyperparameters (§8): each of E1–E6 uses whichever of `weighted_bce` / `bce` scored higher on validation; `weighted_bce` is the default if the search is switched off. Training-partition weights: sarcasm 0.2815, funny 0.4224, vulgar 3.3802, violent 13.4476, hate speech 1.5556 (cap not reached). Weights below 1 down-weight the majority-positive labels. S1 retrains E6 with the other BCE variant, so the effect of weighting is measured, not assumed.

## 8. Hyperparameters and validation-only search

| Setting | Value |
|---|---|
| Seeds | 42, 52, 62 (split seed 42; reference and search seed 42, fixed in advance) |
| Max length / dynamic padding | 128 tokens, right padding |
| Batch / accumulation / effective batch | 8 / 2 / 16 (evaluation batch 32) |
| Epochs / early stopping | ≤ 10 / patience 3 on validation macro-F1 at threshold 0.5 (strict improvement; ties keep the earlier epoch) |
| Optimizer | AdamW (β = 0.9, 0.999; ε = 1e-8), encoder LR **searched**, new-module LR 1e-4, weight decay 0.01 (none for biases/LayerNorm) |
| Layer-wise LR decay | encoder block $l$ of $L$ uses $\eta\,0.95^{L-l}$, embeddings $\eta\,0.95^{L}$ (all runs) |
| Weight averaging | EMA of all trainable weights, decay 0.995 (warm-up $\min(0.995,\frac{1+t}{10+t})$); every evaluation, checkpoint and explanation uses the averaged weights (all runs) |
| Schedule | linear warm-up over 10% of planned optimizer steps, then linear decay to 0 |
| Regularisation | dropout 0.1, gradient-norm clipping 1.0 |
| Precision | CUDA autocast: BF16 on Ampere+, otherwise FP16 with dynamic loss scaling |
| Relation attention heads | 4 |

**Search protocol.** For each of E1–E6 separately, every candidate of the grid *encoder learning rate* ∈ {2e-5, 3e-5, 5e-5} × *loss* ∈ {weighted BCE, BCE} (6 candidates) is trained once with seed 42 under the budget above. Selection: highest validation macro-F1 at threshold 0.5 of the best epoch; ties → higher validation micro-F1 → earlier candidate. Search runs stop after the validation evaluation and never load or predict the test partition. The selection is frozen in `configs/selected_hyperparameters.json` (with all candidates' validation scores) before any final run of that experiment; the final runs for seeds 42, 52, 62 then use it unchanged. Baselines and SACR-BN models receive the identical grid. A1–A5 and S1 reuse E6's frozen selection (they are not re-tuned), so each ablation differs from E6 only in the removed component; A0 = E3 keeps E3's own selection. A complete schedule is 36 search runs + 36 final runs. Selecting among several candidates makes the *validation* scores of the winners optimistic; the reported test scores are unaffected because the test partition plays no part in any choice.

## 9. Experiments

| ID | Backbone | Configuration |
|---|---|---|
| E1 | mBERT | standard head |
| E2 | multilingual DistilBERT | standard head |
| E3 | BanglaBERT | standard head |
| E4 | mBERT | full SACR-BN |
| E5 | multilingual DistilBERT | full SACR-BN |
| **E6** | **BanglaBERT** | **full SACR-BN (primary)** |
| S1 | BanglaBERT | full SACR-BN with E6's selected settings but the other BCE variant (loss-weighting study) |

### Ablations (BanglaBERT)

| ID | Task attention | Gate | Label relations | Category task | Isolates |
|---|---|---|---|---|---|
| A0 (= E3) | – | – | – | – | standard head |
| A1 | – (shared pooled vector, five heads) | – | – | ✓ | objective: + category task |
| A2 | ✓ | – | – | ✓ | + task-specific attention |
| A3 | ✓ | ✓ | – | ✓ | + gate (with its preliminary-sarcasm supervision) |
| A4 | ✓ | – | ✓ | ✓ | + label relations, no gate |
| A5 | ✓ | ✓ | ✓ | – | objective: − category task |
| A6 (= E6) | ✓ | ✓ | ✓ | ✓ | complete model |

A disabled component is not constructed (no parameters, no loss). A0/A6 reuse the E3/E6 runs, whose configuration fingerprints are identical. Fine-tuning runs: 36 validation-only search runs (E1–E6 × 6 candidates, seed 42) plus 12 configurations × 3 seeds = 36 final runs.

## 10. Evaluation

* **Separation:** training data → fitting and class weights; validation → hyperparameter search, checkpoint selection (macro-F1 at 0.5) and optional per-label thresholds; test → one evaluation per frozen run after hyperparameters and thresholds are saved. Training cells print validation numbers only.
* **Primary metric:** macro-F1 over the five labels at threshold 0.5.
* **Per label:** accuracy, precision, recall, F1, specificity, positive/negative support, confusion counts, ROC-AUC (when both classes exist), average precision.
* **Aggregate:** macro/micro/weighted F1, sample-wise F1 (a meme with no true and no predicted labels scores 1), exact-match accuracy, Hamming loss, mean label accuracy, macro precision/recall, macro AUC/AP. Undefined precision/recall/F1 are 0 (scikit-learn `zero_division=0`); in-notebook metrics are cross-checked against scikit-learn.
* **Auxiliary category:** accuracy, macro-F1, weighted-F1, per-category P/R/F1, 9 × 9 confusion matrix.
* **Thresholds (secondary):** grid 0.10–0.90 step 0.05 on validation predictions; ties → closest to 0.5, then lower; frozen and applied unchanged to test.
* **Seeds:** mean ± sample s.d. (ddof = 1); fewer completed seeds are marked `(n=k/3)`.
* **Paired cluster bootstrap:** 2,000 replicates resampling test leakage groups, same resample for both models, per-seed macro-F1 differences averaged over matched seeds, 95% percentile intervals; comparisons E4−E1, E5−E2, E6−E3, E6−E4, E6−E5, A6−A0…A5, E6−S1. Exploratory, unadjusted for multiplicity, no p-values.

## 11. Robustness, error analysis and explainability

* Hate-speech performance on gold-sarcastic vs non-sarcastic test memes, and in the four sarcasm × hate cells with their support (cells below 30 memes flagged as low support).
* Violence (minority label): support, precision, recall, false negatives, AP, PR curve, and the E6-vs-S1 weighting comparison.
* Category-conditioned evaluation of the five labels for E3 and E6 (macro-F1 over labels with positives in the category, micro-F1, support).
* Error exports with `meme_id`, Bangla text and the English translation for human reading only.
* Integrated Gradients (Captum `LayerIntegratedGradients` on the word-embedding layer, or the in-notebook implementation of the same algorithm) for the E6 logits of `hate_speech` and `sarcasm`; baseline = `[PAD]` for every non-special token; completeness gap reported; examples chosen by a fixed rule. Attention, gate values and attributions are diagnostic evidence, not causal explanations.

## 12. Reproducibility and integrity

* Every run (search or final) stores a manifest with a configuration fingerprint (dataset hash, split hash, backbone + revision, flags, loss, hyperparameters, seed, stage, mode), the environment, timings, parameter counts and artifact paths; frozen selections store a fingerprint of their candidate set. Completed runs and selections are reused only when the fingerprint matches; a mismatch stops execution instead of overwriting results.
* Seeds for Python, NumPy and PyTorch; cuDNN determinism. GPU atomics (e.g. embedding gradients) can still cause tiny run-to-run differences.
* Labels are never modified; failed or missing runs are reported as incomplete; the final checklist re-verifies the dataset hash, label identity, split leakage, threshold freezing, validation-only checkpoint and hyperparameter selection (search runs without test outputs, selections frozen before final runs) and identical test sets.
* Smoke-mode and software-test outputs are stamped and kept in separate folders.

## 13. Known limitations

* Text-only: labels were annotated on memes (image + text), so some labels are not recoverable from the OCR text alone; placeholder captions are excluded for this reason.
* Some duplicate groups carry conflicting annotations; they are kept as supplied.
* Small subgroups (e.g. category × label cells, violent positives: 53 in test) give wide uncertainty.
* Matplotlib does not shape Bengali conjuncts; use the HTML attribution export for typeset Bangla.
