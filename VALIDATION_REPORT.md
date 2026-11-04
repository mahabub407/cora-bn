# CORA-BN local validation report

Validated on 4 November 2026. The delivered notebook has **37 numbered sections, 70 total cells and 33 Python code cells**. It contains all implementation code and does not require the hidden local builder files.

Notebook SHA-256: `7d4fd3d686a1b0820d89f207ada88b636da11993ca393e49ba41cbdba584b53d`

## Checks completed

| Check | Result and scope |
|---|---|
| Notebook structure | `nbformat.validate()` passed on the generated file and a read-back copy. |
| Python syntax | Every code cell parsed with `ast.parse()`. |
| Actual Excel import | Correct `gsheet` selected; exact schema, counts and label mapping verified. |
| Data quality | Nulls, duplicate questions, ambiguous choices, repeated explanations and suspicious duplicate labels inspected; original labels preserved. |
| Split isolation | 703 train / 150 validation / 150 test; 896 groups; no shared IDs, normalized questions, groups or detected near-duplicate edges. |
| Review gates | Eight tests passed, including unknown IDs, invalid choices/labels, source-split inheritance, required approvals and cross-split revision rejection. |
| Architecture tests | Tiny random ELECTRA/BERT/DistilBERT baselines plus CORA-BN passed shapes, gradients, masked pooling, cross-entropy, ranking, rationale masking and permutation checks on CPU. |
| Training/resume | Standard and CORA training, final partial accumulation, completed-checkpoint reuse and epoch-state restoration passed with small test fixtures. |
| Portable reload | Saved configuration/tokenizer/custom head restored; observed maximum inference-logit difference 0 in local roundtrip tests. |
| Full integration | All 33 delivered code cells executed sequentially in one CPU Python process against the real workbook, using explicit tiny random local test encoders. |
| Experiment integration | Four primary paths, three additional ablations, option-only diagnostic, 24 option permutations per model, test prediction export, inference demonstration and ZIP completed. |
| Evaluation edge cases | Standard mode with no ablations, controlled A0/A4 aliases, grouped paired bootstrap and four-model disagreements passed. |
| Exports | Nonempty CSV/LaTeX, 300-DPI PNG/vector PDF figures, manifests, summaries and ZIP verified. Representative charts visually inspected. |
| Repeated-answer ties | Permutation robustness and hard-negative margins treat identical option texts as one answer identity; `answer_text_accuracy` is reported beside positional accuracy. Labels unchanged. |
| Mixed-precision selection | bfloat16 only on compute capability >= 8; P100/T4 use float16 with gradient scaling (code path reviewed; no GPU available locally). |
| Multi-seed table formatting | Focused writer checks passed for computed mean ± SD, actual best/tied means in bold, single-seed SD omission and integer parameter counts. |

The maximum observed permutation logit difference in the architecture tests was approximately `1.19e-7`; baseline differences were zero for the tested tensors. This checks numerical equivariance, not reasoning performance. Both architectures share the property. Full-size pretrained behavior can differ numerically and is checked again by the notebook.

## Actual workbook findings

- 1,003 rows, eight specified columns, 993 distinct raw questions and 336 distinct raw explanations.
- Categories: Causal 285, Physical 262, Intentional 234, Temporal 126, Social 96.
- Correct positions: A 306, B 346, C 181, D 170.
- No null cells, identical full rows or structurally quarantined examples in the supplied file.
- 11 MCQs repeat the correct text in multiple choices; position labels are potentially ambiguous.
- 19 rows participate in normalized duplicate-question groups; 13 have differing correct-answer texts within those groups. These require manual semantic review.
- 534 rows match predefined generic-explanation phrases and 226 have short explanations. Flags can overlap and are not factual-error judgments.
- 299 training rationales pass the documented exploratory filters. No human-approved annotation file was supplied.
- Split identifier: `4b7117e1a27d89e5d80c`. Dataset SHA-256: `e59051f82d3d386207da13242438571f7c2fee3eb878d8735636803577ed3b07`.

## Test environment

CPU only (Linux-6.18.44-fc-v233-x86_64-with-glibc2.39); Python 3.13.18. Versions observed in the temporary isolated test environment:

- torch: 2.15.0
- normalizer: 0.0.1
- transformers: 4.57.6
- accelerate: 1.15.0
- pandas: 2.3.3
- numpy: 2.5.3
- scikit-learn: 1.9.1
- scipy: 1.18.1
- matplotlib: 3.11.2
- seaborn: 0.13.2
- openpyxl: 3.1.5
- tqdm: 4.70.1
- nbformat: 5.11.1

The official normalizer was installed from commit `d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9`. Matplotlib's noninteractive-backend/font-cache warnings during local testing did not prevent figure export. There was no CUDA device.

## Pending validation and research work

Full pretrained model downloads/training, all planned real-model multi-seed/tuning experiments, Kaggle notebook-kernel execution, CUDA mixed precision and full-size GPU OOM recovery were **not executed locally**. The integration test ran code cells sequentially without a Jupyter kernel and used small random encoders solely to exercise the software. No test-fixture scores are research results or included in the delivery package.

Run notebook smoke mode on the actual Kaggle GPU before standard/paper mode. Human-reviewed rationales and semantic/hard-distractor modifications remain unavailable until supplied; the notebook records these statuses and remains runnable. Statistical intervals, model comparisons and paper conclusions must be computed from completed pretrained runs. No performance advantage for CORA-BN has been established by these local tests.

Only the notebook and its documentation/dependency files are packaged. The source workbook is unchanged and should be uploaded separately to Kaggle.
