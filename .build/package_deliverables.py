from pathlib import Path
import json, hashlib, zipfile
ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".build"
data = json.loads((BUILD / "data_findings.json").read_text())
models = json.loads((BUILD / "model_test_report.json").read_text())
integration = json.loads((BUILD / "integration_validation.json").read_text())
structure = json.loads((BUILD / "structure_validation.json").read_text())
notebook = ROOT / "CORA_BN_Complete_Research_Kaggle.ipynb"
digest = hashlib.sha256(notebook.read_bytes()).hexdigest()
assert integration["status"] == "passed"
assert structure["nbformat"] == structure["python_ast"] == "passed"
assert models["architecture"]["status"] == "passed"
report = f"""# CORA-BN local validation report

Validated on 4 November 2026. The delivered notebook has **{structure['numbered_sections']} numbered sections, {structure['cells']} total cells and {structure['code_cells']} Python code cells**. It contains all implementation code and does not require the hidden local builder files.

Notebook SHA-256: `{digest}`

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
| Full integration | All {integration['code_cells_executed']} delivered code cells executed sequentially in one CPU Python process against the real workbook, using explicit tiny random local test encoders. |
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
- Split identifier: `{data['split']['split_id']}`. Dataset SHA-256: `{data['dataset_sha256']}`.

## Test environment

CPU only ({integration['environment']['platform']}); Python {integration['environment']['python'].split()[0]}. Versions observed in the temporary isolated test environment:

"""
report += "\n".join(f"- {key}: {value}" for key, value in integration["environment"]["versions"].items())
report += """

The official normalizer was installed from commit `d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9`. Matplotlib's noninteractive-backend/font-cache warnings during local testing did not prevent figure export. There was no CUDA device.

## Pending validation and research work

Full pretrained model downloads/training, all planned real-model multi-seed/tuning experiments, Kaggle notebook-kernel execution, CUDA mixed precision and full-size GPU OOM recovery were **not executed locally**. The integration test ran code cells sequentially without a Jupyter kernel and used small random encoders solely to exercise the software. No test-fixture scores are research results or included in the delivery package.

Run notebook smoke mode on the actual Kaggle GPU before standard/paper mode. Human-reviewed rationales and semantic/hard-distractor modifications remain unavailable until supplied; the notebook records these statuses and remains runnable. Statistical intervals, model comparisons and paper conclusions must be computed from completed pretrained runs. No performance advantage for CORA-BN has been established by these local tests.

Only the notebook and its documentation/dependency files are packaged. The source workbook is unchanged and should be uploaded separately to Kaggle.
"""
(ROOT / "VALIDATION_REPORT.md").write_text(report, encoding="utf-8")
files = [notebook, ROOT/"README_Kaggle.md", ROOT/"requirements.txt", ROOT/"VALIDATION_REPORT.md"]
archive = ROOT / "CORA_BN_Notebook_Package.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as package:
    for path in files:
        assert path.is_file() and path.stat().st_size
        package.write(path, path.name)
with zipfile.ZipFile(archive) as package:
    assert package.testzip() is None
    assert set(package.namelist()) == {path.name for path in files}
print(json.dumps({"notebook_sha256": digest, "files": [str(path) for path in files], "package": str(archive)}, indent=2))
