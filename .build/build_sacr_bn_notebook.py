"""Assemble SACR_BN_Complete_Kaggle_Experiment.ipynb from the percent-format sources in .build/sacr_bn/.

The sources are plain Python files: a line `# %%` starts a code cell and `# %% [markdown]` starts a markdown cell whose
lines are written as comments (`# text`). This builder is NOT needed on Kaggle; the generated notebook is self-contained.
"""
from pathlib import Path
import ast
import json
import re
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / ".build" / "sacr_bn"
NOTEBOOK = ROOT / "SACR_BN_Complete_Kaggle_Experiment.ipynb"
ORDER = ["s01_setup.py", "s02_data.py", "s03_models.py", "s04_engine.py", "s05_experiments.py", "s06_analysis.py", "s07_reporting.py"]
MARKER = re.compile(r"^# %%(?P<kind> \[markdown\])?\s*$")


def split_cells(path: Path):
    cells, kind, lines = [], None, []
    for line in path.read_text(encoding="utf-8").split("\n"):  # not splitlines(): U+2028 etc. must not split cells
        match = MARKER.match(line)
        if match:
            if kind is not None:
                cells.append((kind, lines))
            kind, lines = ("markdown" if match.group("kind") else "code"), []
            continue
        if kind is None:
            if line.strip():
                raise ValueError(f"{path.name}: content before the first cell marker: {line!r}")
            continue
        lines.append(line)
    if kind is not None:
        cells.append((kind, lines))
    return cells


def markdown_text(lines):
    out = []
    for line in lines:
        if line.startswith("# "):
            out.append(line[2:])
        elif line.strip() == "#":
            out.append("")
        elif line.strip() == "":
            continue
        else:
            raise ValueError(f"markdown line must start with '# ': {line!r}")
    return "\n".join(out).strip()


def build() -> dict:
    cells = []
    for name in ORDER:
        for kind, lines in split_cells(SOURCES / name):
            if kind == "markdown":
                cells.append(nbformat.v4.new_markdown_cell(markdown_text(lines)))
            else:
                code = "\n".join(lines).strip("\n") + "\n"
                ast.parse(code, filename=f"{name}:cell{len(cells)}")
                cells.append(nbformat.v4.new_code_cell(code, metadata={"tags": [name.removesuffix(".py")]}))
    for index, cell in enumerate(cells):  # deterministic ids keep rebuilds byte-identical (clean git diffs)
        cell["id"] = f"sacr-bn-{index:03d}"
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "language": "python",
                   "sourceType": "notebook"},
        "sacr_bn": {"self_contained": True, "pretrained_training_executed_locally": False, "results_included": False,
                    "distinct_pretrained_backbones": 3, "generated_from": ".build/sacr_bn/*.py via .build/build_sacr_bn_notebook.py"},
    })
    nbformat.validate(notebook)
    nbformat.write(notebook, NOTEBOOK)
    readback = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(readback)
    headings = []
    for index, cell in enumerate(readback.cells):
        if cell.cell_type == "code":
            ast.parse(cell.source, filename=f"cell_{index}")
            if cell.outputs or cell.execution_count is not None:
                raise AssertionError("the delivered notebook must be unexecuted")
        else:
            headings += re.findall(r"^##\s+(\d+)\.\s+(.+)$", cell.source, flags=re.M)
    numbers = [int(n) for n, _ in headings]
    if numbers != list(range(1, 31)):
        raise AssertionError(f"expected sections 1..30 in order, found {numbers}")
    source = "\n".join(c.source for c in readback.cells if c.cell_type == "code")
    required_names = ["TaskSpecificAttention", "SarcasmAwareGate", "ConditionalLabelRelationAttention", "SACRBNModel",
                      "StandardMultiLabelClassifier", "use_task_attention", "use_sarcasm_gate", "use_label_relation_attention",
                      "use_auxiliary_category", "RANDOM_SEED", "MAX_LENGTH", "BATCH_SIZE", "GRADIENT_ACCUMULATION_STEPS", "EPOCHS",
                      "ENCODER_LEARNING_RATE", "HEAD_LEARNING_RATE", "WEIGHT_DECAY", "WARMUP_RATIO", "DROPOUT",
                      "EARLY_STOPPING_PATIENCE", "CATEGORY_LOSS_WEIGHT", "RUN_MODE", "SEEDS", "DATASET_PATH"]
    missing = [n for n in required_names if n not in source]
    if missing:
        raise AssertionError(f"required names missing from the notebook: {missing}")
    for forbidden in ["xlm-roberta", "indic-bert", "ai4bharat"]:
        if forbidden in source.lower():
            raise AssertionError(f"unexpected backbone reference: {forbidden}")
    report = {"notebook": NOTEBOOK.name, "nbformat_validation": "passed", "python_ast_all_code_cells": "passed",
              "cells": len(readback.cells), "code_cells": sum(c.cell_type == "code" for c in readback.cells),
              "markdown_cells": sum(c.cell_type == "markdown" for c in readback.cells), "sections": [f"{n}. {t}" for n, t in headings],
              "required_names_present": True, "unexecuted": True}
    (SOURCES / "structure_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = build()
    print(json.dumps({k: v for k, v in result.items() if k != "sections"}, indent=2))
    print(f"{len(result['sections'])} sections OK -> {NOTEBOOK}")
    sys.exit(0)
