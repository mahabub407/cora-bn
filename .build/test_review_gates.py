"""Review-gate tests for human-approved counterfactual / hard-distractor CSVs.

Runs only the notebook's preparation and data-pipeline cells (no model training) against
the real workbook, once per scenario, and checks that unsafe annotation files are rejected.
"""
from pathlib import Path
import json, os, tempfile

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "cora-mpl"))
import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = nbformat.read(ROOT / "CORA_BN_Complete_Research_Kaggle.ipynb", as_version=4)
CELLS = [cell.source for cell in NOTEBOOK.cells if cell.cell_type == "code"
         and set(cell.metadata.get("tags", [])) & {"preparation", "data_pipeline"}]
WORK = Path(tempfile.mkdtemp(prefix="cora-review-gates-"))


def run_pipeline(**config):
    os.environ["CORA_CONFIG_JSON"] = json.dumps({
        "run_mode": "smoke", "dataset_path": str(ROOT / "data" / "Thesis Final Dataset-EXL.xlsx"),
        "output_root": str(WORK / "out"), **config})
    namespace = {"__name__": "__review_gate_test__", "display": lambda *a, **k: None}
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    for source in CELLS:
        exec(compile(source.replace("from IPython.display import display, Markdown", "Markdown = str")
                     .replace("from IPython.display import display", ""), "cell", "exec"), namespace)
    return namespace


baseline = run_pipeline()
frames = baseline["split_frames"]
train_row, test_row = frames["train"].iloc[0], frames["test"].iloc[0]


def review_csv(name, rows):
    path = WORK / f"{name}.csv"
    defaults = {"modification_type": "negation", "reviewer_decision": "approved", "approval_status": "approved"}
    pd.DataFrame([{**defaults, **row} for row in rows]).to_csv(path, index=False)
    return str(path)


def revision(source, question, options=("নতুন এক", "নতুন দুই", "নতুন তিন", "নতুন চার"), letter="A", **extra):
    return {"original_row_id": source.original_row_id, "revised_question": question, "revised_correct_option": letter,
            **{f"revised_option_{l}": o for l, o in zip("ABCD", options)}, **extra}


def rejected(csv_path):
    try:
        run_pipeline(counterfactual_review_csv=csv_path)
    except ValueError:
        return True
    return False


results = {}
results["missing_annotations_remain_runnable"] = (
    baseline["cf_status"]["status"] == "unavailable" and baseline["hard_status"]["status"] == "unavailable")
accepted = run_pipeline(counterfactual_review_csv=review_csv("ok", [
    revision(train_row, "সম্পূর্ণ নতুন একটি প্রশ্ন যা আগে কখনো ছিল না?")]))
results["approved_revision_inherits_source_split"] = (
    accepted["cf_status"]["counts_by_split"] == {"train": 1, "validation": 0, "test": 0})
pending = run_pipeline(counterfactual_review_csv=review_csv("pending", [
    revision(train_row, "সম্পূর্ণ নতুন একটি প্রশ্ন যা আগে কখনো ছিল না?", approval_status="pending")]))
results["approval_requires_both_decision_and_status"] = pending["cf_status"]["approved_count"] == 0
results["split_column_cannot_redirect_test_source"] = run_pipeline(counterfactual_review_csv=review_csv("redirect", [
    revision(test_row, "আরেকটি সম্পূর্ণ ভিন্ন নতুন প্রশ্ন এখানে?", split="train")]))["cf_status"]["counts_by_split"]["test"] == 1
results["unknown_source_rejected"] = rejected(review_csv("unknown", [
    {**revision(train_row, "নতুন প্রশ্ন?"), "original_row_id": "xbn-999999"}]))
results["invalid_correct_option_rejected"] = rejected(review_csv("invalid", [revision(train_row, "নতুন প্রশ্ন?", letter="E")]))
results["repeated_choices_rejected"] = rejected(review_csv("repeat", [
    revision(train_row, "নতুন প্রশ্ন?", options=("এক", "এক", "দুই", "তিন"))]))
results["test_question_copied_into_train_revision_rejected"] = rejected(review_csv("leak", [
    revision(train_row, test_row.question)]))
print(json.dumps(results, indent=2))
assert all(results.values()), results
(ROOT / ".build" / "review_gate_report.json").write_text(json.dumps(
    {"status": "passed", "tests": results, "scope": "data pipeline only, real workbook, synthetic review CSVs"}, indent=2))
