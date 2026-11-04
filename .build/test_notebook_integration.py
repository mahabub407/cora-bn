"""Execute every delivered notebook code cell with explicit test-only tiny encoders."""
from pathlib import Path
import json, os, time
os.environ.setdefault("MPLBACKEND", "Agg")
import tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "cora-mpl"))
os.environ.setdefault("HF_HOME", os.path.join(tempfile.gettempdir(), "cora-hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import nbformat
import torch
from transformers import AutoModel, BertConfig, DistilBertConfig, ElectraConfig, BertTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / ".build" / "integration"
TEST.mkdir(exist_ok=True)
torch.set_num_threads(2)
configs = {
    "banglabert": ElectraConfig(vocab_size=80, embedding_size=24, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=48),
    "mbert": BertConfig(vocab_size=80, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=48),
    "distilbert": DistilBertConfig(vocab_size=80, dim=32, n_layers=1, n_heads=4, hidden_dim=48),
}
vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "কেন", "কি", "কী", "গরম", "পানি", "বরফ", "করে", "কারণ", "হয়", "যায়", "মানুষ", "সাহায্য", "নেয়", "ভালো", "আলো"]
vocabulary += [f"test{i}" for i in range(80-len(vocabulary))]
model_paths = {}
for key, config in configs.items():
    location = TEST / "test_only_random_sources" / key
    location.mkdir(parents=True, exist_ok=True)
    (location / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(location / "vocab.txt"), do_lower_case=False)
    if key == "distilbert":
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
    tokenizer.save_pretrained(location)
    torch.manual_seed(11)
    AutoModel.from_config(config).save_pretrained(location)
    model_paths[key] = str(location)
os.environ["CORA_CONFIG_JSON"] = json.dumps({
    "run_mode": "smoke", "offline": True,
    "dataset_path": str(ROOT / "data" / "Thesis Final Dataset-EXL.xlsx"),
    "output_root": str(TEST / "test_only_outputs"), "model_paths": model_paths,
    "max_length": 32, "smoke_train_size": 12, "smoke_eval_size": 5,
    "train_batch_size": 2, "eval_batch_size": 2, "gradient_accumulation_steps": 4,
    "run_ablations": True, "run_option_only": True, "run_permutations": True,
    "bootstrap_samples": 100, "use_mixed_precision": False, "continue_on_error": False,
})
notebook = nbformat.read(ROOT / "CORA_BN_Complete_Research_Kaggle.ipynb", as_version=4)
namespace = {"__name__": "__notebook_integration_test__"}
started = time.perf_counter()
completed = []
for index, cell in enumerate(notebook.cells):
    if cell.cell_type != "code":
        continue
    print(f"EXECUTING CODE CELL {index}", flush=True)
    exec(compile(cell.source, f"notebook_cell_{index}", "exec"), namespace)
    completed.append(index)
assert namespace["MANIFEST"]["primary_complete"]
assert namespace["MANIFEST"]["failed_experiment_events"] == 0
assert namespace["OUTPUT_SUMMARY"]["ablations_status"] == "completed"
assert len(namespace["evaluated"]) == 8
assert all(item["robustness"]["permutation_n_orders"] == 24 for item in namespace["evaluated"])
assert namespace["archive_path"].is_file()
# Repeated correct-answer text: identical texts share one answer identity in diagnostics.
import numpy as np
import pandas as pd
assert namespace["answer_identity_classes"](["ঠান্ডা", "মিষ্টি", "ঠান্ডা", "গরম"]) == [0, 1, 0, 3]
tie_frame = pd.DataFrame([{"original_row_id": "tie", "group_id": "tie", "question": "q", "category": "Physical",
                           "options": ["x", "y", "x", "z"], "label": 0}])
tie_logits = np.array([[1.0, 0.0, 1.0001, -1.0]])
tie_output = {"logits": tie_logits, "probabilities": np.exp(tie_logits) / np.exp(tie_logits).sum(1, keepdims=True),
              "labels": np.array([0])}
tie_table = namespace["prediction_table"](tie_frame, tie_output, {"spec": {"id": "tie"}, "seed": 0})
assert not tie_table["correct"].iloc[0] and tie_table["answer_text_correct"].iloc[0]
assert tie_table["repeated_correct_text"].iloc[0]
assert np.isclose(tie_table["hard_negative_margin"].iloc[0], 1.0)  # vs "y", not the identical "x"
full_test = namespace["split_frames"]["test"]
repeated_rows = full_test[[options.count(options[label]) > 1 for options, label in zip(full_test.options, full_test.label)]]
assert len(repeated_rows) == 2, len(repeated_rows)
item = namespace["evaluated"][0]
model, tokenizer, _ = namespace["load_experiment"](item["record"]["checkpoint"])
repeated_output = namespace["_predict_for_evaluation"](model, tokenizer, repeated_rows, item["record"])
repeated_robustness = namespace["option_permutation_evaluation"](model, tokenizer, repeated_rows, item["record"], repeated_output)
assert repeated_robustness["repeated_correct_text_questions"] == 2
# Exact ties between identical inputs must not register as order sensitivity.
assert repeated_robustness["all_orders_prediction_consistency"] == 1.0 or repeated_robustness["maximum_canonical_logit_change"] > 1e-6
del model, tokenizer
report = {"status": "passed", "execution": "all notebook Python code cells sequentially in one CPU process",
          "code_cells_executed": len(completed), "elapsed_seconds": time.perf_counter()-started,
          "actual_workbook": True, "primary_experiments": 4, "extra_ablation_runs": 3,
          "option_only_probe": True, "permutations_per_model": 24,
          "artifact_checks": namespace["MANIFEST"]["tests"]["artifact_checks"],
          "scope": "Software integration using tiny RANDOM local encoders in the three requested families. No pretrained research results.",
          "environment": namespace["ENVIRONMENT"]}
(ROOT / ".build" / "integration_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
