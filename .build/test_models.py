"""Local synthetic regression tests; not research experiment results."""
import json
import runpy
import tempfile
from pathlib import Path
import torch
import pandas as pd
from transformers import AutoModel, ElectraConfig, BertTokenizerFast

torch.set_num_threads(2)
CONFIG = dict(max_length=24, dropout=0.1, attention_heads=4, hard_negative_margin=0.2,
              alpha=0.3, beta=0.2, rationale_temperature=0.07, eval_batch_size=2,
              train_batch_size=2, gradient_accumulation_steps=2, learning_rate=2e-5,
              weight_decay=.01, epochs=2, warmup_ratio=.1, max_grad_norm=1.,
              early_stopping_patience=3, use_mixed_precision=False, run_mode="smoke",
              offline=True, keep_resume_state=True)

with tempfile.TemporaryDirectory() as temporary:
    temporary = Path(temporary)
    source = temporary / "tiny_source"
    source.mkdir()
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "কেন", "গরম", "পানি", "বরফ"]
    vocabulary += [f"token{i}" for i in range(40 - len(vocabulary))]
    (source / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(source / "vocab.txt"), do_lower_case=False)
    tokenizer.save_pretrained(source)
    configuration = ElectraConfig(vocab_size=40, embedding_size=24, hidden_size=32,
                                  num_hidden_layers=1, num_attention_heads=4, intermediate_size=48)
    AutoModel.from_config(configuration).save_pretrained(source)
    CONFIG["model_paths"] = {"banglabert": str(source)}
    ns = runpy.run_path(str(Path(__file__).with_name("model_engine.py")), init_globals={
        "CONFIG": CONFIG, "DEVICE": torch.device("cpu"), "SPLIT_ID": "synthetic-only",
        "BACKBONES": {"banglabert": "csebuetnlp/banglabert"},
        "preprocess_text": lambda text, backbone: text,
    })
    architecture = ns["run_architecture_tests"]()
    train = pd.DataFrame([dict(original_row_id=f"synthetic_{i}", question="পানি কেন গরম",
                              options=["পানি", "বরফ", "গরম", "কেন"], label=i % 4,
                              category="Physical", group_id=f"group_{i}",
                              explanation="পানি বরফ", rationale_eligible=i % 2 == 0) for i in range(7)])
    val = train.iloc[:3].copy()
    val["original_row_id"] += "val"
    val["group_id"] += "val"
    results = []
    for kind in ("standard", "cora"):
        spec = dict(id=f"synthetic_{kind}", kind=kind, backbone="banglabert", attention=True,
                    hard_negative=kind == "cora", rationale=kind == "cora", shuffle_options=True)
        run_dir = temporary / kind
        record = ns["train_experiment"](spec, train, val, 42, CONFIG, run_dir)
        assert len(record["history"]) == 2
        assert record["reload_max_abs_logit_difference"] == 0
        completed = ns["train_experiment"](spec, train, val, 42, CONFIG, run_dir)
        assert record["best_epoch"] == completed["best_epoch"]
        (run_dir / "completed.json").unlink()
        resumed = ns["train_experiment"](spec, train, val, 42, CONFIG, run_dir)
        assert record["best_epoch"] == resumed["best_epoch"]
        assert record["validation_loss"] == resumed["validation_loss"]
        results.append({"kind": kind, "tail_accumulation_training": "passed",
                        "completed_resume": "passed", "epoch_resume": "passed",
                        "portable_reload": "passed"})
    output = {"architecture": architecture, "training": results,
              "scope": "Synthetic tiny random weights only. No pretrained GPU research experiment."}
    Path(__file__).with_name("model_test_report.json").write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))
