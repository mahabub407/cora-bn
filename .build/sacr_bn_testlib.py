"""Shared helpers for the SACR-BN software tests (not part of the Kaggle notebook).

The tests replace the three official checkpoints with TINY RANDOMLY INITIALISED local models of the same families
(ELECTRA discriminator, BERT pre-training model, DistilBERT masked-LM) and a WordPiece vocabulary trained on the dataset
text. They exercise the real loading paths (AutoConfig/AutoTokenizer/AutoModel on local folders, discarded pre-training
heads) without network access. Nothing produced with these models is a research result; the notebook stamps every
output as SOFTWARE_TEST_ONLY when ALLOW_TEST_ONLY_MODELS=True.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "SACR_BN_Complete_Kaggle_Experiment.ipynb"
DATASET = ROOT / "data" / "bengali_meme_dataset.csv"


def build_tiny_models(target: Path) -> dict:
    """Create tiny local stand-ins for the three backbones; returns MODEL_LOCAL_PATHS."""
    import pandas as pd
    import torch
    import transformers
    from tokenizers import BertWordPieceTokenizer

    target.mkdir(parents=True, exist_ok=True)
    marker = target / "built.json"
    paths = {key: str(target / key) for key in ("banglabert", "mbert", "distilbert")}
    if marker.is_file() and json.loads(marker.read_text()).get("transformers") == transformers.__version__:
        return paths
    texts = pd.read_csv(DATASET, encoding="utf-8-sig", dtype=str, keep_default_na=False)["bengali_text"].tolist()
    wordpiece = BertWordPieceTokenizer(clean_text=True, handle_chinese_chars=True, strip_accents=False, lowercase=False)
    wordpiece.train_from_iterator(texts, vocab_size=3000, min_frequency=2,
                                  special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"], wordpieces_prefix="##")
    vocab_dir = target / "_vocab"
    vocab_dir.mkdir(exist_ok=True)
    wordpiece.save_model(str(vocab_dir))
    vocab_file = str(vocab_dir / "vocab.txt")
    vocab_size = sum(1 for _ in open(vocab_file, encoding="utf-8"))
    common = dict(vocab_size=vocab_size, max_position_embeddings=512)
    specs = {
        "banglabert": (transformers.ElectraTokenizerFast, transformers.ElectraForPreTraining,
                       transformers.ElectraConfig(embedding_size=32, hidden_size=48, num_hidden_layers=2, num_attention_heads=4,
                                                  intermediate_size=64, **common)),
        "mbert": (transformers.BertTokenizerFast, transformers.BertForPreTraining,
                  transformers.BertConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, **common)),
        "distilbert": (transformers.DistilBertTokenizerFast, transformers.DistilBertForMaskedLM,
                       transformers.DistilBertConfig(dim=48, n_layers=2, n_heads=4, hidden_dim=64, **common)),
    }
    for key, (tokenizer_cls, model_cls, config) in specs.items():
        folder = Path(paths[key])
        folder.mkdir(parents=True, exist_ok=True)
        tokenizer = tokenizer_cls(vocab_file=vocab_file, do_lower_case=False, strip_accents=False)
        tokenizer.save_pretrained(folder)
        torch.manual_seed(1234)
        model_cls(config).save_pretrained(folder)
    marker.write_text(json.dumps({"transformers": transformers.__version__, "vocab_size": vocab_size}))
    return paths


def code_cells_by_section(notebook_path: Path = NOTEBOOK):
    import nbformat

    notebook = nbformat.read(notebook_path, as_version=4)
    section = 0
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "markdown":
            match = re.search(r"^##\s+(\d+)\.", cell.source, flags=re.M)
            if match:
                section = int(match.group(1))
        else:
            yield index, section, cell.source


def run_notebook(overrides: dict, log_path: Path, last_section: int = 30, quiet: bool = True) -> dict:
    """Execute the notebook's code cells (up to `last_section`) in one fresh namespace; returns the namespace."""
    os.environ["SACR_BN_CONFIG_OVERRIDES"] = json.dumps(overrides)
    module = types.ModuleType("__sacr_bn_notebook__")
    sys.modules[module.__name__] = module
    namespace = module.__dict__
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as log:
        for index, section, source in code_cells_by_section():
            if section > last_section:
                break
            print(f"  cell {index:3d} (section {section:2d})", file=sys.stderr, flush=True)
            buffer = io.StringIO()
            try:
                with contextlib.redirect_stdout(buffer if quiet else sys.stdout):
                    exec(compile(source, f"notebook_cell_{index}", "exec"), namespace)
            finally:
                log.write(f"\n===== cell {index} (section {section}) =====\n{buffer.getvalue()}")
                log.flush()
    namespace["_elapsed_seconds"] = time.perf_counter() - started
    return namespace


def test_overrides(output_root: Path, model_paths: dict, **extra) -> dict:
    overrides = {
        "OUTPUT_ROOT": str(output_root), "DATASET_PATH": str(DATASET), "MODEL_LOCAL_PATHS": model_paths,
        "ALLOW_TEST_ONLY_MODELS": True, "DOWNLOAD_BENGALI_FONT": False, "MAX_LENGTH": 64, "BATCH_SIZE": 8,
        "EVAL_BATCH_SIZE": 64, "IG_INTERNAL_BATCH_SIZE": 8,
    }
    overrides.update(extra)
    return overrides
