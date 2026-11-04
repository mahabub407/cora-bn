# %% [markdown]
# # SACR-BN: Sarcasm-Aware Conditional Label-Relation Learning for Multi-Task Bangla Meme Text Classification
#
# **Reproducible research notebook (Kaggle, PyTorch + Hugging Face Transformers)** · target venue: ECCE 2027 (CUET), track *Artificial Intelligence and Data Science — NLP*
#
# > **This notebook ships without results.** Every number, table and figure it produces is computed from the runs you execute. Nothing is pre-filled, and the proposed model is **not** assumed to win. Smoke-mode outputs are software diagnostics, stamped as such, and must never be reported as research findings.
#
# ## 1. Research overview
#
# **Task.** Joint multi-label classification of the OCR-extracted Bangla text (`bengali_text`) of 5,126 memes into five *binary, non-exclusive* labels: `sarcasm`, `funny`, `vulgar`, `violent`, `hate_speech`. An auxiliary nine-way content `category` task (softmax) is learned from the same encoder. This is a **text-only** study: the CSV contains no images, `phash`/`width`/`height`/`meme_id` are metadata and are never fed to a network, and `english_translation` is not a model feature.
#
# **Hypothesis (to be tested, not assumed).** A Bangla-focused pretrained encoder augmented with (i) sarcasm-conditioned adaptive gating and (ii) input-dependent label-relation attention improves joint classification of the five labels compared with a conventional independent multi-label head.
#
# **Proposed contributions.**
# 1. A trainable *sarcasm-conditioned adaptive gate* that injects a learned sarcasm representation into every other task, modulated by the model's own predicted sarcasm probability (never the gold label).
# 2. An *input-dependent label-relation attention* module: self-attention across the five task representations with a masked diagonal, so cross-task coefficients change per meme.
# 3. A multi-task architecture predicting the five binary labels with independent heads.
# 4. Auxiliary nine-category classification from the shared encoder.
# 5. A controlled comparison of three pretrained encoders (BanglaBERT, mBERT, multilingual DistilBERT) under identical splits, budgets and metrics.
# 6. Component ablations, sarcasm-conditioned robustness analysis, minority-label analysis and Integrated-Gradients explanations.
#
# SACR-BN is a task-specific *combination* of attention, gating and multi-task mechanisms on top of existing pretrained encoders. It is not a newly pretrained language model, and its individual mechanisms are related to prior work on label-wise attention, gated fusion and label-correlation modelling.
#
# ## Architecture (implemented in Sections 10–14)
#
# Let $H\in\mathbb{R}^{B\times T\times d}$ be the encoder's final hidden states with padding mask $m$, $K=5$ tasks, sarcasm index $s$.
#
# * **Task-specific attention:** $\alpha_{k,t}=\operatorname{softmax}_t\!\left(q_k^{\top}\tanh(W_aH_t+b_a)/\sqrt{d_a}\right)$ over unmasked tokens, $z_k=\sum_t\alpha_{k,t}H_t$, giving $Z\in\mathbb{R}^{B\times5\times d}$.
# * **Sarcasm-aware gate:** $p_s=\sigma(w_p^{\top}z_s+b_p)$ (preliminary sarcasm classifier), and for $i\neq s$: $g_i=\sigma(W_g[z_i;z_s;p_s]+b_g)$, $\tilde z_i=\operatorname{LN}(z_i+g_i\odot W_sz_s)$; $\tilde z_s=z_s$.
# * **Conditional label-relation attention:** $Q=\tilde ZW_Q$, $K=\tilde ZW_K$, $V=\tilde ZW_V$ (multi-head), $A=\operatorname{softmax}(QK^{\top}/\sqrt{d_k}+M_{\text{diag}})$ with $M_{\text{diag}}=-\infty$ on the diagonal, $r_i=\operatorname{LN}(\tilde z_i+\operatorname{Dropout}(W_O[AV]_i))$.
# * **Heads:** five independent linear heads on $r_i$ → logits $\in\mathbb{R}^{B\times5}$, probabilities by element-wise sigmoid (never softmax across labels); category head on masked-mean-pooled $H$ → 9 logits.
# * **Objective:** $\mathcal{L}=\frac15\sum_k\mathrm{BCE}_k+\lambda_{\text{cat}}\mathrm{CE}_{\text{cat}}+\lambda_{p}\mathrm{BCE}(p_s,y_s)$, with $\lambda_{\text{cat}}=0.2$ and $\lambda_p$ supervising the preliminary sarcasm classifier during training only.
#
# ## Experiment matrix
#
# | ID | Backbone | Configuration |
# |---|---|---|
# | E1 | mBERT | Standard masked-pooling multi-label head |
# | E2 | Multilingual DistilBERT | Standard masked-pooling multi-label head |
# | E3 | BanglaBERT | Standard masked-pooling multi-label head |
# | E4 | mBERT | Full SACR-BN |
# | E5 | Multilingual DistilBERT | Full SACR-BN |
# | **E6** | **BanglaBERT** | **Full SACR-BN (primary proposed model)** |
# | A0–A6 | BanglaBERT | Component ablations (A0 ≡ E3, A6 ≡ E6 — reused, not retrained) |
# | S1 | BanglaBERT | Supplementary: full SACR-BN with E6's settings but the other BCE variant (class-weighting effect) |
#
# ## Research-integrity rules enforced in code
#
# * One group-aware split (seed 42) is created once, persisted and reused by every model, seed and ablation. Records sharing a valid pHash or an identical normalized text never cross partitions.
# * Training data → fitting (including positive-class weights). Validation data → hyperparameter search (identical candidates for every baseline and SACR-BN model), checkpoint selection (macro-F1 at threshold 0.5) and optional per-label threshold tuning. Test data → evaluated once per frozen run; hyperparameters and thresholds are saved *before* test inference, and search runs never see the test partition.
# * Labels are never modified. Problematic records are reported with an explicit treatment, never silently dropped.
# * Failed or unfinished runs are reported as incomplete; tables are filled only from completed runs.
#
# **How to run:** read `README_Kaggle_Instructions.md`. In short: attach the CSV, enable GPU + Internet, run once with `RUN_MODE = "smoke"`, then restart with `RUN_MODE = "full"` and *Run All*. Re-running skips completed runs after verifying their configuration fingerprints.

# %% [markdown]
# ## 2. Environment detection, GPU checks, dependencies and reproducibility
#
# The first cell installs **only missing** packages and never touches Kaggle's PyTorch/CUDA build (installs are constrained to the already-installed `torch` version). The official BanglaBERT normalizer is installed from its source repository at a fixed commit; a different PyPI package that happens to be called `normalizer` is detected and rejected. Captum is optional: if it cannot be installed, Section 25 uses an in-notebook implementation of the same Integrated-Gradients algorithm and labels it as such.
#
# Downloading packages and checkpoints requires **Kaggle Internet = On**. For offline sessions attach wheels (`OFFLINE_WHEEL_DIR`, `NORMALIZER_WHEEL`) and model folders (`MODEL_LOCAL_PATHS` in Section 3).

# %%
# ---- Installation options (environment level; experiment settings live in Section 3) ----
ALLOW_PIP_INSTALL = True        # set False on air-gapped sessions where everything is preinstalled
OFFLINE_WHEEL_DIR = None        # e.g. "/kaggle/input/sacr-bn-wheels" (installs with --no-index from this folder)
NORMALIZER_PIP_SOURCE = "git+https://github.com/csebuetnlp/normalizer@d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9"
NORMALIZER_WHEEL = None         # offline alternative: path to a wheel built from the official repository
INSTALL_CAPTUM = True           # Captum provides LayerIntegratedGradients (optional; see Section 25)

import importlib
import importlib.metadata
import inspect
import os
import re
import subprocess
import sys
import tempfile

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must precede CUDA initialisation

# Minimum versions this notebook was written against (newer versions, including Transformers 5.x, are supported).
REQUIRED_PACKAGES = {
    # distribution name: (import name, minimum version)
    "transformers": ("transformers", "4.38"),
    "tokenizers": ("tokenizers", "0.15"),
    "numpy": ("numpy", "1.23"),
    "pandas": ("pandas", "1.5"),
    "scikit-learn": ("sklearn", "1.2"),
    "matplotlib": ("matplotlib", "3.6"),
    "seaborn": ("seaborn", "0.12"),
    "tqdm": ("tqdm", "4.60"),
    "packaging": ("packaging", "21.0"),
}
OPTIONAL_PACKAGES = {"captum": ("captum", "0.6")}
# Installed versions of these are pinned as pip constraints whenever this cell installs something, so installing an
# optional package (e.g. an older Captum that wants numpy<2) can never replace Kaggle's scientific stack.
PROTECTED_PACKAGES = ["torch", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "transformers", "tokenizers"]


def installed_version(distribution: str):
    """Installed version string of a distribution, or None when it is absent."""
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _version_tuple(text: str):
    parts = []
    for piece in str(text).replace("+", ".").split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if digits == "":
            break
        parts.append(int(digits))
    return tuple(parts) or (0,)


def version_at_least(current, minimum) -> bool:
    try:
        from packaging.version import Version
        return Version(str(current).split("+")[0]) >= Version(minimum)
    except Exception:  # packaging missing or exotic version string
        return _version_tuple(current) >= _version_tuple(minimum)


def pip_install(requirements, purpose: str) -> None:
    """Install requirement strings without allowing pip to replace torch or the other protected packages."""
    if not requirements:
        return
    if not ALLOW_PIP_INSTALL:
        raise RuntimeError(
            f"Missing dependencies for {purpose}: {requirements}. ALLOW_PIP_INSTALL=False, so install them "
            "manually (or attach wheels and set OFFLINE_WHEEL_DIR) and restart the kernel.")
    command = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    requested = {re.split(r"[<>=!~;\[ ]", item, maxsplit=1)[0].strip().lower() for item in requirements}
    pins = [f"{name}=={installed_version(name)}" for name in PROTECTED_PACKAGES
            if installed_version(name) and name not in requested]
    if pins:  # never let dependency resolution replace Kaggle's CUDA torch or its scientific stack
        constraint_file = os.path.join(tempfile.gettempdir(), "sacr_bn_pip_constraints.txt")
        with open(constraint_file, "w", encoding="utf-8") as handle:
            handle.write("\n".join(pins) + "\n")
        command += ["-c", constraint_file]
    if OFFLINE_WHEEL_DIR:
        command += ["--no-index", "--find-links", str(OFFLINE_WHEEL_DIR)]
    print(f"Installing for {purpose}: {requirements}")
    try:
        subprocess.check_call(command + list(requirements))
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"pip could not install {requirements} ({purpose}). On Kaggle, enable Internet in the notebook "
            "settings (Session options -> Internet) and re-run, or attach matching wheels via OFFLINE_WHEEL_DIR."
        ) from exc
    importlib.invalidate_caches()


if installed_version("torch") is None:
    raise RuntimeError("PyTorch is not installed. Use a Kaggle GPU notebook image (it ships a CUDA build of PyTorch); "
                       "this notebook deliberately never installs or replaces PyTorch.")
if not version_at_least(installed_version("torch"), "2.1"):
    raise RuntimeError(f"PyTorch {installed_version('torch')} is older than the supported minimum 2.1. "
                       "Select a newer Kaggle environment image instead of upgrading CUDA wheels manually.")

_missing = [f"{dist}>={minimum}" for dist, (_, minimum) in REQUIRED_PACKAGES.items()
            if installed_version(dist) is None or not version_at_least(installed_version(dist), minimum)]
pip_install(_missing, "core notebook dependencies")
if _missing:
    print("Installed/updated:", _missing, "- if any of these were already imported in this kernel, restart it and Run All.")


def official_normalizer_status():
    """Return (available, message). Verifies that `normalizer` is the csebuetnlp package, not a namesake."""
    try:
        module = importlib.import_module("normalizer")
    except ImportError:
        return False, "not installed"
    function = getattr(module, "normalize", None)
    if function is None:
        return False, "a package named 'normalizer' is installed but has no normalize() function"
    parameters = inspect.signature(function).parameters
    if "unicode_norm" not in parameters or "punct_replacement" not in parameters:
        return False, ("a different package named 'normalizer' is installed (its normalize() lacks the official "
                       "unicode_norm/punct_replacement arguments). Run `pip uninstall -y normalizer`, then re-run this cell.")
    return True, "official csebuetnlp normalizer"


NORMALIZER_AVAILABLE, NORMALIZER_STATUS = official_normalizer_status()
if not NORMALIZER_AVAILABLE and NORMALIZER_STATUS == "not installed":
    try:
        pip_install([NORMALIZER_WHEEL or NORMALIZER_PIP_SOURCE], "the official BanglaBERT normalizer")
    except RuntimeError as exc:
        print("WARNING:", exc)
    sys.modules.pop("normalizer", None)
    NORMALIZER_AVAILABLE, NORMALIZER_STATUS = official_normalizer_status()
print("BanglaBERT normalizer:", NORMALIZER_STATUS)
# BanglaBERT experiments are refused in Section 3 if the official normalizer is unavailable.

def captum_importable() -> bool:
    """True only if captum.attr imports cleanly with the installed torch (an incompatible Captum counts as unavailable)."""
    if installed_version("captum") is None:
        return False
    try:
        importlib.import_module("captum.attr")
        return True
    except Exception as exc:  # noqa: BLE001 - any import failure means "use the fallback"
        print("WARNING: Captum is installed but cannot be imported:", exc)
        return False


CAPTUM_AVAILABLE = captum_importable()
if not CAPTUM_AVAILABLE and INSTALL_CAPTUM and installed_version("captum") is None:
    try:
        pip_install([f"captum>={OPTIONAL_PACKAGES['captum'][1]}"], "Integrated Gradients (optional)")
        CAPTUM_AVAILABLE = captum_importable()
    except RuntimeError as exc:
        print("WARNING:", exc)
if not CAPTUM_AVAILABLE:
    print("Section 25 will use the in-notebook Integrated-Gradients implementation (same algorithm, labelled as such).")
print("Captum available:", CAPTUM_AVAILABLE)

# %%
import collections
import contextlib
import copy
import datetime
import gc
import glob
import hashlib
import html
import itertools
import json
import math
import platform
import random
import re
import shutil
import time
import traceback
import unicodedata
import warnings
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer

import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, hamming_loss,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve)

import matplotlib
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import seaborn as sns
from tqdm.auto import tqdm

try:
    from IPython import get_ipython
    from IPython.display import HTML, Markdown, display
except ImportError:  # plain-Python execution (used by automated tests)
    get_ipython = lambda: None  # noqa: E731

    def display(obj):
        print(obj)

    HTML = Markdown = str

if NORMALIZER_AVAILABLE:
    from normalizer import normalize as banglabert_official_normalize
else:
    banglabert_official_normalize = None

transformers.logging.set_verbosity_error()  # keep model-loading logs readable; load warnings are reported explicitly
warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*")


def running_in_notebook() -> bool:
    shell = get_ipython()
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


SHOW_INLINE = running_in_notebook()


def detect_device():
    """Pick the active CUDA device (no hard-coded index) and verify that kernels run on it."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), {"cuda_available": False}
    device = torch.device("cuda")  # the current CUDA device, not a fixed index
    index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    try:
        probe = torch.randn(32, 32, device=device)
        float((probe @ probe).sum().item())
    except RuntimeError as exc:
        raise RuntimeError(
            f"CUDA is visible ({props.name}) but a kernel failed: {exc}. This usually means the installed PyTorch build "
            "does not support this GPU architecture (for example an older P100 with a recent CUDA build). In Kaggle choose "
            "Accelerator -> 'GPU T4 x2' (this notebook uses one GPU) and restart. The notebook will not silently fall back.") from exc
    info = {
        "cuda_available": True, "cuda_device_index": index, "gpu_name": props.name,
        "gpu_count": torch.cuda.device_count(), "gpu_total_memory_gib": round(props.total_memory / 2**30, 2),
        "compute_capability": f"{props.major}.{props.minor}", "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    return device, info


DEVICE, GPU_INFO = detect_device()


def resolve_amp_dtype(requested: str):
    """Mixed-precision dtype for autocast: BF16 on Ampere+ GPUs, FP16 otherwise, None on CPU or when disabled."""
    if requested not in {"auto", "fp16", "bf16", "off"}:
        raise ValueError(f"MIXED_PRECISION must be auto/fp16/bf16/off, got {requested!r}")
    if DEVICE.type != "cuda" or requested == "off":
        return None
    major, _ = torch.cuda.get_device_capability()
    bf16_native = major >= 8 and torch.cuda.is_bf16_supported()
    if requested == "bf16":
        if not bf16_native:
            raise RuntimeError("BF16 requested but this GPU has no native BF16 support (compute capability < 8.0). Use 'fp16' or 'auto'.")
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    return torch.bfloat16 if bf16_native else torch.float16


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs) and configure cuDNN determinism."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def collect_environment() -> Dict[str, Any]:
    packages = ["torch", "transformers", "tokenizers", "accelerate", "safetensors", "sentencepiece", "numpy", "pandas",
                "scikit-learn", "scipy", "matplotlib", "seaborn", "tqdm", "captum", "normalizer", "emoji", "ftfy", "regex"]
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version.replace("\n", " "), "python_executable": sys.executable,
        "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "kaggle_kernel": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working")),
        "device": str(DEVICE), **GPU_INFO,
        "packages": {name: installed_version(name) for name in packages},
        "normalizer_status": NORMALIZER_STATUS, "captum_available": CAPTUM_AVAILABLE,
    }


ENVIRONMENT_INFO = collect_environment()
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | Transformers {transformers.__version__} | "
      f"scikit-learn {sklearn.__version__} | pandas {pd.__version__} | NumPy {np.__version__}")
if GPU_INFO.get("cuda_available"):
    print(f"GPU: {GPU_INFO['gpu_name']} | memory {GPU_INFO['gpu_total_memory_gib']} GiB | compute capability "
          f"{GPU_INFO['compute_capability']} | visible GPUs {GPU_INFO['gpu_count']} (this notebook uses one) | CUDA {GPU_INFO['torch_cuda_version']}")
else:
    print("CUDA unavailable: CPU execution is supported for RUN_MODE='smoke' diagnostics; full training needs a GPU.")
display(pd.DataFrame({"version": ENVIRONMENT_INFO["packages"]}).fillna("not installed"))

# %% [markdown]
# ## 3. Central experiment configuration
#
# **Edit this cell only.** Values are the predeclared initial settings, not tuned optima. Everything downstream reads these variables; nothing is redefined later. Key choices:
#
# * `RUN_MODE = "smoke"` runs every code path on small fixed subsets of the *same* persisted split with one short epoch and writes to a separate `SACR_BN_SMOKE_DIAGNOSTICS` folder. `RUN_MODE = "full"` is the research run (all experiments, ablations and seeds).
# * `EXPERIMENTS_TO_RUN` / `SEEDS_TO_RUN` select a subset without touching training code; completed runs are skipped on re-execution after their configuration fingerprint is verified.
# * **Validation-only hyperparameter search** (`RUN_HYPERPARAMETER_SEARCH = True`): for every experiment in `SEARCH_EXPERIMENTS` (all six baselines and SACR-BN models, so the comparison stays fair) each candidate of `SEARCH_SPACE` — by default encoder learning rate {2e-5, 3e-5, 5e-5} × loss {weighted BCE, BCE} — is trained once with the search seed and scored on the **validation** partition only. The best candidate (validation macro-F1 at 0.5) is frozen before any final run; search runs never touch the test partition. Ablations A1–A5 and S1 reuse E6's frozen selection, so they differ from E6 only in the studied component.
# * `LOSS_TYPE` is the loss when no search is run. Weighted BCE uses `pos_weight = negatives/positives` from the training partition only (below 1 for the majority-positive `sarcasm` and `funny`). S1 retrains E6 with the *other* BCE variant, so the effect of weighting is measured, not assumed.
# * Applied identically to every run: up to `EPOCHS = 10` with early stopping (patience 3) on validation macro-F1, layer-wise learning-rate decay (`LAYERWISE_LR_DECAY = 0.95`: lower encoder layers move less) and an exponential moving average of the weights (`EMA_DECAY = 0.995`) that is used for every evaluation.
# * Budget of a complete full-mode schedule with the defaults: 6 experiments × 6 candidates = 36 search runs (one seed, validation only) + 12 configurations × 3 seeds = 36 final runs. Completed runs are skipped on re-execution, so the schedule can be spread over several Kaggle sessions.
# * `CHECKPOINT_POLICY = "reference_primary"` keeps model weights only for E3 and E6 at the reference seed (enough for explainability) to stay inside Kaggle's disk limit; predictions and metrics are always saved.

# %%
# ============================== RUN CONTROL ==============================
RUN_MODE = "full"                      # "smoke" (pipeline diagnostic, NOT research results) or "full" (research run)
EXPERIMENTS_TO_RUN = None              # None = all registered experiments; or a subset, e.g. ["E3", "E6"]
SEEDS_TO_RUN = None                    # None = every seed in SEEDS (full) / SMOKE_SEEDS (smoke); or a subset, e.g. [42]
RUN_ABLATIONS = True                   # BanglaBERT ablations A0-A6 (A0 = E3 and A6 = E6 are reused, not retrained)
RUN_SUPPLEMENTARY_LOSS_STUDY = True    # S1: E6 retrained with the other BCE variant (class-weighting effect)
STOP_ON_FAILURE = False                # False: record a failed run in the manifest and continue with the next one

# ============================== DATA ==============================
DATASET_PATH = None                    # explicit path overrides automatic discovery
DATASET_FILENAME = "bengali_meme_dataset.csv"
EXPECTED_COLUMNS = ["meme_id", "phash", "width", "height", "bengali_text", "english_translation",
                    "category", "sarcasm", "funny", "vulgar", "violent", "hate_speech"]
EXPECTED_ROW_COUNT = 5126
TEXT_COLUMN = "bengali_text"           # the ONLY model input
ID_COLUMN = "meme_id"
PHASH_COLUMN = "phash"
CATEGORY_COLUMN = "category"
LABEL_COLUMNS = ["sarcasm", "funny", "vulgar", "violent", "hate_speech"]   # fixed order used everywhere
CATEGORY_NAMES = ["Neutral", "Gender", "Study", "Celebrity", "Political", "Geography", "Sports", "Religion", "National origin"]
POSITIVE_VALUE, NEGATIVE_VALUE = "Yes", "No"
PLACEHOLDER_TEXTS = ["no caption", "no captions", "no text", "n/a", "na", "none", "null", "nan", "empty", "blank"]
PLACEHOLDER_POLICY = "exclude"         # "exclude": text-free placeholder captions are kept in the audit but not modelled; "keep"
NEWLINE_REPLACEMENT = " "              # meme line breaks become a single space before tokenization

# ============================== SPLIT ==============================
SPLIT_SEED = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_REFINEMENT_PASSES = 25           # deterministic local-search passes of the group-aware stratifier

# ============================== BACKBONES ==============================
MODEL_CHECKPOINTS = {
    "banglabert": "csebuetnlp/banglabert",
    "mbert": "google-bert/bert-base-multilingual-cased",
    "distilbert": "distilbert/distilbert-base-multilingual-cased",
}
BACKBONE_DISPLAY_NAMES = {"banglabert": "BanglaBERT", "mbert": "mBERT", "distilbert": "DistilBERT-m"}
MODEL_REVISIONS = {"banglabert": None, "mbert": None, "distilbert": None}   # optionally pin Hub commit hashes
MODEL_LOCAL_PATHS = {}                 # offline: {"banglabert": "/kaggle/input/<dataset>/banglabert", ...} (official files only)

# ============================== TRAINING ==============================
RANDOM_SEED = 42
SEEDS = [42, 52, 62]
MAX_LENGTH = 128
BATCH_SIZE = 8
EVAL_BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 2        # effective batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS = 16
EPOCHS = 10                            # maximum; early stopping on validation macro-F1 decides the actual number
ENCODER_LEARNING_RATE = 2e-5           # default; overridden per experiment by the validation-only search
HEAD_LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
DROPOUT = 0.1
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_MIN_DELTA = 0.0         # an epoch must beat the best validation macro-F1 by more than this
MAX_GRAD_NORM = 1.0
CATEGORY_LOSS_WEIGHT = 0.2             # lambda_category
SARCASM_PRELIM_LOSS_WEIGHT = 0.5       # supervision of the gate's preliminary sarcasm classifier (training only)
LOSS_TYPE = "weighted_bce"             # "bce" | "weighted_bce" | "asymmetric" (default when the search does not set it)
LAYERWISE_LR_DECAY = 0.95              # encoder layer l of L learns at LR * decay^(L - l); embeddings slowest; 1.0 disables
EMA_DECAY = 0.995                      # exponential moving average of the weights, used for every evaluation; None disables
POS_WEIGHT_CAP = 20.0                  # upper bound on negative/positive weights (None = uncapped)
ASL_GAMMA_NEG, ASL_GAMMA_POS, ASL_CLIP = 4.0, 0.0, 0.05   # asymmetric loss (Ridnik et al., 2021), used only if selected
TASK_ATTENTION_DIM = None              # None = encoder hidden size
RELATION_ATTENTION_HEADS = 4           # must divide the encoder hidden size (768 for all three backbones)
MIXED_PRECISION = "auto"               # "auto" (BF16 on Ampere+, else FP16) | "fp16" | "bf16" | "off"
GRADIENT_CHECKPOINTING = False         # trades compute for memory; does not change the optimisation objective
DETERMINISTIC = True                   # cuDNN determinism (GPU atomics can still introduce tiny run-to-run noise)
NUM_WORKERS = 0                        # data are pre-tokenised; worker processes give little benefit here

# ============================== VALIDATION-ONLY HYPERPARAMETER SEARCH ==============================
RUN_HYPERPARAMETER_SEARCH = True       # select settings per experiment on the validation set; the test set is never used
SEARCH_EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6"]   # identical search for every baseline and SACR-BN model
SEARCH_SPACE = {"encoder_learning_rate": [2e-5, 3e-5, 5e-5], "loss_type": ["weighted_bce", "bce"]}
SEARCH_SEED = None                     # None = reference seed; each candidate is trained once with this seed

# ============================== EVALUATION ==============================
DEFAULT_THRESHOLD = 0.5
TUNE_THRESHOLDS = True                 # per-label thresholds chosen on validation predictions only
THRESHOLD_GRID = [round(0.10 + 0.05 * i, 2) for i in range(17)]   # 0.10, 0.15, ..., 0.90
REFERENCE_SEED = None                  # None = first seed; fixed BEFORE testing, used for single-model analyses
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 42
CONFIDENCE_LEVEL = 0.95
LOW_SUPPORT_THRESHOLD = 30             # subgroups smaller than this are flagged as low support

# ============================== EXPLAINABILITY ==============================
RUN_EXPLAINABILITY = True
IG_TARGET_LABELS = ["hate_speech", "sarcasm"]
IG_N_STEPS = 50
IG_INTERNAL_BATCH_SIZE = 16
IG_EXAMPLES_PER_LABEL = 4
DOWNLOAD_BENGALI_FONT = True           # fetch Noto Sans Bengali for figure tick labels if no Bengali font is installed

# ============================== OUTPUTS & CHECKPOINTS ==============================
OUTPUT_ROOT = None                     # None = /kaggle/working/SACR_BN on Kaggle, ./SACR_BN elsewhere
CHECKPOINT_POLICY = "reference_primary"   # "all" | "reference_all" | "reference_primary" (E3+E6 at the reference seed) | "none"
RESUME_FROM = None                     # previous SACR_BN output folder (e.g. attached as /kaggle/input/...); copied, never modified
ALLOW_RERUN_ON_CONFIG_MISMATCH = False # True archives a completed run whose fingerprint differs and retrains it
EXPORT_ZIP = True
ZIP_INCLUDE_CHECKPOINTS = False
FIGURE_DPI = 300
SAVE_PDF_FIGURES = True

# ============================== SMOKE-TEST MODE ==============================
SMOKE_TRAIN_SIZE, SMOKE_VAL_SIZE, SMOKE_TEST_SIZE = 96, 48, 48
SMOKE_EPOCHS = 1
SMOKE_MAX_TRAIN_BATCHES = 6
SMOKE_SEEDS = [42]
SMOKE_BOOTSTRAP_ITERATIONS = 50
SMOKE_IG_N_STEPS = 8
SMOKE_SEARCH_SPACE = {"encoder_learning_rate": [3e-5], "loss_type": ["weighted_bce", "bce"]}

# ============================== SOFTWARE TESTING ONLY ==============================
ALLOW_TEST_ONLY_MODELS = False         # True only for automated tests with tiny random local encoders; stamps every output

# %%
PIPELINE_VERSION = "sacr-bn-1.1"
CONFIG_OVERRIDES_APPLIED = {}
_override_text = os.environ.get("SACR_BN_CONFIG_OVERRIDES")
if _override_text:  # used by the automated test-suite; prints a prominent banner and is saved with the configuration
    _overrides = json.loads(_override_text)
    _unknown = [key for key in _overrides if not key.isupper() or key not in globals()]
    if _unknown:
        raise KeyError(f"Unknown configuration override(s): {_unknown}")
    globals().update(_overrides)
    CONFIG_OVERRIDES_APPLIED = dict(_overrides)
    print("=" * 100 + "\nCONFIGURATION OVERRIDES FROM SACR_BN_CONFIG_OVERRIDES:\n" + json.dumps(_overrides, indent=1, ensure_ascii=False) + "\n" + "=" * 100)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("Configuration error: " + message)


_check(RUN_MODE in {"smoke", "full"}, f"RUN_MODE must be 'smoke' or 'full', got {RUN_MODE!r}")
_check(LOSS_TYPE in {"bce", "weighted_bce", "asymmetric"}, f"invalid LOSS_TYPE {LOSS_TYPE!r}")
HP_KEYS = ("encoder_learning_rate", "head_learning_rate", "layerwise_lr_decay", "ema_decay", "dropout", "weight_decay",
           "warmup_ratio", "loss_type")
for _name, _space in [("SEARCH_SPACE", SEARCH_SPACE), ("SMOKE_SEARCH_SPACE", SMOKE_SEARCH_SPACE)]:
    _check(isinstance(_space, dict) and len(_space) > 0 and set(_space) <= set(HP_KEYS)
           and all(isinstance(v, list) and len(v) > 0 for v in _space.values()),
           f"{_name} must map names from {HP_KEYS} to non-empty lists")
    _check(set(_space.get("loss_type", [])) <= {"bce", "weighted_bce", "asymmetric"}, f"{_name}: invalid loss_type value")
_check(0 < LAYERWISE_LR_DECAY <= 1, "LAYERWISE_LR_DECAY must lie in (0, 1]")
_check(EMA_DECAY is None or 0 < EMA_DECAY < 1, "EMA_DECAY must be None or lie in (0, 1)")
_check(PLACEHOLDER_POLICY in {"exclude", "keep"}, "PLACEHOLDER_POLICY must be 'exclude' or 'keep'")
_check(CHECKPOINT_POLICY in {"all", "reference_all", "reference_primary", "none"}, "invalid CHECKPOINT_POLICY")
_check(len(LABEL_COLUMNS) == 5 and LABEL_COLUMNS[0] == "sarcasm", "LABEL_COLUMNS must be the five labels with sarcasm first")
_check(len(set(CATEGORY_NAMES)) == len(CATEGORY_NAMES) == 9, "CATEGORY_NAMES must list nine unique categories")
_check(set(SPLIT_RATIOS) == {"train", "val", "test"} and abs(sum(SPLIT_RATIOS.values()) - 1) < 1e-9 and min(SPLIT_RATIOS.values()) > 0,
       "SPLIT_RATIOS must be positive train/val/test proportions summing to 1")
_check(len(SEEDS) > 0 and len(set(SEEDS)) == len(SEEDS) and all(isinstance(s, int) for s in SEEDS), "SEEDS must be unique integers")
_check(all(0 < t < 1 for t in THRESHOLD_GRID) and THRESHOLD_GRID == sorted(set(THRESHOLD_GRID)), "THRESHOLD_GRID must be sorted values in (0, 1)")
_check(0 < DEFAULT_THRESHOLD < 1, "DEFAULT_THRESHOLD must lie in (0, 1)")
_check(BATCH_SIZE >= 1 and GRADIENT_ACCUMULATION_STEPS >= 1 and EPOCHS >= 1, "batch size, accumulation and epochs must be >= 1")
_check(0 <= WARMUP_RATIO < 1 and 0 <= DROPOUT < 1, "WARMUP_RATIO and DROPOUT must lie in [0, 1)")
_check(CATEGORY_LOSS_WEIGHT >= 0 and SARCASM_PRELIM_LOSS_WEIGHT >= 0, "loss weights must be non-negative")
_check(POS_WEIGHT_CAP is None or POS_WEIGHT_CAP > 0, "POS_WEIGHT_CAP must be positive or None")
_check(set(MODEL_LOCAL_PATHS) <= set(MODEL_CHECKPOINTS), f"MODEL_LOCAL_PATHS keys must be among {sorted(MODEL_CHECKPOINTS)}")
_check(set(IG_TARGET_LABELS) <= set(LABEL_COLUMNS), "IG_TARGET_LABELS must be label names")
_check(TEXT_COLUMN == "bengali_text", "the study protocol uses bengali_text as the only model input")

IS_SMOKE = RUN_MODE == "smoke"
_mode_seeds = list(SMOKE_SEEDS if IS_SMOKE else SEEDS)
if SEEDS_TO_RUN is not None:
    _check(set(SEEDS_TO_RUN) <= set(_mode_seeds), f"SEEDS_TO_RUN {SEEDS_TO_RUN} must be a subset of {_mode_seeds} for RUN_MODE={RUN_MODE!r}")
ACTIVE_SEEDS = [seed for seed in _mode_seeds if SEEDS_TO_RUN is None or seed in SEEDS_TO_RUN]
ALL_MODE_SEEDS = _mode_seeds                  # seeds that complete reporting requires
REF_SEED = REFERENCE_SEED if REFERENCE_SEED is not None else _mode_seeds[0]
_check(REF_SEED in _mode_seeds, f"REFERENCE_SEED {REF_SEED} is not one of the configured seeds {_mode_seeds}")
AMP_DTYPE = resolve_amp_dtype(MIXED_PRECISION)

EFFECTIVE = {
    "epochs": SMOKE_EPOCHS if IS_SMOKE else EPOCHS,
    "max_train_batches": SMOKE_MAX_TRAIN_BATCHES if IS_SMOKE else None,
    "bootstrap_iterations": SMOKE_BOOTSTRAP_ITERATIONS if IS_SMOKE else BOOTSTRAP_ITERATIONS,
    "ig_n_steps": SMOKE_IG_N_STEPS if IS_SMOKE else IG_N_STEPS,
    "subset_sizes": {"train": SMOKE_TRAIN_SIZE, "val": SMOKE_VAL_SIZE, "test": SMOKE_TEST_SIZE} if IS_SMOKE else None,
    "search_space": SMOKE_SEARCH_SPACE if IS_SMOKE else SEARCH_SPACE,
}
SEARCH_SEED_EFFECTIVE = SEARCH_SEED if SEARCH_SEED is not None else REF_SEED
BASE_HYPERPARAMETERS = {"encoder_learning_rate": ENCODER_LEARNING_RATE, "head_learning_rate": HEAD_LEARNING_RATE,
                        "layerwise_lr_decay": LAYERWISE_LR_DECAY, "ema_decay": EMA_DECAY, "dropout": DROPOUT,
                        "weight_decay": WEIGHT_DECAY, "warmup_ratio": WARMUP_RATIO, "loss_type": LOSS_TYPE}

if ALLOW_TEST_ONLY_MODELS:
    RESULT_STAMP = "SOFTWARE_TEST_ONLY__TINY_RANDOM_MODELS__NOT_RESEARCH_RESULTS"
elif IS_SMOKE:
    RESULT_STAMP = "SMOKE_DIAGNOSTIC__NOT_RESEARCH_RESULTS"
else:
    RESULT_STAMP = "RESEARCH_RUN"
IS_DIAGNOSTIC = RESULT_STAMP != "RESEARCH_RUN"
TITLE_SUFFIX = "" if not IS_DIAGNOSTIC else ("\n[SMOKE DIAGNOSTIC - NOT RESEARCH RESULTS]" if not ALLOW_TEST_ONLY_MODELS
                                             else "\n[SOFTWARE TEST - TINY RANDOM MODELS]")

_default_root = Path("/kaggle/working/SACR_BN") if Path("/kaggle/working").is_dir() else Path.cwd() / "SACR_BN"
RESEARCH_ROOT = Path(OUTPUT_ROOT).expanduser().resolve() if OUTPUT_ROOT else _default_root.resolve()
RESULTS_DIR = RESEARCH_ROOT if not IS_SMOKE else RESEARCH_ROOT.with_name(RESEARCH_ROOT.name + "_SMOKE_DIAGNOSTICS")
SUBDIRECTORIES = ["data_audit", "splits", "configs", "checkpoints", "logs", "predictions", "metrics", "figures",
                  "ablations", "explainability", "paper_tables", "environment", "error_analysis", "statistics"]
DIRS = {name: RESULTS_DIR / name for name in SUBDIRECTORIES}
for _directory in DIRS.values():
    _directory.mkdir(parents=True, exist_ok=True)
(DIRS["logs"] / "runs").mkdir(exist_ok=True)
if IS_DIAGNOSTIC:
    (RESULTS_DIR / "NOT_RESEARCH_RESULTS.txt").write_text(
        f"{RESULT_STAMP}\nOutputs in this folder exercise the software pipeline only. Never report them as findings.\n", encoding="utf-8")

LOG_FILE = DIRS["logs"] / "sacr_bn.log"


def log(message: str) -> None:
    """Print and append a timestamped line to logs/sacr_bn.log."""
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(message, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(f"[{stamp}] {message}\n")


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, torch.dtype, torch.device)):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Not JSON serialisable: {type(value)}")


def _sanitize_json(value):
    """Replace NaN/inf with None recursively so saved JSON stays standards-compliant."""
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    """Atomic JSON write (temporary file + rename) so an interrupted session never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(frame: pd.DataFrame, path: Path, stamp: bool = True) -> Path:
    """Atomic CSV write; diagnostic runs get a result_type column so files cannot be mistaken for findings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = frame.copy()
    if stamp and IS_DIAGNOSTIC and "result_type" not in out.columns:
        out.insert(0, "result_type", RESULT_STAMP)
    tmp = path.with_name(path.name + ".tmp")
    out.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)
    return path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


# ---- Optional import of a previous session's outputs (resume across Kaggle sessions) ----
RESUME_IMPORT_REPORT = None
if RESUME_FROM:
    _source = Path(RESUME_FROM).expanduser().resolve()
    _check(_source.is_dir(), f"RESUME_FROM={RESUME_FROM!r} is not a directory")
    _check(_source != RESULTS_DIR and RESULTS_DIR not in _source.parents and _source not in RESULTS_DIR.parents,
           "RESUME_FROM must be a separate folder (for example an attached Kaggle dataset), not the output folder itself")
    _check((_source / "splits").is_dir() or (_source / "logs" / "runs").is_dir(),
           f"{_source} does not look like a SACR_BN output folder (no splits/ or logs/runs/)")
    _copied, _kept = 0, 0
    for _file in sorted(_source.rglob("*")):
        if _file.is_file():
            _target = RESULTS_DIR / _file.relative_to(_source)
            if _target.exists():
                _kept += 1  # never overwrite files already present in this session
                continue
            _target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(_file, _target)
            _copied += 1
    RESUME_IMPORT_REPORT = {"source": str(_source), "files_copied": _copied, "existing_files_kept": _kept}
    print(f"Resume import: copied {_copied} files from {_source}; kept {_kept} existing files untouched. "
          "Every imported run is re-validated against its configuration fingerprint before it is reused.")

CONFIG_SNAPSHOT = {name: value for name, value in globals().items()
                   if name.isupper() and not name.startswith("_") and isinstance(value, (str, int, float, bool, list, dict, tuple, type(None)))}
CONFIG_SNAPSHOT.update({"AMP_DTYPE": str(AMP_DTYPE), "DEVICE": str(DEVICE), "RESULTS_DIR": str(RESULTS_DIR),
                        "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
write_json(DIRS["configs"] / "global_config.json", CONFIG_SNAPSHOT)
write_json(DIRS["environment"] / "environment.json", ENVIRONMENT_INFO)
(DIRS["environment"] / "installed_packages.txt").write_text(
    "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata["Name"])) + "\n",
    encoding="utf-8")

print(f"RUN_MODE={RUN_MODE!r} | result stamp: {RESULT_STAMP} | seeds this session: {ACTIVE_SEEDS} | reference seed: {REF_SEED}")
print(f"Device: {DEVICE} | mixed precision: {AMP_DTYPE} | effective settings: {EFFECTIVE}")
print(f"Outputs: {RESULTS_DIR}")
if IS_DIAGNOSTIC:
    print("*** Diagnostic run: every output is stamped as NOT research results. ***")

# %% [markdown]
# ### Experiment registry
#
# The registry is configuration: it fixes what each experiment ID means before any data are touched. E4–E6 share one architecture definition and differ only in the encoder (plus its tokenizer/normalizer). A0 and A6 are *the same runs* as E3 and E6 (identical configuration fingerprints), so they are reused rather than retrained. `hp_source` names the experiment whose validation-selected hyperparameters a run uses: E1–E6 are searched individually; A1–A5 and S1 inherit E6's selection (S1 with the other BCE variant, `loss_type="alternative"`). Every run of every experiment uses the same split, the same maximum budget and the same checkpoint-selection rule.

# %%
@dataclass(frozen=True)
class ExperimentSpec:
    exp_id: str
    group: str                    # baseline | sacr | ablation | supplementary
    backbone: str                 # key of MODEL_CHECKPOINTS
    architecture: str             # "standard" (StandardMultiLabelClassifier) or "sacr" (SACRBNModel)
    use_task_attention: bool
    use_sarcasm_gate: bool
    use_label_relation_attention: bool
    use_auxiliary_category: bool
    loss_type: str                # "selected": loss from the run's hyperparameters; "alternative": the other BCE variant
    description: str
    alias_of: Optional[str] = None
    hp_source: Optional[str] = None   # experiment whose frozen hyperparameters are reused (None = its own)

    def flags(self) -> Dict[str, bool]:
        return {"use_task_attention": self.use_task_attention, "use_sarcasm_gate": self.use_sarcasm_gate,
                "use_label_relation_attention": self.use_label_relation_attention,
                "use_auxiliary_category": self.use_auxiliary_category}


_FULL = dict(use_task_attention=True, use_sarcasm_gate=True, use_label_relation_attention=True, use_auxiliary_category=True)
_NONE = dict(use_task_attention=False, use_sarcasm_gate=False, use_label_relation_attention=False, use_auxiliary_category=False)
_SEL = dict(loss_type="selected")
EXPERIMENT_REGISTRY: Dict[str, ExperimentSpec] = collections.OrderedDict()
for _spec in [
    ExperimentSpec("E1", "baseline", "mbert", "standard", **_NONE, **_SEL, description="mBERT + standard masked-pooling multi-label head"),
    ExperimentSpec("E2", "baseline", "distilbert", "standard", **_NONE, **_SEL, description="Multilingual DistilBERT + standard multi-label head"),
    ExperimentSpec("E3", "baseline", "banglabert", "standard", **_NONE, **_SEL, description="BanglaBERT + standard multi-label head"),
    ExperimentSpec("E4", "sacr", "mbert", "sacr", **_FULL, **_SEL, description="mBERT + full SACR-BN"),
    ExperimentSpec("E5", "sacr", "distilbert", "sacr", **_FULL, **_SEL, description="Multilingual DistilBERT + full SACR-BN"),
    ExperimentSpec("E6", "sacr", "banglabert", "sacr", **_FULL, **_SEL, description="BanglaBERT + full SACR-BN (primary proposed model)"),
    ExperimentSpec("A0", "ablation", "banglabert", "standard", **_NONE, **_SEL, description="Standard multi-label head (= E3)", alias_of="E3"),
    ExperimentSpec("A1", "ablation", "banglabert", "sacr", use_task_attention=False, use_sarcasm_gate=False, use_label_relation_attention=False,
                   use_auxiliary_category=True, **_SEL, description="Shared pooled representation, five task heads + auxiliary category", hp_source="E6"),
    ExperimentSpec("A2", "ablation", "banglabert", "sacr", use_task_attention=True, use_sarcasm_gate=False, use_label_relation_attention=False,
                   use_auxiliary_category=True, **_SEL, description="Task-specific attention + auxiliary category", hp_source="E6"),
    ExperimentSpec("A3", "ablation", "banglabert", "sacr", use_task_attention=True, use_sarcasm_gate=True, use_label_relation_attention=False,
                   use_auxiliary_category=True, **_SEL, description="Task attention + sarcasm gate + auxiliary (no label relations)", hp_source="E6"),
    ExperimentSpec("A4", "ablation", "banglabert", "sacr", use_task_attention=True, use_sarcasm_gate=False, use_label_relation_attention=True,
                   use_auxiliary_category=True, **_SEL, description="Task attention + label-relation attention + auxiliary (no gate)", hp_source="E6"),
    ExperimentSpec("A5", "ablation", "banglabert", "sacr", use_task_attention=True, use_sarcasm_gate=True, use_label_relation_attention=True,
                   use_auxiliary_category=False, **_SEL, description="Complete SACR-BN without the auxiliary category loss", hp_source="E6"),
    ExperimentSpec("A6", "ablation", "banglabert", "sacr", **_FULL, **_SEL, description="Complete SACR-BN with auxiliary category loss (= E6)", alias_of="E6"),
    ExperimentSpec("S1", "supplementary", "banglabert", "sacr", **_FULL, loss_type="alternative", hp_source="E6",
                   description="Complete SACR-BN with E6's settings but the other BCE variant (loss-weighting study)"),
]:
    EXPERIMENT_REGISTRY[_spec.exp_id] = _spec

for _spec in EXPERIMENT_REGISTRY.values():
    _check(_spec.backbone in MODEL_CHECKPOINTS, f"{_spec.exp_id}: unknown backbone {_spec.backbone}")
    _check(_spec.loss_type in {"selected", "alternative"}, f"{_spec.exp_id}: loss_type must be 'selected' or 'alternative'")
    if _spec.alias_of:
        _target = EXPERIMENT_REGISTRY[_spec.alias_of]
        _check((_target.backbone, _target.architecture, _target.flags(), _target.loss_type, _target.hp_source) ==
               (_spec.backbone, _spec.architecture, _spec.flags(), _spec.loss_type, _spec.hp_source), f"{_spec.exp_id} must match {_spec.alias_of}")
    if _spec.hp_source:
        _check(_spec.hp_source in EXPERIMENT_REGISTRY and EXPERIMENT_REGISTRY[_spec.hp_source].hp_source is None,
               f"{_spec.exp_id}: hp_source must name an experiment that selects its own hyperparameters")
_SELF_SOURCED = [e for e, s in EXPERIMENT_REGISTRY.items() if not s.alias_of and not s.hp_source]
_check(set(SEARCH_EXPERIMENTS) <= set(_SELF_SOURCED), f"SEARCH_EXPERIMENTS must be among {_SELF_SOURCED}")


def canonical_id(exp_id: str) -> str:
    return EXPERIMENT_REGISTRY[exp_id].alias_of or exp_id


def hyperparameter_root(exp_id: str) -> str:
    """Experiment whose (searched or default) hyperparameters this experiment uses."""
    spec = EXPERIMENT_REGISTRY[canonical_id(exp_id)]
    return spec.hp_source or spec.exp_id


if EXPERIMENTS_TO_RUN is None:
    SELECTED_EXPERIMENTS = [e for e, s in EXPERIMENT_REGISTRY.items()
                            if (RUN_ABLATIONS or s.group != "ablation") and (RUN_SUPPLEMENTARY_LOSS_STUDY or s.group != "supplementary")]
else:
    _unknown = [e for e in EXPERIMENTS_TO_RUN if e not in EXPERIMENT_REGISTRY]
    _check(not _unknown, f"unknown experiment IDs {_unknown}; valid IDs: {list(EXPERIMENT_REGISTRY)}")
    SELECTED_EXPERIMENTS = list(dict.fromkeys(EXPERIMENTS_TO_RUN))
SELECTED_CANONICAL = list(dict.fromkeys(canonical_id(e) for e in SELECTED_EXPERIMENTS))
SEARCH_ROOTS_NEEDED = ([r for r in dict.fromkeys(hyperparameter_root(e) for e in SELECTED_CANONICAL) if r in SEARCH_EXPERIMENTS]
                       if RUN_HYPERPARAMETER_SEARCH else [])
BACKBONES_IN_USE = sorted({EXPERIMENT_REGISTRY[e].backbone for e in SELECTED_CANONICAL + SEARCH_ROOTS_NEEDED})
if "banglabert" in BACKBONES_IN_USE and not NORMALIZER_AVAILABLE:
    raise RuntimeError("BanglaBERT experiments are selected but the official csebuetnlp normalizer is unavailable "
                       f"({NORMALIZER_STATUS}). Enable Internet and re-run Section 2, or set NORMALIZER_WHEEL. "
                       "BanglaBERT is never run without its required normalization.")
EXPERIMENT_TABLE = pd.DataFrame([{**asdict(s), "checkpoint": MODEL_CHECKPOINTS[s.backbone], "hyperparameters_from": hyperparameter_root(s.exp_id),
                                  "selected_this_session": s.exp_id in SELECTED_EXPERIMENTS} for s in EXPERIMENT_REGISTRY.values()])
write_csv(EXPERIMENT_TABLE, DIRS["configs"] / "experiment_registry.csv", stamp=False)
_n_candidates = int(np.prod([len(v) for v in EFFECTIVE["search_space"].values()])) if RUN_HYPERPARAMETER_SEARCH else 0
print(f"Planned this session (completed runs are skipped): {len(SEARCH_ROOTS_NEEDED)} searched experiment(s) x {_n_candidates} "
      f"candidate(s) = {len(SEARCH_ROOTS_NEEDED) * _n_candidates} validation-only search runs (seed {SEARCH_SEED_EFFECTIVE}); "
      f"{len(SELECTED_CANONICAL)} configuration(s) x {len(ACTIVE_SEEDS)} seed(s) = {len(SELECTED_CANONICAL) * len(ACTIVE_SEEDS)} final runs.")
display(EXPERIMENT_TABLE[["exp_id", "group", "backbone", "architecture", "use_task_attention", "use_sarcasm_gate",
                          "use_label_relation_attention", "use_auxiliary_category", "loss_type", "hyperparameters_from", "alias_of",
                          "selected_this_session"]])
