# %% Central configuration
from pathlib import Path
import os, sys, json, hashlib, platform, datetime, shutil, subprocess, importlib, importlib.metadata

CONFIG = {
    "project_name": "CORA-BN",
    "dataset_filename": "Thesis Final Dataset-EXL.xlsx", "sheet_name": "gsheet",
    "seed": 42, "paper_seeds": [42, 123, 2027],
    "train_ratio": 0.70, "validation_ratio": 0.15, "test_ratio": 0.15,
    "max_length": 128, "train_batch_size": 4, "eval_batch_size": 8,
    "gradient_accumulation_steps": 4, "learning_rate": 2e-5,
    "weight_decay": 0.01, "epochs": 5, "warmup_ratio": 0.10,
    "max_grad_norm": 1.0, "dropout": 0.10, "early_stopping_patience": 2,
    "attention_heads": 8, "attention_dropout": 0.10,
    "hard_negative_margin": 0.2, "alpha": 0.3, "beta": 0.2,
    "rationale_temperature": 0.07,
    "run_mode": "standard", "use_mixed_precision": True, "save_checkpoints": True,
    "input_root": "/kaggle/input", "dataset_path": None, "output_root": None,
    "offline": False, "wheel_dir": None, "normalizer_wheel": None,
    "model_paths": {}, "model_revisions": {},
    "resume_from": None, "resume_completed": True, "resume_training": True,
    "run_hyperparameter_search": False, "search_budget": 3,
    "run_ablations": None, "run_option_only": True,
    "run_permutations": True, "permutation_limit": None,
    "run_semantic_counterfactual_training": False,
    "rationale_mode": "exploratory", "rationale_review_csv": None,
    "counterfactual_review_csv": None, "hard_distractor_review_csv": None,
    "near_duplicate_threshold": 0.88,
    "shuffle_options_train": False,
    "gradient_checkpointing": False, "num_workers": 0,
    "bootstrap_samples": 2000, "high_confidence_threshold": 0.80,
    "low_margin_threshold": 0.20,
    "smoke_train_size": 24, "smoke_eval_size": 12,
    "continue_on_error": True, "zip_include_checkpoints": False,
    "run_inference_demo": True,
}
# Optional environment overrides make scripted smoke execution reproducible.
# Edit CONFIG above for normal interactive use. Overrides are exported verbatim.
if os.environ.get("CORA_CONFIG_JSON"):
    CONFIG.update(json.loads(os.environ["CORA_CONFIG_JSON"]))
assert CONFIG["run_mode"] in {"smoke", "standard", "paper"}
assert CONFIG["rationale_mode"] in {"off", "exploratory", "verified"}
assert abs(sum(CONFIG[k] for k in ("train_ratio", "validation_ratio", "test_ratio")) - 1) < 1e-9
assert 0 < CONFIG["near_duplicate_threshold"] <= 1
BACKBONES = {
    "banglabert": "csebuetnlp/banglabert",
    "mbert": "google-bert/bert-base-multilingual-cased",
    "distilbert": "distilbert/distilbert-base-multilingual-cased",
}
base_output = Path(CONFIG["output_root"] or (
    "/kaggle/working/CORA_BN_Results" if Path("/kaggle/working").exists() else "CORA_BN_Results"))
OUT = base_output / "smoke" if CONFIG["run_mode"] == "smoke" else base_output
OUT = OUT.resolve()
for name in ("dataset", "checkpoints", "training_logs", "metrics", "figures", "error_analysis", "reviews", "paper_tables"):
    (OUT / name).mkdir(parents=True, exist_ok=True)

# %% Environment setup and version compatibility
# Keep Kaggle's installed PyTorch/CUDA. Install only absent/incompatible dependencies.
from packaging.specifiers import SpecifierSet
REQUIREMENTS = {
    "transformers": ">=4.44,<5", "accelerate": ">=0.34,<2",
    "pandas": ">=2.0,<3", "numpy": ">=1.24,<3", "scikit-learn": ">=1.3,<2",
    "scipy": ">=1.10,<2", "matplotlib": ">=3.7,<4", "seaborn": ">=0.12,<1",
    "openpyxl": ">=3.1,<4", "tqdm": ">=4.65,<5", "nbformat": ">=5.9,<6",
}
def installed_version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None

torch_version = installed_version("torch")
if torch_version is None:
    raise RuntimeError("PyTorch is missing. Enable a Kaggle GPU runtime, or install the appropriate PyTorch build locally before running.")
if not SpecifierSet(">=2.3,<3").contains(torch_version):
    raise RuntimeError(f"PyTorch {torch_version} is outside the tested API range >=2.3,<3. Select a compatible environment; setup will not replace CUDA.")
missing = [name + bounds for name, bounds in REQUIREMENTS.items()
           if installed_version(name) is None or not SpecifierSet(bounds).contains(installed_version(name))]
pip_args = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
if CONFIG["offline"]:
    if missing and not CONFIG["wheel_dir"]:
        raise RuntimeError(f"Offline dependencies missing: {missing}. Attach matching wheels and set wheel_dir.")
    pip_args += ["--no-index"]
    if CONFIG["wheel_dir"]:
        pip_args += ["--find-links", str(CONFIG["wheel_dir"])]
if missing:
    subprocess.check_call(pip_args + missing)
    importlib.invalidate_caches()
try:
    from normalizer import normalize
    assert isinstance(normalize("আমি বাংলায় লিখি।"), str)
except (ImportError, AttributeError, AssertionError):
    if CONFIG["offline"]:
        if not CONFIG["normalizer_wheel"]:
            raise RuntimeError("Attach a wheel built from https://github.com/csebuetnlp/normalizer plus its dependencies and set normalizer_wheel.")
        source = CONFIG["normalizer_wheel"]
    else:
        source = "git+https://github.com/csebuetnlp/normalizer@d405944dde5ceeacb7c2fd3245ae2a9dea5f35c9"
    subprocess.check_call(pip_args + [source])
    importlib.invalidate_caches()
    from normalizer import normalize
import torch, numpy as np, pandas as pd
from IPython.display import display, Markdown
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
VERSIONS = {name: installed_version(name) for name in ["torch", "normalizer", *REQUIREMENTS]}
NORMALIZER_PROVENANCE = None
try:
    NORMALIZER_PROVENANCE = importlib.metadata.distribution("normalizer").read_text("direct_url.json")
except importlib.metadata.PackageNotFoundError:
    pass
ENVIRONMENT = {"python": sys.version, "platform": platform.platform(), "versions": VERSIONS,
               "cuda": torch.version.cuda, "device": str(DEVICE), "normalizer_source": NORMALIZER_PROVENANCE}
if DEVICE.type == "cuda":
    ENVIRONMENT["gpu"] = torch.cuda.get_device_name(0)
    ENVIRONMENT["gpu_memory_gib"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    capability = torch.cuda.get_device_capability(0)
    ENVIRONMENT["gpu_compute_capability"] = f"{capability[0]}.{capability[1]}"
    ENVIRONMENT["mixed_precision_dtype"] = ("bfloat16" if capability[0] >= 8 else "float16 with gradient scaling") \
        if CONFIG["use_mixed_precision"] else "disabled"
    try:
        # Some PyTorch builds omit kernels for older GPUs (e.g. P100, sm_60). Fail early and clearly.
        probe = torch.ones(8, 8, device=DEVICE)
        float((probe @ probe).sum())
        del probe
    except RuntimeError as error:
        raise RuntimeError(f"The installed PyTorch {torch.__version__} cannot run kernels on {ENVIRONMENT['gpu']} "
                           f"(compute capability {ENVIRONMENT['gpu_compute_capability']}; built for {torch.cuda.get_arch_list()}). "
                           "Select another Kaggle GPU type (e.g. T4) or an environment whose PyTorch supports this GPU.") from error
    print("GPU:", ENVIRONMENT["gpu"], "Memory GiB:", round(ENVIRONMENT["gpu_memory_gib"], 2),
          "Compute capability:", ENVIRONMENT["gpu_compute_capability"], "Mixed precision:", ENVIRONMENT["mixed_precision_dtype"])
else:
    print("CUDA unavailable: CPU supported for tests; full pretrained experiments may be very slow.")
print("Run mode:", CONFIG["run_mode"], "Output:", OUT)
display(pd.Series(VERSIONS, name="installed_version"))
(OUT / "training_logs" / "configuration.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")
(OUT / "environment.json").write_text(json.dumps(ENVIRONMENT, indent=2), encoding="utf-8")
(OUT / "requirements.txt").write_text("\n".join(f"{k}=={v}" for k,v in VERSIONS.items() if v) + "\n", encoding="utf-8")

# %% Import prior artifacts for continuation
if CONFIG["resume_from"]:
    prior = Path(CONFIG["resume_from"]).resolve()
    if not prior.is_dir() or prior == OUT or OUT in prior.parents or prior in OUT.parents:
        raise ValueError("resume_from must be a separate extracted previous output directory.")
    for folder in ("checkpoints",):
        if (prior / folder).exists():
            shutil.copytree(prior / folder, OUT / folder, dirs_exist_ok=True)
    print("Imported checkpoints; fingerprints will validate dataset, split, configuration and annotations.")
