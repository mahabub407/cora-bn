# %% Experiment definitions and comparable training budgets
import copy, traceback, gc, time, itertools, zipfile

def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)

PRIMARY_SPECS = [
    {"id": "banglabert", "backbone": "banglabert", "kind": "standard"},
    {"id": "mbert", "backbone": "mbert", "kind": "standard"},
    {"id": "distilbert", "backbone": "distilbert", "kind": "standard"},
    {"id": "cora_bn", "backbone": "banglabert", "kind": "cora",
     "attention": True, "hard_negative": True, "rationale": CONFIG["rationale_mode"] != "off"},
]
for spec in PRIMARY_SPECS:
    spec.setdefault("attention", False)
    spec.setdefault("hard_negative", False)
    spec.setdefault("rationale", False)
    spec["shuffle_options"] = CONFIG["shuffle_options_train"]
    spec["option_only"] = False
ABLATION_SPECS = [
    {**PRIMARY_SPECS[-1], "id": "a1_attention", "hard_negative": False, "rationale": False},
    {**PRIMARY_SPECS[-1], "id": "a2_hard", "rationale": False},
    {**PRIMARY_SPECS[-1], "id": "a3_rationale", "hard_negative": False},
]
OPTION_ONLY_SPEC = {**PRIMARY_SPECS[0], "id": "option_only", "option_only": True}
RUN_ABLATIONS = (CONFIG["run_mode"] == "paper") if CONFIG["run_ablations"] is None else bool(CONFIG["run_ablations"])
SEEDS = list(CONFIG["paper_seeds"]) if CONFIG["run_mode"] == "paper" else [CONFIG["seed"]]
if CONFIG["seed"] not in SEEDS:
    raise ValueError("The fixed tuning/ablation seed must be in paper_seeds.")
SEEDS = [CONFIG["seed"]] + [s for s in SEEDS if s != CONFIG["seed"]]
HYPERPARAMETER_KEYS = [
    "max_length", "train_batch_size", "eval_batch_size", "gradient_accumulation_steps",
    "learning_rate", "weight_decay", "epochs", "warmup_ratio", "max_grad_norm",
    "dropout", "early_stopping_patience", "attention_heads", "attention_dropout",
    "hard_negative_margin", "alpha", "beta", "rationale_temperature",
    "use_mixed_precision", "gradient_checkpointing",
]
BASE_HP = {k: CONFIG[k] for k in HYPERPARAMETER_KEYS}
WORK_FRAMES = {k: v.copy() for k, v in split_frames.items()}
if CONFIG["run_mode"] == "smoke":
    BASE_HP.update(epochs=1, early_stopping_patience=1)
    for part in WORK_FRAMES:
        limit = CONFIG["smoke_train_size"] if part == "train" else CONFIG["smoke_eval_size"]
        # This subset is identical across all model families and stays inside its original split.
        frame = WORK_FRAMES[part]
        if limit < frame.category.nunique():
            raise ValueError("Smoke subset sizes must include at least one row from each reasoning category.")
        representatives = frame.groupby("category", group_keys=False).sample(n=1, random_state=CONFIG["seed"])
        remaining = frame.drop(representatives.index)
        extra = remaining.sample(n=min(limit - len(representatives), len(remaining)), random_state=CONFIG["seed"])
        WORK_FRAMES[part] = pd.concat([representatives, extra]).sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
    print("SMOKE RUN: small-subset outputs are software checks, not paper results.")

MANIFEST = {
    "project": CONFIG["project_name"], "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "run_mode": CONFIG["run_mode"], "research_results": CONFIG["run_mode"] != "smoke",
    "dataset_report": DATA_REPORT, "split_id": SPLIT_ID, "config": CONFIG,
    "environment": ENVIRONMENT, "backbones": BACKBONES,
    "primary_specs": PRIMARY_SPECS, "expected_primary_seeds": SEEDS,
    "experiments": [], "optional_status": {}, "tests": {},
    "selection_rule": "maximum validation accuracy; tie: minimum validation QA loss; then earlier candidate",
    "test_access": "deferred until all requested training/configuration selection completes",
}
def save_manifest():
    atomic_json(OUT / "experiment_manifest.json", MANIFEST)
save_manifest()

# %% Architecture, masking, gradient and permutation checks
MANIFEST["tests"]["architecture"] = run_architecture_tests()
save_manifest()

# %% Validation-only search, sequential baseline and CORA-BN training
def candidate_hparams(spec):
    if not CONFIG["run_hyperparameter_search"] or CONFIG["run_mode"] == "smoke":
        return [copy.deepcopy(BASE_HP)]
    # Identical candidate count and base LR/dropout schedule for all three baselines.
    candidates = [
        {"learning_rate": 2e-5, "dropout": 0.1},
        {"learning_rate": 1e-5, "dropout": 0.1},
        {"learning_rate": 3e-5, "dropout": 0.2},
        {"learning_rate": 1e-5, "dropout": 0.2},
        {"learning_rate": 2e-5, "dropout": 0.2},
        {"learning_rate": 3e-5, "dropout": 0.1},
    ]
    budget = int(CONFIG["search_budget"])
    if not 1 <= budget <= len(candidates):
        raise ValueError("search_budget must be 1..6 for the predefined comparable search.")
    cora_extra = [
        {}, {"attention_dropout": 0.1, "hard_negative_margin": 0.1, "alpha": 0.2, "beta": 0.1, "rationale_temperature": 0.10},
        {"attention_dropout": 0.2, "hard_negative_margin": 0.3, "alpha": 0.4, "beta": 0.2, "rationale_temperature": 0.05},
        {}, {}, {},
    ]
    return [{**BASE_HP, **candidate, **(cora_extra[i] if spec["kind"] == "cora" else {})}
            for i, candidate in enumerate(candidates[:budget])]

def train_data_for(spec):
    training = WORK_FRAMES["train"].copy()
    # A separate semantic augmentation experiment keeps the primary/ablation data budgets identical.
    if spec.get("semantic_augmentation", False):
        additions = CF_FRAMES["train"].copy()
        if CONFIG["run_mode"] == "smoke":
            additions = additions.head(CONFIG["smoke_train_size"])
        training = pd.concat([training, additions], ignore_index=True)
    return training

def tracked_train(spec, seed, hp, candidate_name):
    run_dir = OUT / "checkpoints" / spec["id"] / f"seed_{seed}" / candidate_name
    event = {"id": spec["id"], "seed": seed, "candidate": candidate_name,
             "spec": spec, "hparams": hp, "run_dir": str(run_dir), "status": "running"}
    MANIFEST["experiments"].append(event)
    save_manifest()
    try:
        record = train_experiment(copy.deepcopy(spec), train_data_for(spec), WORK_FRAMES["validation"],
                                  seed, copy.deepcopy(hp), run_dir)
        record.update(spec=copy.deepcopy(spec), seed=seed, hparams=copy.deepcopy(hp))
        event.update(status="completed", validation_accuracy=record["validation_accuracy"],
                     validation_loss=record["validation_loss"], checkpoint=str(record["checkpoint"]))
        save_manifest()
        return record
    except Exception as error:
        event.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        save_manifest()
        print(f"FAILED {spec['id']} seed={seed}: {error}")
        if not CONFIG["continue_on_error"]:
            raise
        return None
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

selected_records, search_rows, chosen_hparams = [], [], {}
for spec in PRIMARY_SPECS:
    candidates = []
    for candidate_idx, hp in enumerate(candidate_hparams(spec)):
        record = tracked_train(spec, CONFIG["seed"], hp, f"candidate_{candidate_idx:02d}")
        if record is not None:
            candidates.append(record)
            search_rows.append({"model": spec["id"], "candidate": candidate_idx, "seed": CONFIG["seed"],
                                "validation_accuracy": record["validation_accuracy"], "validation_loss": record["validation_loss"],
                                **{k: hp[k] for k in ("learning_rate", "dropout", "alpha", "beta", "hard_negative_margin", "rationale_temperature", "attention_dropout")}})
    if candidates:
        best = sorted(candidates, key=lambda r: (-r["validation_accuracy"], r["validation_loss"]))[0]
        selected_records.append(best)
        chosen_hparams[spec["id"]] = best["hparams"]
        for seed in SEEDS[1:]:
            record = tracked_train(spec, seed, best["hparams"], "selected_configuration")
            if record is not None:
                selected_records.append(record)
if search_rows:
    pd.DataFrame(search_rows).to_csv(OUT / "metrics" / "hyperparameter_validation.csv", index=False)

# %% Controlled ablations and shortcut probe
# A0 and A4 reuse the corresponding primary run only if its hyperparameters equal the
# ablation budget. Under tuning we train fresh controlled A0/A4 as well.
if RUN_ABLATIONS:
    ablation_specs = list(ABLATION_SPECS)
    for base, alias in ((PRIMARY_SPECS[0], "a0_standard"), (PRIMARY_SPECS[-1], "a4_full")):
        if chosen_hparams.get(base["id"]) != BASE_HP:
            ablation_specs.append({**base, "id": alias})
    for spec in ablation_specs:
        record = tracked_train(spec, CONFIG["seed"], BASE_HP, "controlled_ablation")
        if record is not None:
            selected_records.append(record)
    MANIFEST["optional_status"]["ablations"] = "requested; see experiment-level completion/failure"
else:
    MANIFEST["optional_status"]["ablations"] = "disabled; use paper mode or run_ablations=True"
if CONFIG["run_option_only"]:
    record = tracked_train(OPTION_ONLY_SPEC, CONFIG["seed"], chosen_hparams.get("banglabert", BASE_HP), "diagnostic")
    if record is not None:
        selected_records.append(record)
    MANIFEST["optional_status"]["option_only"] = "completed" if record else "failed"
else:
    MANIFEST["optional_status"]["option_only"] = "disabled"
if CONFIG["run_semantic_counterfactual_training"] and len(CF_FRAMES["train"]):
    semantic_spec = {**PRIMARY_SPECS[-1], "id": "cora_bn_semantic", "semantic_augmentation": True}
    record = tracked_train(semantic_spec, CONFIG["seed"], chosen_hparams.get("cora_bn", BASE_HP), "reviewed_augmentation")
    if record is not None:
        selected_records.append(record)
    MANIFEST["optional_status"]["semantic_counterfactual_training"] = "completed" if record else "failed"
else:
    MANIFEST["optional_status"]["semantic_counterfactual_training"] = (
        "unavailable: no approved training examples" if not len(CF_FRAMES["train"]) else "disabled")
MANIFEST["optional_status"]["rationale_supervision"] = {
    "mode": CONFIG["rationale_mode"], "eligible_training_rows": int(WORK_FRAMES["train"]["rationale_eligible"].sum()),
    "verification": "human approved only" if CONFIG["rationale_mode"] == "verified" else "automatically filtered, unverified" if CONFIG["rationale_mode"] == "exploratory" else "disabled",
}
save_manifest()

# %% Freeze selected configurations before accessing test predictions
if not selected_records:
    raise RuntimeError("No experiment completed. Consult experiment_manifest.json for actual failures.")
FROZEN_SELECTION = [{"id": r["spec"]["id"], "seed": r["seed"], "hparams": r["hparams"],
                     "checkpoint": str(r["checkpoint"]), "validation_accuracy": r["validation_accuracy"],
                     "validation_loss": r["validation_loss"]} for r in selected_records]
SELECTION_ID = hashlib.sha256(json.dumps(FROZEN_SELECTION, sort_keys=True, default=str).encode()).hexdigest()
atomic_json(OUT / "selected_configurations.json", {"selection_id": SELECTION_ID, "records": FROZEN_SELECTION})
MANIFEST["selection_id"] = SELECTION_ID
MANIFEST["test_access"] = "selection frozen; locked-test evaluation permitted"
save_manifest()

# %% Locked-test evaluation, option permutations and human-reviewed benchmarks
evaluated = []
for record in selected_records:
    try:
        metrics, predictions, robustness = evaluate_run(record, WORK_FRAMES["test"])
        evaluated.append({"record": record, "metrics": metrics, "predictions": predictions, "robustness": robustness})
        MANIFEST["experiments"].append({"id": record["spec"]["id"], "seed": record["seed"], "stage": "locked_test", "status": "completed"})
    except Exception as error:
        MANIFEST["experiments"].append({"id": record["spec"]["id"], "seed": record["seed"], "stage": "locked_test", "status": "failed", "error": repr(error), "traceback": traceback.format_exc()})
        print("Evaluation failed:", record["spec"]["id"], repr(error))
        if not CONFIG["continue_on_error"]:
            raise
    finally:
        save_manifest()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
if not evaluated:
    raise RuntimeError("No locked-test evaluation completed; see manifest.")

# %% Paper tables, figures, error analysis and statistical summaries
OUTPUT_SUMMARY = export_research_outputs(selected_records, evaluated)
MANIFEST["outputs"] = OUTPUT_SUMMARY
MANIFEST["completed_primary"] = [{"id": e["record"]["spec"]["id"], "seed": e["record"]["seed"]}
                                  for e in evaluated if e["record"]["spec"]["id"] in BACKBONES or e["record"]["spec"]["id"] == "cora_bn"]
MANIFEST["primary_complete"] = len(MANIFEST["completed_primary"]) == 4 * len(SEEDS)
save_manifest()

# %% Reusable inference from saved selected checkpoints
def predict_mcq(question, options, model_name):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must contain text")
    if len(options) != 4 or any(not isinstance(x, str) or not x.strip() for x in options):
        raise ValueError("Supply exactly four nonempty answer strings.")
    aliases = {"BanglaBERT": "banglabert", "mBERT": "mbert", "Multilingual DistilBERT": "distilbert", "CORA-BN": "cora_bn", "CORA-BN (Proposed)": "cora_bn"}
    model_id = aliases.get(model_name, model_name)
    # Select the predefined seed, never the seed with the highest test score.
    choices = [r for r in selected_records if r["spec"]["id"] == model_id and r["seed"] == CONFIG["seed"]]
    if not choices:
        raise ValueError(f"No completed selected checkpoint for {model_name!r} at seed {CONFIG['seed']}")
    record = choices[0]
    model, tokenizer, metadata = load_experiment(record["checkpoint"], device=DEVICE)
    try:
        sample = pd.DataFrame([{"original_row_id": "inference", "question": question, "options": list(options),
                                "label": 0, "category": "unlabeled", "explanation": "", "group_id": "inference", "rationale_eligible": False}])
        # label is a tensor-shape dummy; it has no effect on logits and is not returned as a score.
        output = predict_frame(model, tokenizer, sample, record["spec"]["backbone"], option_only=record["spec"].get("option_only", False))
        probabilities = output["probabilities"][0]
        winner = int(probabilities.argmax())
        return {"model": model_id, "probabilities": {letter: float(p) for letter,p in zip("ABCD", probabilities)},
                "predicted_letter": "ABCD"[winner], "predicted_text": options[winner]}
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if CONFIG["run_inference_demo"]:
    examples = [
        ("বৃষ্টির সময় বাইরে গেলে শুকনো থাকতে কী ব্যবহার করা যায়?", ["ছাতা", "খাতা", "চামচ", "বালিশ"]),
        ("অন্ধকার ঘরে পড়ার জন্য কী করা যায়?", ["বাতি জ্বালানো", "দরজা বন্ধ করা", "কলম রাখা", "জুতা পরা"]),
    ]
    available = next((r["spec"]["id"] for r in selected_records if r["spec"]["id"] == "cora_bn" and r["seed"] == CONFIG["seed"]), None)
    if available:
        for question, options in examples:
            print(question)
            display(predict_mcq(question, options, available))

# %% Final artifact validation and ZIP export
artifact_checks = {}
for filename in ("final_model_comparison.csv", "category_wise_results.csv", "per_seed_results.csv", "robustness_results.csv", "shortcut_bias_results.csv"):
    path = OUT / "metrics" / filename
    artifact_checks[filename] = path.is_file() and path.stat().st_size > 0
for filename in ("main_results_table.tex", "category_results_table.tex"):
    path = OUT / "paper_tables" / filename
    artifact_checks[filename] = path.is_file() and "\\begin{tabular}" in path.read_text(encoding="utf-8")
artifact_checks["figure_exports"] = bool(list((OUT / "figures").glob("*.png"))) and bool(list((OUT / "figures").glob("*.pdf")))
artifact_checks["data_split_isolation"] = all(not set(WORK_FRAMES[a].group_id) & set(WORK_FRAMES[b].group_id)
    for a,b in itertools.combinations(WORK_FRAMES, 2))
artifact_checks["selection_frozen"] = (OUT / "selected_configurations.json").is_file()
MANIFEST["tests"]["artifact_checks"] = artifact_checks
MANIFEST["failed_experiment_events"] = sum(event.get("status") == "failed" for event in MANIFEST["experiments"])
MANIFEST["status"] = ("completed_with_recorded_failures" if MANIFEST["failed_experiment_events"] else "completed") if MANIFEST["primary_complete"] and all(artifact_checks.values()) else "incomplete; inspect manifest"
if not CONFIG["save_checkpoints"]:
    for record in selected_records:
        checkpoint = Path(record["checkpoint"])
        if OUT / "checkpoints" in checkpoint.parents:
            shutil.rmtree(checkpoint)
    MANIFEST["checkpoint_status"] = "selected weights deleted after evaluation/inference because save_checkpoints=False; predict_mcq and continuation require retained weights"
else:
    MANIFEST["checkpoint_status"] = "selected checkpoints retained"
save_manifest()
assert all(artifact_checks.values()), f"Artifact validation failed: {artifact_checks}"
archive_path = OUT.parent / ("CORA_BN_Results_smoke.zip" if CONFIG["run_mode"] == "smoke" else "CORA_BN_Results.zip")
with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(OUT.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        relative = path.relative_to(OUT)
        if relative.parts[0] == "checkpoints" and not CONFIG["zip_include_checkpoints"]:
            continue
        archive.write(path, arcname=str(Path(OUT.name) / relative))
print("Output directory:", OUT)
print("Download archive:", archive_path)
print("Primary configurations complete:", MANIFEST["primary_complete"])
print(MANIFEST["checkpoint_status"])
print("For continuation, retain checkpoint artifacts and use zip_include_checkpoints=True or save the Kaggle output version.")
display(pd.Series(artifact_checks, name="passed"))
