# %% [markdown]
# ## 16. Generic training and validation engine
#
# One engine trains every experiment, so budgets and selection rules are identical by construction:
#
# * **Order of operations per run:** seed → load pretrained encoder → train with AdamW (layer-wise learning-rate decay), warm-up/decay schedule, gradient accumulation (the final partial window is averaged over its actual number of micro-batches), gradient clipping and mixed precision, updating the weight EMA after every optimizer step → after each epoch evaluate the **EMA weights** on validation (loss and **macro-F1 at threshold 0.5**) → keep the best epoch (strict improvement; ties keep the earlier epoch) → early stopping after `EARLY_STOPPING_PATIENCE` epochs without improvement → reload the best weights → predict validation → tune thresholds on validation and **save them** → only then predict the test partition once.
# * **Validation-only hyperparameter search.** Before the final runs of a searched experiment, every candidate of the search space is trained once with the search seed and scored by its best validation macro-F1 (ties: validation micro-F1, then candidate order). Search runs end after the validation evaluation: **they never load or predict the test partition**. The winner is frozen in `configs/selected_hyperparameters.json`, together with every candidate's validation score, before any final run of that experiment starts; the final runs (all seeds) use it unchanged. A1–A5 and S1 reuse E6's frozen selection.
# * **Logs only show validation numbers.** Test metrics are written to disk and first displayed in Section 21.
# * **Resume:** every run (search or final) has a manifest with a configuration fingerprint (dataset hash, split hash, backbone + revision, architecture flags, loss and all hyperparameters, seed, stage, mode). A completed run with the same fingerprint and intact artifacts is skipped; a completed run or frozen selection with a *different* fingerprint stops execution (unless `ALLOW_RERUN_ON_CONFIG_MISMATCH=True`, which archives it first). Interrupted or failed runs restart from epoch 0. Mixed-precision mode and device are recorded but not fingerprinted, so a run can be resumed on another Kaggle GPU.
# * **Failures** (including CUDA out-of-memory) are recorded with the traceback and an actionable message; comparison settings are never changed automatically, and no selection is frozen from an incomplete search.

# %%
RUN_ROOT = DIRS["logs"] / "runs"
OOM_ADVICE = ("CUDA out of memory. Do not change settings for only some experiments. Either set GRADIENT_CHECKPOINTING=True "
              "(same optimisation, not fingerprinted) and re-run, or reduce BATCH_SIZE and raise GRADIENT_ACCUMULATION_STEPS "
              "together (e.g. 4 and 4 keeps the effective batch of 16) in a fresh OUTPUT_ROOT so all runs share the new setting.")
SELECTION_FILE = DIRS["configs"] / "selected_hyperparameters.json"
SEARCH_RESULTS_FILE = DIRS["configs"] / "hyperparameter_search_results.csv"
SELECTION_RULE = "max validation macro-F1@0.5 at the best epoch; ties -> validation micro-F1@0.5 -> earlier candidate"
LOSS_TAGS = {"weighted_bce": "wbce", "bce": "bce", "asymmetric": "asl"}


class SearchIncompleteError(RuntimeError):
    """Raised when a hyperparameter search has failed candidates; nothing is frozen from a partial search."""


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def hp_tag(hp: Dict[str, Any]) -> str:
    """Short, file-name-safe label of the searched hyperparameters (e.g. 'lr3e-05_wbce')."""
    parts = []
    for key in EFFECTIVE["search_space"]:
        value = hp[key]
        if key == "loss_type":
            parts.append(LOSS_TAGS.get(value, str(value)))
        elif key == "encoder_learning_rate":
            parts.append(f"lr{value:g}")
        elif key == "ema_decay":
            parts.append(f"ema{value:g}" if value else "noema")
        else:
            parts.append(f"{''.join(w[0] for w in key.split('_'))}{value:g}")
    return "_".join(parts) or "default"


def search_candidates() -> List[Dict[str, Any]]:
    space = EFFECTIVE["search_space"]
    keys = list(space)
    return [{**BASE_HYPERPARAMETERS, **dict(zip(keys, values))} for values in itertools.product(*(space[k] for k in keys))]


def alternative_loss(loss_type: str) -> str:
    return "bce" if loss_type != "bce" else "weighted_bce"


def run_name(exp_id: str, seed: int) -> str:
    return f"{exp_id}_seed{seed}"


def search_run_name(exp_id: str, hp: Dict[str, Any], seed: int) -> str:
    return f"{exp_id}_search_{hp_tag(hp)}_seed{seed}"


def run_paths(name: str) -> Dict[str, Path]:
    return {"dir": RUN_ROOT / name, "manifest": RUN_ROOT / name / "run_manifest.json", "history": RUN_ROOT / name / "history.csv",
            "thresholds": DIRS["configs"] / f"{name}_thresholds.json",
            "val_predictions": DIRS["predictions"] / f"{name}_val.csv", "test_predictions": DIRS["predictions"] / f"{name}_test.csv",
            "metrics": DIRS["metrics"] / f"{name}_metrics.json", "checkpoint": DIRS["checkpoints"] / name}


def run_fingerprint(spec: ExperimentSpec, seed: int, hp: Dict[str, Any], stage: str = "final") -> Tuple[str, Dict[str, Any]]:
    src = model_source(spec.backbone)
    loss_type = hp["loss_type"]
    payload = {
        "pipeline_version": PIPELINE_VERSION, "run_mode": RUN_MODE, "result_stamp": RESULT_STAMP, "stage": stage,
        "dataset_sha256": DATASET_SHA256, "split_hash": SPLIT_HASH, "active_split_sizes": ACTIVE_SPLIT_SIZES,
        "placeholder_policy": PLACEHOLDER_POLICY, "backbone": spec.backbone, "checkpoint": MODEL_CHECKPOINTS[spec.backbone],
        "revision": src["revision"], "model_source_kind": src["kind"], "local_path": src["source"] if src["kind"] == "local_path" else None,
        "architecture": spec.architecture, "flags": spec.flags(), "loss_type": loss_type, "seed": seed,
        "hyperparameters": {
            **{key: hp[key] for key in HP_KEYS},
            "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS, "epochs": EFFECTIVE["epochs"],
            "max_train_batches": EFFECTIVE["max_train_batches"], "patience": EARLY_STOPPING_PATIENCE,
            "min_delta": EARLY_STOPPING_MIN_DELTA, "max_grad_norm": MAX_GRAD_NORM,
            "category_loss_weight": CATEGORY_LOSS_WEIGHT if spec.architecture == "sacr" and spec.use_auxiliary_category else None,
            "sarcasm_prelim_loss_weight": SARCASM_PRELIM_LOSS_WEIGHT if spec.architecture == "sacr" and spec.use_sarcasm_gate else None,
            "pos_weight": POS_WEIGHT.tolist() if loss_type == "weighted_bce" else None,
            "pos_weight_cap": POS_WEIGHT_CAP if loss_type == "weighted_bce" else None,
            "asl": [ASL_GAMMA_NEG, ASL_GAMMA_POS, ASL_CLIP] if loss_type == "asymmetric" else None,
            "task_attention_dim": TASK_ATTENTION_DIM if spec.architecture == "sacr" else None,
            "relation_heads": RELATION_ATTENTION_HEADS if spec.architecture == "sacr" and spec.use_label_relation_attention else None,
            "default_threshold": DEFAULT_THRESHOLD,
            "threshold_grid": THRESHOLD_GRID if TUNE_THRESHOLDS and stage == "final" else None,
            "deterministic": DETERMINISTIC,
        },
    }
    return sha256_text(json.dumps(payload, sort_keys=True, default=json_default))[:20], payload


def keep_checkpoint(spec: ExperimentSpec, seed: int) -> bool:
    if CHECKPOINT_POLICY == "all":
        return True
    if CHECKPOINT_POLICY == "reference_all":
        return seed == REF_SEED
    if CHECKPOINT_POLICY == "reference_primary":
        return seed == REF_SEED and spec.exp_id in ("E3", "E6")
    return False


def required_artifacts(name: str, stage: str = "final") -> List[Path]:
    paths = run_paths(name)
    keys = ("manifest", "history", "metrics") if stage == "search" else (
        "manifest", "history", "thresholds", "val_predictions", "test_predictions", "metrics")
    return [paths[k] for k in keys]


def archive_run(name: str, reason: str) -> Optional[Path]:
    paths = run_paths(name)
    existing = [p for k, p in paths.items() if k != "manifest" and p.exists()]
    if not existing:
        return None
    target = RUN_ROOT / "_archived" / f"{name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    for path in existing:
        shutil.move(str(path), str(target / path.name))
    (target / "ARCHIVE_REASON.txt").write_text(reason + "\n", encoding="utf-8")
    return target


def existing_run_state(name: str, fingerprint: str, stage: str = "final") -> Tuple[str, Optional[Dict[str, Any]]]:
    manifest_path = run_paths(name)["manifest"]
    if not manifest_path.is_file():
        return "new", None
    previous = read_json(manifest_path)
    if previous.get("fingerprint") != fingerprint:
        if previous.get("status") == "completed" and not ALLOW_RERUN_ON_CONFIG_MISMATCH:
            raise RuntimeError(
                f"Run {name} was already completed with a different configuration (fingerprint {previous.get('fingerprint')} "
                f"vs {fingerprint}). Completed results are never overwritten silently. Restore the original settings, use a new "
                "OUTPUT_ROOT, or set ALLOW_RERUN_ON_CONFIG_MISMATCH=True to archive and retrain it.")
        return "rerun", previous
    if previous.get("status") == "completed" and all(p.exists() for p in required_artifacts(name, stage)):
        return "skip", previous
    return "rerun", previous


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def is_out_of_memory(exc: BaseException) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    return (oom_type is not None and isinstance(exc, oom_type)) or "out of memory" in str(exc).lower()


def to_device(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.to(DEVICE, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, scaler, epoch: int, max_batches: Optional[int], desc: str,
                    ema: Optional[WeightEMA] = None) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    n_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    accumulation = GRADIENT_ACCUMULATION_STEPS
    sums = collections.defaultdict(float)
    examples = optimizer_steps = 0
    grad_norms = []
    progress = tqdm(enumerate(loader), total=n_batches, desc=f"{desc} | epoch {epoch}", leave=False, dynamic_ncols=True)
    for step, batch in progress:
        if step >= n_batches:
            break
        window_start = (step // accumulation) * accumulation
        window_size = min(accumulation, n_batches - window_start)
        batch = to_device(batch)
        with autocast_context():
            outputs = model(batch["input_ids"], batch["attention_mask"])
        losses = loss_fn(outputs, batch["labels"], batch["category_labels"])
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}, batch {step} ({desc}). "
                                     "Check learning rates; MIXED_PRECISION='off' isolates FP16 overflow.")
        scaler.scale(losses["total"] / window_size).backward()
        if step - window_start + 1 == window_size:
            scaler.unscale_(optimizer)
            grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
            if ema is not None:
                ema.update(model)
        size = batch["labels"].shape[0]
        examples += size
        for key in ("total", "main", "category", "sarcasm_prelim"):
            sums[key] += float(losses[key].detach()) * size
        if step % 20 == 0:
            progress.set_postfix(loss=f"{sums['total'] / examples:.4f}")
    progress.close()
    stats = {f"train_loss_{k}": v / max(1, examples) for k, v in sums.items()}
    stats.update({"train_examples": examples, "optimizer_steps": optimizer_steps,
                  "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else float("nan")})
    return stats


@torch.no_grad()
def predict(model, loader, loss_fn=None, collect_details: bool = False, desc: str = "predict") -> Dict[str, Any]:
    """Probabilities and losses for one partition. Never uses labels in the forward pass."""
    model.eval()
    store = collections.defaultdict(list)
    sums = collections.defaultdict(float)
    count = 0
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        batch = to_device(batch)
        with autocast_context():
            outputs = model(batch["input_ids"], batch["attention_mask"], return_details=collect_details)
        store["logits"].append(outputs["logits"].float().cpu())
        if outputs.get("category_logits") is not None:
            store["category_logits"].append(outputs["category_logits"].float().cpu())
        if outputs.get("sarcasm_prelim_logits") is not None:
            store["prelim"].append(torch.sigmoid(outputs["sarcasm_prelim_logits"].float()).cpu())
        if collect_details:
            if outputs.get("relation_attention") is not None:
                store["relation"].append(outputs["relation_attention"].float().mean(dim=1).cpu())     # [B, 5, 5] (heads averaged)
            if outputs.get("gates") is not None:
                store["gates"].append(outputs["gates"].float().mean(dim=-1).cpu())                   # [B, 4] (mean over dims)
        store["labels"].append(batch["labels"].cpu())
        store["category_labels"].append(batch["category_labels"].cpu())
        store["row_uid"].append(batch["row_uid"].cpu())
        if loss_fn is not None:
            losses = loss_fn(outputs, batch["labels"], batch["category_labels"])
            size = batch["labels"].shape[0]
            for key in ("total", "main", "category", "sarcasm_prelim"):
                sums[key] += float(losses[key]) * size
        count += batch["labels"].shape[0]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    logits = torch.cat(store["logits"]).numpy()
    result = {"logits": logits, "probs": 1.0 / (1.0 + np.exp(-logits)), "labels": torch.cat(store["labels"]).numpy().astype(int),
              "category_labels": torch.cat(store["category_labels"]).numpy(), "row_uid": torch.cat(store["row_uid"]).numpy(),
              "n": count, "seconds": elapsed, "losses": {k: v / max(1, count) for k, v in sums.items()}}
    if store["category_logits"]:
        result["category_probs"] = torch.softmax(torch.cat(store["category_logits"]), dim=-1).numpy()
    if store["prelim"]:
        result["sarcasm_prelim_prob"] = torch.cat(store["prelim"]).numpy()
    if store["relation"]:
        result["relation_attention"] = torch.cat(store["relation"]).numpy()
    if store["gates"]:
        result["gate_means"] = torch.cat(store["gates"]).numpy()
    return result


def prediction_frame(pred: Dict[str, Any], split: str, thresholds: Dict[str, float]) -> pd.DataFrame:
    meta = DF.set_index("row_uid").loc[pred["row_uid"], [ID_COLUMN]]
    frame = pd.DataFrame({"row_uid": pred["row_uid"], "meme_id": meta[ID_COLUMN].to_numpy(), "split": split})
    for k, label in enumerate(LABEL_COLUMNS):
        frame[f"y_{label}"] = pred["labels"][:, k]
        frame[f"p_{label}"] = pred["probs"][:, k]
        frame[f"pred05_{label}"] = (pred["probs"][:, k] >= DEFAULT_THRESHOLD).astype(int)
        frame[f"predtuned_{label}"] = (pred["probs"][:, k] >= thresholds[label]).astype(int)
    frame["category_true"] = [ID_TO_CATEGORY.get(int(c), "missing") for c in pred["category_labels"]]
    if "category_probs" in pred:
        frame["category_pred"] = [ID_TO_CATEGORY[int(c)] for c in pred["category_probs"].argmax(1)]
        for j, name in enumerate(CATEGORY_NAMES):
            frame[f"pcat_{name}"] = pred["category_probs"][:, j]
    if "sarcasm_prelim_prob" in pred:
        frame["sarcasm_prelim_prob"] = pred["sarcasm_prelim_prob"]
    if "gate_means" in pred:
        for j, label in enumerate([l for l in LABEL_COLUMNS if l != "sarcasm"]):
            frame[f"gate_mean_{label}"] = pred["gate_means"][:, j]
    if "relation_attention" in pred:
        for a, src in enumerate(LABEL_COLUMNS):
            for b, dst in enumerate(LABEL_COLUMNS):
                if a != b:
                    frame[f"rel_{src}__from__{dst}"] = pred["relation_attention"][:, a, b]
    return frame


def save_checkpoint(model, spec: ExperimentSpec, seed: int, name: str, extra: Dict[str, Any]) -> Path:
    folder = run_paths(name)["checkpoint"]
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, folder / "model_state.pt")
    model.encoder.config.save_pretrained(folder / "encoder_config")
    get_tokenizer(spec.backbone).save_pretrained(folder / "tokenizer")
    write_json(folder / "checkpoint_info.json", {"experiment": spec.exp_id, "spec": asdict(spec), "seed": seed, **extra,
                                                 "reload": "build_model(spec, AutoModel.from_config(encoder_config)) + load_state_dict"})
    return folder


def load_checkpoint(name: str) -> Tuple[nn.Module, ExperimentSpec]:
    folder = run_paths(name)["checkpoint"]
    info = read_json(folder / "checkpoint_info.json")
    spec = ExperimentSpec(**info["spec"])
    encoder = AutoModel.from_config(AutoConfig.from_pretrained(folder / "encoder_config"))
    model = build_model(spec, encoder)
    state = torch.load(folder / "model_state.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(DEVICE).eval(), spec


def train_and_evaluate(spec: ExperimentSpec, seed: int, name: str, paths: Dict[str, Path], hp: Dict[str, Any],
                       stage: str = "final") -> Dict[str, Any]:
    set_global_seed(seed, DETERMINISTIC)
    datasets = get_tokenized_splits(spec.backbone)
    train_loader = make_loader(datasets["train"], BATCH_SIZE, True, spec.backbone, seed)
    val_loader = make_loader(datasets["val"], EVAL_BATCH_SIZE, False, spec.backbone)
    set_global_seed(seed, DETERMINISTIC)  # identical head initialisation regardless of loader construction
    encoder, loading = load_pretrained_encoder(spec.backbone)
    model = build_model(spec, encoder, dropout=hp["dropout"])
    if GRADIENT_CHECKPOINTING:
        model.encoder.gradient_checkpointing_enable()
    model.to(DEVICE)
    parameters = count_parameters(model)
    loss_fn = MultiTaskLoss(spec, POS_WEIGHT, hp["loss_type"]).to(DEVICE)
    optimizer = build_optimizer(model, hp)
    batches_per_epoch = len(train_loader) if EFFECTIVE["max_train_batches"] is None else min(len(train_loader), EFFECTIVE["max_train_batches"])
    steps_per_epoch = math.ceil(batches_per_epoch / GRADIENT_ACCUMULATION_STEPS)
    total_steps = steps_per_epoch * EFFECTIVE["epochs"]
    scheduler, warmup_steps = build_linear_warmup_scheduler(optimizer, total_steps, hp["warmup_ratio"])
    scaler = make_grad_scaler()
    ema = WeightEMA(model, hp["ema_decay"]) if hp["ema_decay"] else None
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history, best_state, best_val = [], None, None
    best_score, best_epoch, stale = -float("inf"), None, 0
    for epoch in range(1, EFFECTIVE["epochs"] + 1):
        started = time.perf_counter()
        stats = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, scaler, epoch, EFFECTIVE["max_train_batches"], name, ema)
        train_seconds = time.perf_counter() - started
        if ema is not None:
            ema.swap_in(model)   # evaluate (and checkpoint) the averaged weights
        val = predict(model, val_loader, loss_fn, desc=f"{name} | validation")
        val_full = compute_multilabel_metrics(val["labels"], val["probs"], DEFAULT_THRESHOLD)
        val_metrics = val_full["aggregate"]
        improved = val_metrics["macro_f1"] > best_score + EARLY_STOPPING_MIN_DELTA
        if improved:
            best_score, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            best_val = {"metrics": val_full, "losses": val["losses"]}
        else:
            stale += 1
        if ema is not None:
            ema.swap_out(model)
        encoder_lrs = [g["lr"] for g in optimizer.param_groups if g["name"].startswith("encoder")]
        row = {"epoch": epoch, **stats, "val_loss_total": val["losses"].get("total"), "val_loss_main": val["losses"].get("main"),
               "val_loss_category": val["losses"].get("category"), "val_loss_sarcasm_prelim": val["losses"].get("sarcasm_prelim"),
               "val_macro_f1@0.5": val_metrics["macro_f1"], "val_micro_f1@0.5": val_metrics["micro_f1"],
               "lr_encoder_top": max(encoder_lrs) if encoder_lrs else None,
               "lr_head": next((g["lr"] for g in optimizer.param_groups if g["name"].startswith("head")), None),
               "evaluated_weights": "ema" if ema is not None else "raw", "train_seconds": train_seconds, "val_seconds": val["seconds"],
               "improved": improved, "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == "cuda" else None}
        history.append(row)
        write_csv(pd.DataFrame(history), paths["history"])
        log(f"  {name} epoch {epoch}: train loss {stats['train_loss_total']:.4f} | val loss {val['losses']['total']:.4f} | "
            f"val macro-F1@0.5 {val_metrics['macro_f1']:.4f}{' *' if improved else ''} | {train_seconds:.0f}s")
        if stale >= EARLY_STOPPING_PATIENCE:
            log(f"  {name}: early stopping after epoch {epoch} (best epoch {best_epoch}).")
            break
    epoch_seconds = [h["train_seconds"] for h in history]
    result = {
        "stage": stage, "hyperparameters": hp, "hyperparameter_tag": hp_tag(hp), "best_epoch": best_epoch,
        "epochs_completed": len(history), "early_stopped": len(history) < EFFECTIVE["epochs"], "best_val_macro_f1@0.5": best_score,
        "best_val_micro_f1@0.5": best_val["metrics"]["aggregate"]["micro_f1"], "parameters": parameters, "encoder_loading": loading,
        "planned_optimizer_steps": total_steps, "warmup_steps": warmup_steps, "batches_per_epoch": batches_per_epoch,
        "mean_train_seconds_per_epoch": float(np.mean(epoch_seconds)),
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == "cuda" else None,
    }
    if stage == "search":   # validation-only: the test partition is neither loaded nor predicted
        write_json(paths["metrics"], {"run": name, "experiment": spec.exp_id, "seed": seed, "stage": "search", "result_type": RESULT_STAMP,
                                      "hyperparameters": hp, "best_epoch": best_epoch, "selection": "validation macro-F1 at threshold 0.5",
                                      "validation": {"default_threshold": best_val["metrics"], "losses": best_val["losses"]},
                                      "test_evaluated": False})
        del model, optimizer, scheduler, scaler, best_state, encoder, ema
        return {**result, "test_evaluated": False, "artifacts": {k: str(paths[k]) for k in ("manifest", "history", "metrics")}}
    model.load_state_dict(best_state)
    is_sacr = spec.architecture == "sacr"
    val_final = predict(model, val_loader, loss_fn, collect_details=is_sacr, desc=f"{name} | validation (selected)")
    thresholds = tune_thresholds(val_final["labels"], val_final["probs"]) if TUNE_THRESHOLDS else None
    threshold_values = {l: (thresholds[l]["threshold"] if thresholds else DEFAULT_THRESHOLD) for l in LABEL_COLUMNS}
    write_json(paths["thresholds"], {"run": name, "selected_on": "validation", "frozen_at_utc": utc_now(), "thresholds": threshold_values,
                                     "grid": THRESHOLD_GRID, "rule": "predict positive if probability >= threshold",
                                     "tie_break": "highest validation F1; ties -> closest to 0.5; then the lower threshold",
                                     "details": thresholds})
    # ---- Locked test evaluation: the checkpoint and thresholds above are final and saved before this point ----
    test_loader = make_loader(datasets["test"], EVAL_BATCH_SIZE, False, spec.backbone)
    test_evaluated_at = utc_now()
    test_final = predict(model, test_loader, loss_fn, collect_details=is_sacr, desc=f"{name} | test (locked)")
    metrics = {"run": name, "experiment": spec.exp_id, "seed": seed, "stage": "final", "result_type": RESULT_STAMP,
               "hyperparameters": hp, "best_epoch": best_epoch, "selection": "validation macro-F1 at threshold 0.5",
               "thresholds": threshold_values, "test_evaluated": True}
    for split, pred in [("validation", val_final), ("test", test_final)]:
        metrics[split] = {"default_threshold": compute_multilabel_metrics(pred["labels"], pred["probs"], DEFAULT_THRESHOLD),
                          "tuned_thresholds": compute_multilabel_metrics(pred["labels"], pred["probs"], threshold_values),
                          "losses": pred["losses"], "n": pred["n"]}
        if "category_probs" in pred:
            metrics[split]["category"] = compute_category_metrics(pred["category_labels"], pred["category_probs"])
    write_json(paths["metrics"], metrics)
    write_csv(prediction_frame(val_final, "val", threshold_values), paths["val_predictions"])
    write_csv(prediction_frame(test_final, "test", threshold_values), paths["test_predictions"])
    result.update({
        "test_evaluated": True, "test_inference_seconds": test_final["seconds"],
        "test_inference_ms_per_example": 1000 * test_final["seconds"] / max(1, test_final["n"]), "inference_batch_size": EVAL_BATCH_SIZE,
        "thresholds_frozen_before_test": True, "test_evaluated_at_utc": test_evaluated_at,
        "artifacts": {k: str(p) for k, p in paths.items() if k != "dir"},
    })
    if keep_checkpoint(spec, seed):
        result["checkpoint_dir"] = str(save_checkpoint(model, spec, seed, name, {"best_epoch": best_epoch, "split_hash": SPLIT_HASH,
                                                                                    "thresholds": threshold_values, "hyperparameters": hp}))
    del model, optimizer, scheduler, scaler, best_state, encoder, ema
    return result


def execute_run(spec: ExperimentSpec, seed: int, hp: Dict[str, Any], stage: str = "final") -> Dict[str, Any]:
    name = run_name(spec.exp_id, seed) if stage == "final" else search_run_name(spec.exp_id, hp, seed)
    paths = run_paths(name)
    fingerprint, payload = run_fingerprint(spec, seed, hp, stage)
    state, previous = existing_run_state(name, fingerprint, stage)
    if state == "skip":
        log(f"[skip] {name}: completed earlier with identical configuration (fingerprint {fingerprint}).")
        return previous
    if state == "rerun" and previous is not None:
        archived = archive_run(name, f"previous status {previous.get('status')}; fingerprint {previous.get('fingerprint')} -> {fingerprint}")
        log(f"[rerun] {name}: previous attempt ({previous.get('status')}) archived to {archived}.")
    paths["dir"].mkdir(parents=True, exist_ok=True)
    manifest = {"run": name, "stage": stage, "experiment": spec.exp_id, "description": spec.description, "group": spec.group,
                "backbone": spec.backbone, "checkpoint_id": MODEL_CHECKPOINTS[spec.backbone], "seed": seed,
                "hyperparameters": hp, "hyperparameter_tag": hp_tag(hp),
                "fingerprint": fingerprint, "configuration": payload, "status": "running", "started_at_utc": utc_now(),
                "result_type": RESULT_STAMP, "split_hash": SPLIT_HASH, "dataset_sha256": DATASET_SHA256,
                "device": str(DEVICE), "gpu": GPU_INFO.get("gpu_name"), "amp_dtype": str(AMP_DTYPE),
                "gradient_checkpointing": GRADIENT_CHECKPOINTING, "torch": torch.__version__, "transformers": transformers.__version__}
    write_json(paths["manifest"], manifest)
    log(f"[{'search' if stage == 'search' else 'train'}] {name}: {spec.description} | {MODEL_CHECKPOINTS[spec.backbone]} | "
        f"seed {seed} | {hp_tag(hp)}")
    started = time.perf_counter()
    try:
        manifest.update(train_and_evaluate(spec, seed, name, paths, hp, stage))
        manifest["status"] = "completed"
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except Exception as exc:  # recorded, reported and (by default) the schedule continues
        manifest["status"] = "failed_oom" if is_out_of_memory(exc) else "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["traceback"] = traceback.format_exc()
        manifest["action"] = OOM_ADVICE if manifest["status"] == "failed_oom" else "Inspect the traceback; the run will be retried on re-execution."
        log(f"[FAILED] {name}: {manifest['error']}\n  -> {manifest['action']}")
        if STOP_ON_FAILURE:
            raise
    finally:
        manifest["finished_at_utc"] = utc_now()
        manifest["wall_seconds"] = time.perf_counter() - started
        write_json(paths["manifest"], manifest)
        release_memory()
    return manifest


RUN_MANIFESTS: Dict[str, Dict[str, Any]] = {}
SEARCH_MANIFESTS: Dict[str, Dict[str, Any]] = {}


def load_selections() -> Dict[str, Any]:
    return read_json(SELECTION_FILE) if SELECTION_FILE.is_file() else {}


def search_fingerprint(exp_id: str) -> str:
    spec = EXPERIMENT_REGISTRY[exp_id]
    candidates = [run_fingerprint(spec, SEARCH_SEED_EFFECTIVE, hp, "search")[0] for hp in search_candidates()]
    return sha256_text(json.dumps({"candidates": candidates, "rule": SELECTION_RULE}))[:20]


def frozen_selection(exp_id: str) -> Optional[Dict[str, Any]]:
    entry = load_selections().get(exp_id)
    if entry is None:
        return None
    current = search_fingerprint(exp_id)
    if entry.get("search_fingerprint") != current:
        if not ALLOW_RERUN_ON_CONFIG_MISMATCH:
            raise RuntimeError(
                f"The frozen hyperparameter selection for {exp_id} was made with a different configuration (search fingerprint "
                f"{entry.get('search_fingerprint')} vs {current}). Restore the original settings, use a new OUTPUT_ROOT, or set "
                "ALLOW_RERUN_ON_CONFIG_MISMATCH=True to repeat the search.")
        return None
    return entry


def search_results_frame() -> pd.DataFrame:
    rows = []
    for exp_id, entry in load_selections().items():
        for row in entry["candidates"]:
            rows.append({**row, "selected": row["tag"] == entry["tag"], "frozen_at_utc": entry["frozen_at_utc"]})
    return pd.DataFrame(rows)


def run_hyperparameter_search(exp_id: str) -> Dict[str, Any]:
    spec = EXPERIMENT_REGISTRY[exp_id]
    candidates = search_candidates()
    log(f"[search] {exp_id}: {len(candidates)} candidate(s) with seed {SEARCH_SEED_EFFECTIVE}; selected on validation only "
        f"({SELECTION_RULE}).")
    rows = []
    for order, hp in enumerate(candidates):
        manifest = execute_run(spec, SEARCH_SEED_EFFECTIVE, hp, stage="search")
        SEARCH_MANIFESTS[manifest["run"]] = manifest
        rows.append({"experiment": exp_id, "candidate": order, "tag": hp_tag(hp), **{k: hp[k] for k in EFFECTIVE["search_space"]},
                     "status": manifest["status"], "best_epoch": manifest.get("best_epoch"),
                     "val_macro_f1@0.5": manifest.get("best_val_macro_f1@0.5"), "val_micro_f1@0.5": manifest.get("best_val_micro_f1@0.5"),
                     "run": manifest["run"]})
    failed = [r["tag"] for r in rows if r["status"] != "completed"]
    if failed:
        raise SearchIncompleteError(f"Hyperparameter search for {exp_id} is incomplete (failed: {failed}); no selection is frozen "
                                    "from a partial search. Fix the failure (see the run manifests) and re-run; completed candidates are skipped.")
    best = max(rows, key=lambda r: (r["val_macro_f1@0.5"], r["val_micro_f1@0.5"], -r["candidate"]))
    selections = load_selections()
    selections[exp_id] = {"hyperparameters": candidates[best["candidate"]], "tag": best["tag"], "search_seed": SEARCH_SEED_EFFECTIVE,
                          "selection_rule": SELECTION_RULE, "search_fingerprint": search_fingerprint(exp_id),
                          "frozen_at_utc": utc_now(), "test_partition_used": False, "candidates": rows}
    write_json(SELECTION_FILE, selections)
    write_csv(search_results_frame(), SEARCH_RESULTS_FILE)
    log(f"[search] {exp_id}: selected {best['tag']} (validation macro-F1@0.5 {best['val_macro_f1@0.5']:.4f}); frozen before any final run.")
    return selections[exp_id]


def resolve_hyperparameters(exp_id: str, allow_search: bool = True) -> Optional[Dict[str, Any]]:
    """Hyperparameters of an experiment: its frozen validation selection, E6's for A1-A5/S1, or the defaults."""
    canonical = canonical_id(exp_id)
    spec = EXPERIMENT_REGISTRY[canonical]
    root = hyperparameter_root(canonical)
    if root != canonical:
        hp = resolve_hyperparameters(root, allow_search)
        if hp is None:
            return None
        hp = dict(hp)
    elif RUN_HYPERPARAMETER_SEARCH and canonical in SEARCH_EXPERIMENTS:
        entry = frozen_selection(canonical)
        if entry is None:
            if not allow_search:
                return None
            entry = run_hyperparameter_search(canonical)
        hp = dict(entry["hyperparameters"])
    else:
        hp = dict(BASE_HYPERPARAMETERS)
    if spec.loss_type == "alternative":
        hp["loss_type"] = alternative_loss(hp["loss_type"])
    return hp


def run_experiments(exp_ids: Sequence[str], seeds: Optional[Sequence[int]] = None) -> pd.DataFrame:
    """Validation-only search (if needed), then final runs for the selected seeds; returns a validation-only status table."""
    seeds = list(ACTIVE_SEEDS if seeds is None else seeds)
    rows, searched = [], []
    for exp_id in dict.fromkeys(canonical_id(e) for e in exp_ids):
        if exp_id not in SELECTED_CANONICAL:
            rows.append({"run": exp_id, "status": "not selected this session"})
            continue
        try:
            hp = resolve_hyperparameters(exp_id)
        except SearchIncompleteError as exc:
            log(f"[FAILED] {exc}")
            rows.append({"run": exp_id, "status": "hyperparameter search incomplete", "error": str(exc)})
            if STOP_ON_FAILURE:
                raise
            continue
        searched.append(hyperparameter_root(exp_id))
        for seed in seeds:
            manifest = execute_run(EXPERIMENT_REGISTRY[exp_id], seed, hp, "final")
            RUN_MANIFESTS[manifest["run"]] = manifest
            rows.append({"run": manifest["run"], "status": manifest["status"], "hyperparameters": hp_tag(hp),
                         "best_epoch": manifest.get("best_epoch"), "epochs_completed": manifest.get("epochs_completed"),
                         "best_val_macro_f1@0.5": manifest.get("best_val_macro_f1@0.5"),
                         "wall_minutes": (manifest.get("wall_seconds") or 0) / 60, "error": manifest.get("error", "")})
    search_table = search_results_frame()
    if len(search_table):
        shown = search_table[search_table["experiment"].isin(searched)]
        if len(shown):
            print("Validation-only hyperparameter search (selected = frozen setting):")
            display(shown.drop(columns=["run", "frozen_at_utc"]))
    table = pd.DataFrame(rows)
    display(table)
    return table

# %% [markdown]
# ## 17. Evaluation metrics and threshold calibration
#
# **Per label** (binary, positive class = 1): accuracy, precision, recall, F1, specificity, positive/negative support, confusion counts, ROC-AUC (only when both classes are present) and average precision (only when positives exist). Undefined precision/recall/F1 (zero denominator) are reported as 0, matching scikit-learn's `zero_division=0`.
#
# **Aggregate (five-label multi-label problem):** macro-F1 (primary; unweighted mean of the five F1s), micro-F1 (pooled TP/FP/FN), weighted-F1 (weights = positive support), sample-wise F1 (per meme; a meme with no true and no predicted positive labels counts as a perfect match, F1 = 1), exact-match (subset) accuracy, Hamming loss, mean label accuracy (= 1 − Hamming loss), macro precision/recall, macro ROC-AUC and macro AP over defined labels. The nine-way auxiliary category task is evaluated separately with multiclass accuracy, macro-F1 and per-category precision/recall/F1 — the two problems are never mixed.
#
# **Thresholds.** Checkpoint selection always uses 0.5. Optional per-label thresholds are searched on the grid 0.10–0.90 (step 0.05) using **validation predictions of the selected checkpoint only**; ties in validation F1 are broken towards 0.5, then towards the lower threshold. Thresholds are saved before the test partition is evaluated, then applied unchanged. Both default-threshold and tuned-threshold results are reported.

# %%
def _as_threshold_vector(thresholds) -> np.ndarray:
    if isinstance(thresholds, dict):
        return np.array([float(thresholds[label]) for label in LABEL_COLUMNS])
    vector = np.asarray(thresholds, dtype=float)
    return np.full(len(LABEL_COLUMNS), float(vector)) if vector.ndim == 0 else vector


def binary_f1_from_counts(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1e-300), 0.0)


def compute_multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds) -> Dict[str, Any]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape or y_true.ndim != 2 or y_true.shape[1] != len(LABEL_COLUMNS):
        raise ValueError(f"expected [N, {len(LABEL_COLUMNS)}] arrays, got {y_true.shape} and {y_prob.shape}")
    t = _as_threshold_vector(thresholds)
    y_pred = (y_prob >= t[None, :]).astype(int)
    tp = ((y_pred == 1) & (y_true == 1)).sum(0).astype(float)
    fp = ((y_pred == 1) & (y_true == 0)).sum(0).astype(float)
    fn = ((y_pred == 0) & (y_true == 1)).sum(0).astype(float)
    tn = ((y_pred == 0) & (y_true == 0)).sum(0).astype(float)
    n = len(y_true)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = binary_f1_from_counts(tp, fp, fn)
    per_label = {}
    for k, label in enumerate(LABEL_COLUMNS):
        both_classes = 0 < tp[k] + fn[k] < n
        per_label[label] = {
            "threshold": float(t[k]), "accuracy": float((tp[k] + tn[k]) / max(1, n)), "precision": float(precision[k]),
            "recall": float(recall[k]), "f1": float(f1[k]),
            "specificity": float(tn[k] / (tn[k] + fp[k])) if tn[k] + fp[k] > 0 else float("nan"),
            "support_positive": int(tp[k] + fn[k]), "support_negative": int(tn[k] + fp[k]),
            "tp": int(tp[k]), "fp": int(fp[k]), "fn": int(fn[k]), "tn": int(tn[k]),
            "roc_auc": float(roc_auc_score(y_true[:, k], y_prob[:, k])) if both_classes else float("nan"),
            "average_precision": float(average_precision_score(y_true[:, k], y_prob[:, k])) if tp[k] + fn[k] > 0 else float("nan"),
        }
    sample_tp = ((y_pred == 1) & (y_true == 1)).sum(1)
    sample_errors = (y_pred != y_true).sum(1)
    sample_f1 = np.where(2 * sample_tp + sample_errors > 0, 2 * sample_tp / np.maximum(2 * sample_tp + sample_errors, 1), 1.0)
    support = tp + fn
    aucs = [v["roc_auc"] for v in per_label.values() if np.isfinite(v["roc_auc"])]
    aps = [v["average_precision"] for v in per_label.values() if np.isfinite(v["average_precision"])]
    aggregate = {
        "macro_f1": float(f1.mean()), "micro_f1": float(binary_f1_from_counts(tp.sum(), fp.sum(), fn.sum())),
        "weighted_f1": float((f1 * support).sum() / support.sum()) if support.sum() > 0 else 0.0,
        "samples_f1": float(sample_f1.mean()), "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "micro_precision": float(tp.sum() / (tp.sum() + fp.sum())) if tp.sum() + fp.sum() > 0 else 0.0,
        "micro_recall": float(tp.sum() / (tp.sum() + fn.sum())) if tp.sum() + fn.sum() > 0 else 0.0,
        "subset_accuracy": float((y_pred == y_true).all(1).mean()), "hamming_loss": float((y_pred != y_true).mean()),
        "mean_label_accuracy": float((y_pred == y_true).mean()),
        "macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_average_precision": float(np.mean(aps)) if aps else float("nan"),
        "labels_with_defined_auc": len(aucs),
    }
    return {"per_label": per_label, "aggregate": aggregate, "n": int(n), "thresholds": {l: float(t[k]) for k, l in enumerate(LABEL_COLUMNS)}}


def compute_category_metrics(category_true: np.ndarray, category_prob: np.ndarray) -> Dict[str, Any]:
    category_true = np.asarray(category_true)
    valid = category_true >= 0
    y, y_hat = category_true[valid], np.asarray(category_prob)[valid].argmax(1)
    labels = list(range(len(CATEGORY_NAMES)))
    precision, recall, f1, support = precision_recall_fscore_support(y, y_hat, labels=labels, zero_division=0)
    present = support > 0
    return {"n": int(valid.sum()), "accuracy": float((y == y_hat).mean()) if len(y) else float("nan"),
            "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
            "macro_f1_all_nine": float(f1.mean()), "weighted_f1": float((f1 * support).sum() / max(1, support.sum())),
            "categories_present": int(present.sum()),
            "per_category": {CATEGORY_NAMES[i]: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                                                 "support": int(support[i])} for i in labels},
            "confusion_matrix": confusion_matrix(y, y_hat, labels=labels).tolist()}


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray, grid: Sequence[float] = None) -> Dict[str, Dict[str, Any]]:
    """Per-label F1-maximising threshold on VALIDATION data (ties: closest to 0.5, then lower)."""
    grid = list(THRESHOLD_GRID if grid is None else grid)
    result = {}
    for k, label in enumerate(LABEL_COLUMNS):
        truth = y_true[:, k].astype(int)
        scores = []
        for t in grid:
            pred = (y_prob[:, k] >= t).astype(int)
            tp = int(((pred == 1) & (truth == 1)).sum())
            fp = int(((pred == 1) & (truth == 0)).sum())
            fn = int(((pred == 0) & (truth == 1)).sum())
            scores.append(float(binary_f1_from_counts(tp, fp, fn)))
        best = max(scores)
        candidates = [t for t, s in zip(grid, scores) if s >= best - 1e-12]
        chosen = sorted(candidates, key=lambda t: (abs(t - DEFAULT_THRESHOLD), t))[0]
        pred05 = (y_prob[:, k] >= DEFAULT_THRESHOLD).astype(int)
        f1_default = float(binary_f1_from_counts(((pred05 == 1) & (truth == 1)).sum(), ((pred05 == 1) & (truth == 0)).sum(),
                                                 ((pred05 == 0) & (truth == 1)).sum()))
        result[label] = {"threshold": float(chosen), "validation_f1_at_threshold": best, "validation_f1_at_default": f1_default,
                         "grid_f1": dict(zip([f"{t:.2f}" for t in grid], scores))}
    return result


def metric_self_test() -> Dict[str, Any]:
    """Cross-check the in-notebook metrics against scikit-learn on random data."""
    rng = np.random.default_rng(0)
    y = (rng.random((400, 5)) < [0.78, 0.7, 0.23, 0.07, 0.39]).astype(int)
    p = np.clip(y * 0.35 + rng.random((400, 5)) * 0.65, 0, 1)
    y[:5] = 0
    p[:5] = 0.01   # empty-empty samples
    m = compute_multilabel_metrics(y, p, 0.5)["aggregate"]
    pred = (p >= 0.5).astype(int)
    checks = {
        "macro_f1": (m["macro_f1"], f1_score(y, pred, average="macro", zero_division=0)),
        "micro_f1": (m["micro_f1"], f1_score(y, pred, average="micro", zero_division=0)),
        "weighted_f1": (m["weighted_f1"], f1_score(y, pred, average="weighted", zero_division=0)),
        "hamming_loss": (m["hamming_loss"], hamming_loss(y, pred)),
    }
    non_empty = (y.sum(1) + pred.sum(1)) > 0
    own_samples = compute_multilabel_metrics(y[non_empty], p[non_empty], 0.5)["aggregate"]["samples_f1"]
    checks["samples_f1_non_empty"] = (own_samples, f1_score(y[non_empty], pred[non_empty], average="samples", zero_division=0))
    for name, (own, reference) in checks.items():
        assert abs(own - reference) < 1e-10, f"metric mismatch for {name}: {own} vs {reference}"
    empty = compute_multilabel_metrics(np.zeros((2, 5), int), np.zeros((2, 5)), 0.5)["aggregate"]
    assert empty["samples_f1"] == 1.0 and empty["macro_f1"] == 0.0
    tuned = tune_thresholds(y, p)
    assert all(t["threshold"] in THRESHOLD_GRID for t in tuned.values())
    cat = compute_category_metrics(np.array([0, 1, 2, 2, -100]), np.eye(9)[[0, 1, 1, 2, 3]])
    assert cat["n"] == 4 and abs(cat["accuracy"] - 0.75) < 1e-12
    return {name: own for name, (own, _) in checks.items()}


METRIC_SELF_TEST = metric_self_test()
print("Metric self-test passed (matches scikit-learn):", {k: round(v, 6) for k, v in METRIC_SELF_TEST.items()})
