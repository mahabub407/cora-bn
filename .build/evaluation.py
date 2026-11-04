# %% 25. Locked-test evaluation and prediction records
import gc
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

PRIMARY_NAMES = {
    "banglabert": "BanglaBERT", "mbert": "mBERT",
    "distilbert": "Multilingual DistilBERT", "cora_bn": "CORA-BN (Proposed)",
}
EXPECTED_CATEGORIES = ["Causal", "Physical", "Intentional", "Temporal", "Social"]
POSITION_LETTERS = np.asarray(list("ABCD"))


def inference_frame(frame):
    """Remove auxiliary rationale text at the evaluation boundary, even if present in CSV."""
    result = frame.copy(deep=True)
    result["explanation"] = ""
    result["rationale_eligible"] = False
    return result


def answer_identity_classes(options):
    """Map each option position to the first position holding the same cleaned text.

    The supplied workbook contains MCQs whose correct answer text also appears as a
    "distractor" in another position. A model receives identical inputs for those
    positions, so their scores tie and argmax resolves the tie by position. Robustness
    and hard-negative diagnostics therefore treat identical texts as one answer identity.
    Dataset labels are never changed.
    """
    texts = [clean_text(option) for option in options]
    return [texts.index(text) for text in texts]


def position_and_category_metrics(labels, probabilities, categories):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if len(labels) == 0 or probabilities.shape != (len(labels), 4):
        raise ValueError("Evaluation requires at least one row and four probabilities per row.")
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid model probabilities.")
    predictions = probabilities.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=[0, 1, 2, 3], zero_division=0)
    category_values = np.asarray(categories, dtype=str)
    by_category = []
    for category in EXPECTED_CATEGORIES:
        mask = category_values == category
        by_category.append({"category": category, "n": int(mask.sum()),
                            "accuracy": float((predictions[mask] == labels[mask]).mean()) if mask.any() else None})
    present = [row["accuracy"] for row in by_category if row["accuracy"] is not None]
    return {
        "n_test": len(labels), "accuracy": float(accuracy_score(labels, predictions)),
        "test_loss": float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1)).mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.average(f1, weights=support)),
        "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
        "category_macro_accuracy": float(np.mean(present)) if len(present) == 5 else None,
        "observed_category_macro_accuracy": float(np.mean(present)),
        "categories_present": len(present), "category_metrics": by_category,
        "position_metrics": [{"position": letter, "precision": float(precision[i]),
                              "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
                             for i, letter in enumerate("ABCD")],
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1, 2, 3]).tolist(),
    }


def prediction_table(frame, output, record):
    result = frame[["original_row_id", "group_id", "question", "category", "options", "label"]].reset_index(drop=True).copy()
    probabilities = np.asarray(output["probabilities"])
    logits = np.asarray(output["logits"])
    labels = result["label"].to_numpy(int)
    if not np.array_equal(labels, np.asarray(output["labels"])):
        raise AssertionError("Prediction row order or labels changed during evaluation.")
    result["model_id"] = record["spec"]["id"]
    result["seed"] = int(record["seed"])
    result["predicted_label"] = probabilities.argmax(1)
    result["ground_truth_letter"] = POSITION_LETTERS[labels]
    result["predicted_letter"] = POSITION_LETTERS[result["predicted_label"].to_numpy(int)]
    result["ground_truth_text"] = [options[label] for options, label in zip(result["options"], labels)]
    result["predicted_text"] = [options[label] for options, label in zip(result["options"], result["predicted_label"])]
    for i, letter in enumerate("ABCD"):
        result[f"option_{letter}"] = result["options"].map(lambda options: options[i])
        result[f"probability_{letter}"] = probabilities[:, i]
        result[f"logit_{letter}"] = logits[:, i]
    result["correct"] = result["predicted_label"].to_numpy() == labels
    rows = np.arange(len(labels))
    identities = np.asarray([answer_identity_classes(options) for options in result["options"]], dtype=int).reshape(-1, 4)
    same_as_answer = identities == identities[rows, labels][:, None]
    # Positional correctness follows the dataset label; this column additionally accepts
    # a tied position whose text is identical to the labelled answer.
    result["answer_text_correct"] = same_as_answer[rows, result["predicted_label"].to_numpy(int)]
    result["repeated_correct_text"] = same_as_answer.sum(1) > 1
    result["confidence"] = probabilities.max(1)
    positive = logits[rows, labels]
    # Hardest negative = highest-scoring option whose text differs from the labelled answer.
    wrong_logits = np.where(same_as_answer, -np.inf, logits)
    hardest = wrong_logits.max(1)
    result["correct_answer_logit"] = positive
    result["hardest_negative_logit"] = np.where(np.isfinite(hardest), hardest, np.nan)
    result["hard_negative_margin"] = positive - result["hardest_negative_logit"]
    result["low_margin"] = result["hard_negative_margin"] < float(CONFIG.get("low_margin_threshold", CONFIG.get("hard_negative_margin", 0.2)))
    result["high_confidence_error"] = (~result["correct"]) & (result["confidence"] >= float(CONFIG.get("high_confidence_threshold", 0.8)))
    result["options"] = result["options"].map(lambda choices: json.dumps(choices, ensure_ascii=False))
    return result


def _run_key(record):
    return f"{record['spec']['id']}_seed{record['seed']}"


def _predict_for_evaluation(model, tokenizer, frame, record):
    return predict_frame(model, tokenizer, inference_frame(frame), record["spec"]["backbone"],
                         batch_size=int(CONFIG.get("eval_batch_size", 8)),
                         option_only=bool(record["spec"].get("option_only", False)))


# %% 27. Option-permutation robustness
def option_permutation_evaluation(model, tokenizer, frame, record, original_output):
    """Enumerate option orders, then undo each permutation to compare answer identities."""
    if not CONFIG.get("run_permutations", True):
        return {"permutation_status": "disabled"}
    cap = CONFIG.get("permutation_max_examples")
    selected = frame.reset_index(drop=True)
    if cap is not None and len(selected) > int(cap):
        indices = np.sort(np.random.default_rng(int(CONFIG["seed"])).choice(len(selected), int(cap), replace=False))
        selected = selected.iloc[indices].reset_index(drop=True)
    else:
        indices = np.arange(len(selected))
    if not len(selected):
        return {"permutation_status": "unavailable_no_rows"}
    original_logits = np.asarray(original_output["logits"])[indices]
    rows = np.arange(len(selected))
    # Answer identity = option text, so a tie between two identical texts is not
    # counted as an order-sensitivity failure (see answer_identity_classes).
    identities = np.asarray([answer_identity_classes(options) for options in selected["options"]], dtype=int).reshape(-1, 4)
    original_predictions = identities[rows, original_logits.argmax(1)]
    labels = identities[rows, selected["label"].to_numpy(int)]
    position_labels = selected["label"].to_numpy(int)
    permutations = list(itertools.permutations(range(4)))
    limit = CONFIG.get("permutation_limit")
    if limit is not None:
        if not 1 <= int(limit) <= 24:
            raise ValueError("permutation_limit must be between 1 and 24, or None.")
        permutations = permutations[:int(limit)]
    canonical_predictions, accuracy_by_order, max_delta = [], [], 0.0
    for permutation in permutations:
        order = np.asarray(permutation)
        inverse = np.argsort(order)
        modified = selected.copy(deep=True)
        modified["options"] = modified["options"].map(lambda choices: [choices[i] for i in order])
        modified["label"] = inverse[position_labels]
        output = _predict_for_evaluation(model, tokenizer, modified, record)
        canonical_logits = np.asarray(output["logits"])[:, inverse]
        # argmax in permuted coordinates, map the index back to its original position,
        # then to its answer-text identity.
        predicted_identity = identities[rows, order[np.asarray(output["logits"]).argmax(1)]]
        canonical_predictions.append(predicted_identity)
        accuracy_by_order.append({"order": "".join(POSITION_LETTERS[order]),
                                  "accuracy": float((predicted_identity == labels).mean())})
        max_delta = max(max_delta, float(np.abs(canonical_logits - original_logits).max()))
    matrix = np.stack(canonical_predictions)
    confidence_gaps = np.sort(original_logits, axis=1)[:, -1] - np.sort(original_logits, axis=1)[:, -2]
    return {
        "permutation_status": "completed_all24" if len(permutations) == 24 else "completed_subset",
        "permutation_n_examples": len(selected), "permutation_n_orders": len(permutations),
        "permutation_answer_identity": "option text; identical repeated texts share one identity",
        "repeated_correct_text_questions": int(((identities == labels[:, None]).sum(1) > 1).sum()),
        "original_accuracy": float((original_predictions == labels).mean()),
        "mean_permutation_accuracy": float((matrix == labels[None, :]).mean()),
        "worst_order_accuracy": float(min(row["accuracy"] for row in accuracy_by_order)),
        "prediction_consistency": float((matrix == original_predictions[None, :]).mean()),
        "all_orders_prediction_consistency": float((matrix == matrix[0:1]).all(axis=0).mean()),
        "all_permutations_correct": float((matrix == labels[None, :]).all(axis=0).mean()),
        "maximum_canonical_logit_change": max_delta,
        "near_tie_questions": int((confidence_gaps < 1e-5).sum()),
        "accuracy_by_order": accuracy_by_order,
    }


# %% 28. Human-reviewed semantic modifications and hard distractors
def reviewed_benchmark_evaluation(model, tokenizer, original_frame, record, original_predictions, review_frames, prefix):
    reviewed = review_frames.get("test", pd.DataFrame()) if isinstance(review_frames, dict) else pd.DataFrame()
    if reviewed.empty:
        return {f"{prefix}_status": "unavailable_no_approved_test_examples"}
    source_column = "source_original_row_id" if "source_original_row_id" in reviewed else "original_row_id"
    source_ids = reviewed[source_column].astype(str)
    test_ids = set(original_frame["original_row_id"].astype(str))
    if not set(source_ids).issubset(test_ids):
        # In smoke mode evaluate only sources retained in that smoke evaluation frame.
        reviewed = reviewed.loc[source_ids.isin(test_ids)].copy()
        source_ids = reviewed[source_column].astype(str)
    if reviewed.empty:
        return {f"{prefix}_status": "unavailable_no_approved_matched_test_examples"}
    output = _predict_for_evaluation(model, tokenizer, reviewed, record)
    revised = prediction_table(reviewed, output, record)
    revised["source_original_row_id"] = source_ids.to_numpy()
    original_correct = original_predictions.set_index("original_row_id")["correct"]
    original_correct.index = original_correct.index.astype(str)
    revised["source_original_correct"] = source_ids.map(original_correct).to_numpy()
    # Average revisions within each source first, so sources with many edits are not overweighted.
    paired = revised.groupby("source_original_row_id").agg(revised_accuracy=("correct", "mean"), original_accuracy=("source_original_correct", "first"))
    revised.to_csv(OUT / "error_analysis" / f"{_run_key(record)}_{prefix}_predictions.csv", index=False)
    return {
        f"{prefix}_status": "completed_human_approved",
        f"{prefix}_n_revisions": len(revised), f"{prefix}_n_sources": len(paired),
        f"{prefix}_revision_accuracy": float(revised["correct"].mean()),
        f"{prefix}_source_macro_accuracy": float(paired["revised_accuracy"].mean()),
        f"{prefix}_matched_original_accuracy": float(paired["original_accuracy"].mean()),
        f"{prefix}_paired_accuracy_delta": float((paired["revised_accuracy"] - paired["original_accuracy"]).mean()),
    }


def evaluate_run(record, frame):
    if frame.empty:
        raise ValueError("Locked test frame is empty.")
    model, tokenizer, metadata = load_experiment(record["checkpoint"])
    try:
        if str(metadata.get("split_id", SPLIT_ID)) != str(SPLIT_ID):
            raise AssertionError("Checkpoint belongs to a different dataset split.")
        # Warm-up is excluded from reported inference time and uses a common evaluation batch size.
        _predict_for_evaluation(model, tokenizer, frame.iloc[:min(len(frame), int(CONFIG.get("eval_batch_size", 8)))], record)
        output = _predict_for_evaluation(model, tokenizer, frame, record)
        predictions = prediction_table(frame, output, record)
        metrics = position_and_category_metrics(output["labels"], output["probabilities"], frame["category"])
        metrics["test_loss"] = float(output["loss"])
        metrics["answer_text_accuracy"] = float(predictions["answer_text_correct"].mean())
        metrics["n_repeated_correct_text"] = int(predictions["repeated_correct_text"].sum())
        rationale_count = max([int(row.get("rationale_eligible_examples", 0)) for row in record.get("history", [])] or [0])
        rationale_requested = bool(record["spec"].get("rationale", False))
        rationale_status = ("disabled" if not rationale_requested else "unavailable_no_eligible_training_rationales" if not rationale_count
                            else "completed_human_approved" if CONFIG.get("rationale_mode") == "verified" else "completed_exploratory_unverified")
        metrics.update({"model_id": record["spec"]["id"], "seed": int(record["seed"]),
                        "inference_seconds": float(output["inference_seconds"]),
                        "inference_ms_per_question": 1000 * float(output["inference_seconds"]) / len(frame),
                        "inference_batch_size": int(output.get("eval_batch_size", CONFIG.get("eval_batch_size", 8))),
                        "rationale_mode": CONFIG.get("rationale_mode", "exploratory") if record["spec"].get("rationale") else "off",
                        "rationale_supervision_status": rationale_status,
                        "rationale_eligible_examples_per_epoch_max": rationale_count,
                        "result_scope": "smoke_not_research" if CONFIG["run_mode"] == "smoke" else "research",
                        "low_margin_count": int(predictions["low_margin"].sum()),
                        "high_confidence_error_count": int(predictions["high_confidence_error"].sum()),
                        "mean_hard_negative_margin": float(predictions["hard_negative_margin"].mean())})
        robustness = option_permutation_evaluation(model, tokenizer, frame, record, output)
        robustness.update(reviewed_benchmark_evaluation(model, tokenizer, frame, record, predictions, globals().get("CF_FRAMES", {}), "semantic_counterfactual"))
        robustness.update(reviewed_benchmark_evaluation(model, tokenizer, frame, record, predictions, globals().get("HARD_FRAMES", {}), "reviewed_hard_distractor"))
        robustness.update({"model_id": record["spec"]["id"], "seed": int(record["seed"]),
                           "mean_hard_negative_margin": metrics["mean_hard_negative_margin"],
                           "low_margin_count": metrics["low_margin_count"],
                           "high_confidence_error_count": metrics["high_confidence_error_count"]})
        predictions.to_csv(OUT / "error_analysis" / f"{_run_key(record)}_predictions.csv", index=False)
        with open(OUT / "metrics" / f"{_run_key(record)}_metrics.json", "w", encoding="utf-8") as handle:
            json.dump({"metrics": metrics, "robustness": robustness}, handle, ensure_ascii=False, indent=2, allow_nan=False)
        return metrics, predictions, robustness
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# %% 26. Shortcut diagnostics using training statistics only
def shortcut_diagnostics(evaluated):
    train = globals().get("WORK_FRAMES", split_frames)["train"]
    if not evaluated:
        return pd.DataFrame(), pd.DataFrame()
    test = evaluated[0]["predictions"]
    train_positions = train["label"].value_counts().reindex(range(4), fill_value=0)
    majority = int(train_positions.idxmax())
    rows = [
        {"probe": "Training-majority answer position", "model_id": "majority_position", "seed": None,
         "accuracy": float((test["label"] == majority).mean()), "n": len(test), "details": f"Training majority={POSITION_LETTERS[majority]}"},
        {"probe": "Uniform random theoretical reference", "model_id": "random_expected", "seed": None,
         "accuracy": 0.25, "n": len(test), "details": "Theoretical expectation for four options; not an observed model score"},
    ]
    random_predictions = np.random.default_rng(int(CONFIG["seed"])).integers(0, 4, size=len(test))
    rows.append({"probe": "Uniform random empirical", "model_id": "random_empirical", "seed": CONFIG["seed"],
                 "accuracy": float((test["label"].to_numpy() == random_predictions).mean()), "n": len(test), "details": "Fixed-seed independent choices"})
    train_answers = [clean_text(options[int(label)]) for options, label in zip(train["options"], train["label"])]
    counts = Counter(train_answers)
    threshold = max(2, int(np.ceil(np.quantile(list(counts.values()), float(CONFIG.get("answer_frequency_quantile", 0.75))))))
    frequency_rows = []
    for result in evaluated:
        prediction = result["predictions"].copy()
        frequencies = prediction["ground_truth_text"].map(lambda text: counts.get(clean_text(text), 0))
        buckets = np.where(frequencies == 0, "unseen", np.where(frequencies >= threshold, "common", "rare"))
        for bucket in ["common", "rare", "unseen"]:
            mask = buckets == bucket
            if mask.any():
                frequency_rows.append({"model_id": result["record"]["spec"]["id"], "seed": result["record"]["seed"],
                                       "frequency_group": bucket, "n": int(mask.sum()),
                                       "accuracy": float(prediction.loc[mask, "correct"].mean()),
                                       "common_threshold_train_count": threshold})
        if result["record"]["spec"].get("option_only"):
            rows.append({"probe": "Option-only BanglaBERT", "model_id": result["record"]["spec"]["id"],
                         "seed": result["record"]["seed"], "accuracy": result["metrics"]["accuracy"],
                         "n": len(prediction), "details": "Trained without question text; validation-selected checkpoint"})
    pd.DataFrame(counts.most_common(), columns=["correct_answer_text", "train_count"]).to_csv(OUT / "metrics" / "training_answer_frequencies.csv", index=False)
    train["explanation"].value_counts().rename_axis("explanation").reset_index(name="train_count").to_csv(OUT / "metrics" / "training_explanation_repetition.csv", index=False)
    return pd.DataFrame(rows), pd.DataFrame(frequency_rows)


# %% 29. Error analysis and model disagreement
def build_disagreement_table(evaluated):
    records_by_model = {model: [x for x in evaluated if x["record"]["spec"]["id"] == model] for model in PRIMARY_NAMES}
    common_seeds = set.intersection(*[{int(x["record"]["seed"]) for x in values} for values in records_by_model.values()])
    if not common_seeds:
        return pd.DataFrame(), {"status": "unavailable_no_seed_completed_for_all_four_models"}
    seed = int(CONFIG["seed"]) if int(CONFIG["seed"]) in common_seeds else min(common_seeds)
    base = None
    for model, values in records_by_model.items():
        predictions = next(value["predictions"] for value in values if int(value["record"]["seed"]) == seed)
        fields = ["original_row_id", "correct", "predicted_letter", "confidence"]
        columns = predictions[fields].rename(columns={col: f"{model}_{col}" for col in fields if col != "original_row_id"})
        if base is None:
            base = predictions[["original_row_id", "group_id", "question", "category", "option_A", "option_B", "option_C", "option_D", "ground_truth_letter", "ground_truth_text"]].copy()
        base = base.merge(columns, on="original_row_id", validate="one_to_one")
    base["seed"] = seed
    correct_columns = [f"{model}_correct" for model in PRIMARY_NAMES]
    base["all_models_correct"] = base[correct_columns].all(axis=1)
    base["all_models_incorrect"] = ~base[correct_columns].any(axis=1)
    base["banglabert_correct_both_multilingual_wrong"] = base["banglabert_correct"] & ~base["mbert_correct"] & ~base["distilbert_correct"]
    base["both_multilingual_correct_banglabert_wrong"] = base["mbert_correct"] & base["distilbert_correct"] & ~base["banglabert_correct"]
    base["any_multilingual_correct_banglabert_wrong"] = (base["mbert_correct"] | base["distilbert_correct"]) & ~base["banglabert_correct"]
    base["cora_fixes_banglabert"] = base["cora_bn_correct"] & ~base["banglabert_correct"]
    base["cora_regresses_from_banglabert"] = ~base["cora_bn_correct"] & base["banglabert_correct"]
    flag_columns = ["all_models_correct", "all_models_incorrect", "banglabert_correct_both_multilingual_wrong", "both_multilingual_correct_banglabert_wrong", "any_multilingual_correct_banglabert_wrong", "cora_fixes_banglabert", "cora_regresses_from_banglabert"]
    return base, {"status": "completed", "seed": seed, **{column: int(base[column].sum()) for column in flag_columns}}


# %% 32. Paired, question-group bootstrap uncertainty
def paired_cluster_bootstrap(evaluated, n_resamples=None):
    """Resample the same question groups for both models; seed variation is reported separately."""
    if not CONFIG.get("run_bootstrap", True):
        return pd.DataFrame()
    n_resamples = int(n_resamples or CONFIG.get("bootstrap_resamples", CONFIG.get("bootstrap_samples", 2000)))
    if n_resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    lookup = {(x["record"]["spec"]["id"], int(x["record"]["seed"])): x["predictions"] for x in evaluated}
    rows = []
    for comparator in ["banglabert", "mbert", "distilbert"]:
        common = sorted({seed for model, seed in lookup if model == "cora_bn"} & {seed for model, seed in lookup if model == comparator})
        aligned = []
        for seed in common:
            pair = lookup[("cora_bn", seed)][["original_row_id", "group_id", "correct"]].merge(
                lookup[(comparator, seed)][["original_row_id", "group_id", "correct"]],
                on="original_row_id", suffixes=("_cora", "_baseline"), validate="one_to_one")
            if len(pair) != len(lookup[("cora_bn", seed)]) or len(pair) != len(lookup[(comparator, seed)]):
                raise AssertionError("Paired bootstrap requires exactly the same test questions.")
            if not (pair["group_id_cora"] == pair["group_id_baseline"]).all():
                raise AssertionError("Inconsistent question grouping in paired bootstrap.")
            pair["delta"] = pair["correct_cora"].astype(float) - pair["correct_baseline"].astype(float)
            aligned.append(pair[["original_row_id", "group_id_cora", "delta"]].assign(seed=seed))
        if not aligned:
            continue
        scopes = [(f"seed_{seed}", [table]) for seed, table in zip(common, aligned)]
        if len(common) > 1:
            scopes.append(("mean_across_matched_seeds", aligned))
        for scope, tables in scopes:
            pooled = pd.concat(tables).groupby(["original_row_id", "group_id_cora"], as_index=False)["delta"].mean()
            groups = pooled.groupby("group_id_cora")["delta"].agg(["sum", "count"])
            if len(groups) < 2:
                continue
            sums, sizes = groups["sum"].to_numpy(), groups["count"].to_numpy()
            rng = np.random.default_rng(int(CONFIG["seed"]))
            deltas = np.empty(n_resamples)
            for i in range(n_resamples):
                sampled = rng.integers(0, len(groups), len(groups))
                deltas[i] = sums[sampled].sum() / sizes[sampled].sum()
            lower, upper = np.quantile(deltas, [0.025, 0.975])
            rows.append({"comparison": f"cora_bn_minus_{comparator}", "scope": scope,
                         "matched_seeds": ",".join(map(str, common if len(tables) > 1 else [int(tables[0]['seed'].iloc[0])])),
                         "accuracy_difference": float(pooled["delta"].mean()), "ci95_lower": float(lower), "ci95_upper": float(upper),
                         "n_question_groups": len(groups), "n_questions": len(pooled), "bootstrap_resamples": n_resamples,
                         "interval_scope": "Test-question sampling, conditional on fitted models; not a seed-variation interval"})
    return pd.DataFrame(rows)


# %% 30. CSV and IEEE-compatible LaTeX tables
def _latex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(replacements.get(character, character) for character in str(value))


def write_latex_table(frame, filename, caption, label, best_columns=(), standard_deviations=None):
    if frame.empty:
        stale_path = OUT / "paper_tables" / filename
        if stale_path.exists():
            stale_path.unlink()
        return None
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + _latex_escape(caption) + "}",
             r"\label{" + label + "}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{" + "l" + "r" * (len(frame.columns) - 1) + "}",
             r"\toprule", " & ".join(_latex_escape(column) for column in frame.columns) + r" \\", r"\midrule"]
    maxima = {column: pd.to_numeric(frame[column], errors="coerce").max() for column in best_columns if column in frame}
    standard_deviations = standard_deviations or {}
    deviations = {}
    for column, values in standard_deviations.items():
        if column not in frame or len(values) != len(frame):
            raise ValueError("LaTeX standard deviations must align with a displayed column and every table row.")
        deviations[column] = pd.to_numeric(pd.Series(list(values)), errors="raise").to_numpy(float)
        if (deviations[column][np.isfinite(deviations[column])] < 0).any():
            raise ValueError("Sample standard deviations cannot be negative.")
    for row_number, (_, row) in enumerate(frame.iterrows()):
        values = []
        for column, value in row.items():
            if pd.isna(value):
                cell = "--"
            elif column in {"Parameters", "trainable_parameters"}:
                cell = f"{int(value):,}"
            elif isinstance(value, (float, np.floating)):
                cell = f"{value:.4f}"
            else:
                cell = _latex_escape(value)
            if column in deviations and pd.notna(value) and np.isfinite(deviations[column][row_number]):
                cell = f"{float(value):.4f}" + r" \(\pm\) " + f"{deviations[column][row_number]:.4f}"
            if column in maxima and pd.notna(value) and np.isclose(float(value), maxima[column], atol=1e-10, rtol=1e-10):
                cell = r"\textbf{" + cell + "}"
            values.append(cell)
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}"]
    path = OUT / "paper_tables" / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _save_nonempty(frame, name, folder="metrics"):
    path = OUT / folder / name
    if frame.empty:
        # Remove stale output from an earlier partial execution in the same result folder.
        if path.exists():
            path.unlink()
        return None
    frame.to_csv(path, index=False)
    return str(path)


# %% 31. Publication figures from measured results
def save_research_figure(figure, name):
    figure.tight_layout()
    figure.savefig(OUT / "figures" / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.show()
    plt.close(figure)


def plot_research_results(main, categories, ablations, robustness, history, predictions, evaluated):
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 110})
    if not main.empty:
        for column, ylabel, stem in [("accuracy", "Test accuracy", "accuracy_comparison"),
                                      ("category_macro_accuracy", "Macro-category accuracy", "macro_category_accuracy_comparison"),
                                      ("macro_f1", "Answer-position macro-F1", "macro_f1_comparison"),
                                      ("training_seconds", "Training time (seconds)", "training_time_comparison")]:
            shown = main.dropna(subset=[column])
            if shown.empty:
                continue
            figure, axis = plt.subplots(figsize=(7.2, 3.6))
            axis.bar(shown["Model"], shown[column], color=sns.color_palette("colorblind", len(shown)))
            std_column = f"{column}_std"
            if std_column in shown and shown[std_column].notna().any():
                axis.errorbar(np.arange(len(shown)), shown[column], yerr=shown[std_column].fillna(0), fmt="none", color="black", capsize=3)
            axis.set_ylabel(ylabel)
            axis.tick_params(axis="x", rotation=15)
            if column != "training_seconds":
                axis.set_ylim(0, 1)
                axis.axhline(0.25 if column == "accuracy" else 0, color="grey", linestyle=":", linewidth=1)
            save_research_figure(figure, stem)
        figure, axis = plt.subplots(figsize=(6.5, 4))
        for _, row in main.iterrows():
            axis.scatter(row["trainable_parameters"] / 1e6, row["accuracy"], s=55)
            axis.annotate(row["Model"], (row["trainable_parameters"] / 1e6, row["accuracy"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        axis.set(xlabel="Trainable parameters (millions)", ylabel="Test accuracy", ylim=(0, 1))
        save_research_figure(figure, "accuracy_vs_model_size")
    if not categories.empty:
        primary = categories[categories["model_id"].isin(PRIMARY_NAMES)]
        if not primary.empty:
            table = primary.groupby(["model_id", "category"])["accuracy"].mean().unstack("category").reindex(list(PRIMARY_NAMES)).rename(index=PRIMARY_NAMES)
            figure, axis = plt.subplots(figsize=(7.5, 3.8))
            sns.heatmap(table, annot=True, fmt=".3f", vmin=0, vmax=1, cmap="Blues", ax=axis)
            axis.set(xlabel="Reasoning category", ylabel="Model")
            save_research_figure(figure, "category_comparison")
    if not history.empty:
        for column, label, stem in [("train_loss", "Training joint loss", "training_curves"),
                                     ("validation_loss", "Validation cross-entropy", "validation_loss_curves"),
                                     ("validation_accuracy", "Validation accuracy", "validation_accuracy_curves")]:
            if column not in history:
                continue
            figure, axis = plt.subplots(figsize=(7.2, 4))
            for (model_id, seed), rows in history.groupby(["model_id", "seed"]):
                if model_id in PRIMARY_NAMES:
                    axis.plot(rows["epoch"], rows[column], marker="o", markersize=3, label=f"{PRIMARY_NAMES[model_id]} / {seed}")
            axis.set(xlabel="Epoch", ylabel=label)
            axis.legend(fontsize=7, ncol=2)
            save_research_figure(figure, stem)
        cora = history[history["model_id"] == "cora_bn"]
        available = [column for column in ["qa_loss", "hard_loss", "rationale_loss"] if column in cora and cora[column].notna().any()]
        if len(cora) and available:
            figure, axis = plt.subplots(figsize=(7, 4))
            for seed, group in cora.groupby("seed"):
                for column in available:
                    axis.plot(group["epoch"], group[column], label=f"{column.replace('_', ' ')} / {seed}")
            axis.set(xlabel="Epoch", ylabel="Unweighted component loss")
            axis.legend(fontsize=8)
            save_research_figure(figure, "cora_auxiliary_losses")
    if not ablations.empty:
        summary = ablations.groupby("ablation", sort=False)["accuracy"].mean()
        figure, axis = plt.subplots(figsize=(7, 3.7))
        axis.bar(summary.index, summary.values, color=sns.color_palette("colorblind", len(summary)))
        axis.set(ylabel="Test accuracy", ylim=(0, 1))
        axis.tick_params(axis="x", rotation=20)
        save_research_figure(figure, "ablation_study")
    if "mean_permutation_accuracy" in robustness:
        measured = robustness[robustness["model_id"].isin(PRIMARY_NAMES)].dropna(subset=["mean_permutation_accuracy"])
        if len(measured):
            figure, axis = plt.subplots(figsize=(7.5, 4))
            measured.groupby("model_id")[["original_accuracy", "mean_permutation_accuracy", "worst_order_accuracy"]].mean().rename(index=PRIMARY_NAMES).plot.bar(ax=axis)
            axis.set(ylabel="Accuracy", xlabel="", ylim=(0, 1))
            axis.tick_params(axis="x", rotation=15)
            axis.legend(["Original", "Mean over tested orders", "Worst tested order"], fontsize=8)
            save_research_figure(figure, "robustness_analysis")
    if not predictions.empty:
        primary = predictions[predictions["model_id"].isin(PRIMARY_NAMES)]
        if len(primary):
            figure, axis = plt.subplots(figsize=(7.5, 4))
            for model_id, rows in primary.groupby("model_id"):
                sns.histplot(rows["hard_negative_margin"], bins=25, element="step", fill=False, stat="density", label=PRIMARY_NAMES[model_id], ax=axis)
            axis.set(xlabel="Correct-answer logit minus highest incorrect logit", ylabel="Density")
            axis.axvline(0, color="black", linestyle=":")
            axis.legend(fontsize=8)
            save_research_figure(figure, "hard_negative_margin_distribution")
            error_counts = primary.assign(error=~primary["correct"]).groupby(["model_id", "category"])["error"].sum().unstack().fillna(0)
            figure, axis = plt.subplots(figsize=(7.5, 4))
            error_counts.rename(index=PRIMARY_NAMES).plot.bar(stacked=True, ax=axis)
            axis.set(ylabel="Errors summed across completed seeds", xlabel="")
            axis.tick_params(axis="x", rotation=15)
            axis.legend(title="Reasoning category", fontsize=7)
            save_research_figure(figure, "error_category_distribution")
    for item in evaluated:
        if item["record"]["spec"]["id"] not in PRIMARY_NAMES:
            continue
        figure, axis = plt.subplots(figsize=(4.2, 3.5))
        sns.heatmap(np.asarray(item["metrics"]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", xticklabels=list("ABCD"), yticklabels=list("ABCD"), ax=axis)
        axis.set(xlabel="Predicted answer position", ylabel="Dataset answer position", title=f"{PRIMARY_NAMES[item['record']['spec']['id']]} / seed {item['record']['seed']}")
        save_research_figure(figure, f"confusion_matrix_{_run_key(item['record'])}")


# %% 30–33. Consolidated research outputs and factual summary
def export_research_outputs(records, evaluated):
    for directory in ["metrics", "training_logs", "error_analysis", "paper_tables", "figures"]:
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    if not evaluated:
        summary = {"status": "no_completed_evaluations", "completed_primary_models": [], "multi_seed_status": "incomplete"}
        (OUT / "research_summary.md").write_text("# CORA-BN execution summary\n\nNo held-out model evaluations completed. No performance claims are available. Inspect experiment_manifest.json for failure or pending statuses.\n", encoding="utf-8")
        return summary
    scalar_rows, categories, positions, history_rows = [], [], [], []
    for item in evaluated:
        record, metric = item["record"], item["metrics"]
        scalar = {key: value for key, value in metric.items() if not isinstance(value, (list, dict))}
        scalar.update({key: record.get(key) for key in ["validation_accuracy", "validation_loss", "best_epoch", "training_seconds", "trainable_parameters", "peak_gpu_memory_mb"]})
        scalar_rows.append(scalar)
        categories += [{"model_id": record["spec"]["id"], "seed": record["seed"], **row} for row in metric["category_metrics"]]
        positions += [{"model_id": record["spec"]["id"], "seed": record["seed"], **row} for row in metric["position_metrics"]]
    # History includes training-only selected runs even if later test evaluation failed.
    for record in records:
        history_rows.extend({"model_id": record["spec"]["id"], "seed": record["seed"], **row} for row in record.get("history", []))
    per_seed = pd.DataFrame(scalar_rows)
    category_table = pd.DataFrame(categories)
    history = pd.DataFrame(history_rows)
    # Normalize common engine log spellings once, without changing numerical values.
    aliases = {"loss": "train_loss", "train_total_loss": "train_loss", "val_loss": "validation_loss", "val_accuracy": "validation_accuracy", "train_qa_loss": "qa_loss", "train_hard_loss": "hard_loss", "train_rationale_loss": "rationale_loss"}
    history = history.rename(columns={key: value for key, value in aliases.items() if key in history and value not in history})
    robustness = pd.DataFrame([{key: value for key, value in item["robustness"].items() if not isinstance(value, (list, dict))} for item in evaluated])
    predictions = pd.concat([item["predictions"] for item in evaluated], ignore_index=True)
    main_rows = []
    target_seeds = set(map(int, CONFIG["paper_seeds"])) if CONFIG["run_mode"] == "paper" else {int(CONFIG["seed"])}
    for model_id, name in PRIMARY_NAMES.items():
        values = per_seed[per_seed["model_id"] == model_id]
        if values.empty:
            continue
        row = {"Model": name, "model_id": model_id, "n_seeds": len(values),
               "seeds": ",".join(map(str, sorted(values["seed"].astype(int)))),
               "seed_status": "complete" if set(values["seed"].astype(int)) == target_seeds else "incomplete",
               "result_scope": "smoke_not_research" if CONFIG["run_mode"] == "smoke" else "research"}
        for column in ["accuracy", "macro_f1", "category_macro_accuracy", "training_seconds", "inference_ms_per_question", "trainable_parameters", "peak_gpu_memory_mb"]:
            numeric = pd.to_numeric(values[column], errors="coerce")
            row[column] = float(numeric.mean()) if numeric.notna().any() else np.nan
            if column in ["accuracy", "macro_f1", "category_macro_accuracy", "training_seconds"]:
                row[f"{column}_std"] = float(numeric.std(ddof=1)) if numeric.notna().sum() > 1 else np.nan
                row[f"{column}_mean_sd"] = (f"{row[column]:.4f} ± {row[f'{column}_std']:.4f}" if numeric.notna().sum() > 1 else f"{row[column]:.4f} (single seed; SD unavailable)")
        main_rows.append(row)
    main = pd.DataFrame(main_rows)
    ablation_names = {"a0_standard": "A0 Standard BanglaBERT", "a1_attention": "A1 Option attention", "a2_hard": "A2 Attention + hard negatives", "a3_rationale": "A3 Attention + rationale", "a4_full": "A4 Full CORA-BN"}
    ablation_rows = []
    ablation_experiment_present = any(item["record"]["spec"]["id"] in {"a1_attention", "a2_hard", "a3_rationale"} for item in evaluated)
    if ablation_experiment_present:
        reference_seed = int(CONFIG["seed"])
        completed_ids = {item["record"]["spec"]["id"] for item in evaluated if int(item["record"]["seed"]) == reference_seed}
        # Controlled A0/A4 supersede a tuned primary. Never mix three-seed primary means
        # with single-seed ablations, and never include both aliases for one ablation.
        tuned = globals().get("chosen_hparams", {})
        ablation_budget = globals().get("BASE_HP")
        require_a0 = "banglabert" in tuned and tuned["banglabert"] != ablation_budget
        require_a4 = "cora_bn" in tuned and tuned["cora_bn"] != ablation_budget
        ablation_sources = {"a0_standard": "a0_standard" if "a0_standard" in completed_ids or require_a0 else "banglabert",
                            "a4_full": "a4_full" if "a4_full" in completed_ids or require_a4 else "cora_bn",
                            "a1_attention": "a1_attention", "a2_hard": "a2_hard", "a3_rationale": "a3_rationale"}
        source_to_ablation = {source: ablation for ablation, source in ablation_sources.items()}
        for item in evaluated:
            spec, seed = item["record"]["spec"], int(item["record"]["seed"])
            if spec["id"] not in source_to_ablation or seed != reference_seed:
                continue
            ablation_id = source_to_ablation[spec["id"]]
            scalar = dict(next(row for row in scalar_rows if row["model_id"] == spec["id"] and int(row["seed"]) == seed))
            scalar.update({"ablation": ablation_names[ablation_id], "ablation_id": ablation_id, "attention": bool(spec.get("attention", False)),
                           "hard_negative": bool(spec.get("hard_negative", False)), "rationale": bool(spec.get("rationale", False)),
                           "option_shuffling": bool(spec.get("shuffle_options", False)),
                           "rationale_evidence": item["metrics"].get("rationale_supervision_status", "unavailable"),
                           "mean_permutation_accuracy": item["robustness"].get("mean_permutation_accuracy"),
                           "maximum_canonical_logit_change": item["robustness"].get("maximum_canonical_logit_change")})
            ablation_rows.append(scalar)
    ablations = pd.DataFrame(ablation_rows)
    if not ablations.empty:
        ablations = ablations.sort_values(["ablation_id", "seed"]).reset_index(drop=True)
    shortcuts, frequency = shortcut_diagnostics(evaluated)
    disagreement, disagreement_summary = build_disagreement_table(evaluated)
    bootstrap = paired_cluster_bootstrap(evaluated)
    tables = [(main, "final_model_comparison.csv", "metrics"), (category_table, "category_wise_results.csv", "metrics"),
              (ablations, "ablation_results.csv", "metrics"), (robustness, "robustness_results.csv", "metrics"),
              (per_seed, "per_seed_results.csv", "metrics"), (shortcuts, "shortcut_bias_results.csv", "metrics"),
              (frequency, "answer_frequency_results.csv", "metrics"), (pd.DataFrame(positions), "answer_position_metrics.csv", "metrics"),
              (bootstrap, "paired_bootstrap_results.csv", "metrics"), (history, "training_history.csv", "training_logs"),
              (predictions, "error_analysis.csv", "error_analysis"), (disagreement, "model_disagreement.csv", "error_analysis")]
    files = [path for frame, name, folder in tables if (path := _save_nonempty(frame, name, folder))]
    efficiency = per_seed[["model_id", "seed", "trainable_parameters", "training_seconds", "inference_seconds", "inference_ms_per_question", "inference_batch_size", "peak_gpu_memory_mb"]]
    files.append(_save_nonempty(efficiency, "training_efficiency.csv"))
    if not main.empty:
        compact = main[["Model", "accuracy", "macro_f1", "category_macro_accuracy", "trainable_parameters", "training_seconds"]].rename(columns={"accuracy": "Accuracy", "macro_f1": "Position Macro-F1", "category_macro_accuracy": "Category Macro Accuracy", "trainable_parameters": "Parameters", "training_seconds": "Training Seconds"})
        standard_deviations = {
            "Accuracy": main["accuracy_std"],
            "Position Macro-F1": main["macro_f1_std"],
            "Category Macro Accuracy": main["category_macro_accuracy_std"],
        }
        files.append(write_latex_table(compact, "main_results_table.tex", "Validation-selected test performance. Metrics are mean plus/minus sample standard deviation across completed seeds when at least two seeds completed. Single-seed entries have no standard deviation. Bold indicates the largest observed mean, including ties; seed counts are in the CSV.", "tab:cora-main", ["Accuracy", "Position Macro-F1", "Category Macro Accuracy"], standard_deviations=standard_deviations))
    if not ablations.empty:
        compact = ablations.groupby("ablation", sort=False)[["accuracy", "macro_f1", "category_macro_accuracy", "validation_loss", "test_loss"]].mean().reset_index()
        files.append(write_latex_table(compact, "ablation_table.tex", "CORA-BN component ablations. Rationale evidence and active components are recorded in the CSV.", "tab:cora-ablation", ["accuracy", "macro_f1", "category_macro_accuracy"]))
    else:
        write_latex_table(pd.DataFrame(), "ablation_table.tex", "", "")
    if not category_table.empty:
        compact = category_table.groupby(["model_id", "category"])["accuracy"].mean().unstack("category").reset_index()
        files.append(write_latex_table(compact, "category_results_table.tex", "Accuracy by reasoning category, averaged across completed seeds.", "tab:cora-category", EXPECTED_CATEGORIES))
    for frame, filename, caption, label, best in [
        (robustness.drop(columns=[col for col in robustness if col.endswith("status")], errors="ignore"), "robustness_table.tex", "Option-order and reviewed-annotation robustness; denominators are reported explicitly.", "tab:cora-robustness", []),
        (shortcuts, "shortcut_bias_table.tex", "Shortcut probes and the theoretical random reference.", "tab:cora-shortcuts", []),
        (efficiency, "efficiency_table.tex", "Training and inference efficiency measured during this execution.", "tab:cora-efficiency", []),
        (per_seed[["model_id", "seed", "accuracy", "macro_f1", "category_macro_accuracy"]], "per_seed_table.tex", "Seed-specific test metrics on the shared locked split.", "tab:cora-seeds", []),
    ]:
        files.append(write_latex_table(frame, filename, caption, label, best))
    plot_research_results(main, category_table, ablations, robustness, history, predictions, evaluated)
    statuses = {"status": "completed_with_actual_results", "result_scope": "smoke_not_research" if CONFIG["run_mode"] == "smoke" else "research",
                "completed_primary_models": list(main["model_id"]) if not main.empty else [],
                "primary_complete": set(main["model_id"]) == set(PRIMARY_NAMES) if not main.empty else False,
                "multi_seed_status": "complete" if (not main.empty and (main["n_seeds"] >= len(CONFIG["paper_seeds"])).all() and set(main["model_id"]) == set(PRIMARY_NAMES)) else "incomplete",
                "ablations_status": ("completed" if set(ablations["ablation_id"]) == set(ablation_names) else "partial") if len(ablations) else "not_run",
                "option_only_status": "completed" if "option_only" in set(per_seed["model_id"]) else "not_run",
                "bootstrap_status": "completed" if len(bootstrap) else "not_run_or_insufficient_pairs",
                "disagreement": disagreement_summary,
                "exports": [path for path in files if path]}
    text = ["# CORA-BN research execution summary", "",
            "This report contains only computed outputs from this execution. Agreement with the dataset labels does not establish factual or logical correctness.", "",
            f"Result scope: **{statuses['result_scope']}**. Split identifier: `{SPLIT_ID}`.", "",
            "## Dataset and protocol", "",
            f"Original split sizes: { {key: len(value) for key, value in split_frames.items()} }. See dataset/data_quality_report.csv and reviews/flagged_dataset_rows.csv for actual exclusions and quality flags.",
            "Exact normalized duplicates and detected near-duplicates are grouped before category-aware approximate stratification. Character similarity detects lexical resemblance, not all semantic duplicates. Test questions never select hyperparameters, checkpoints, rationale thresholds, or training counterfactuals.",
            "Dataset inspection: " + json.dumps(DATA_REPORT, ensure_ascii=False, default=str), "",
            "## Models and training", "",
            "The three pretrained backbones are BanglaBERT, multilingual BERT, and multilingual DistilBERT. CORA-BN reuses BanglaBERT with option-set attention, hardest-negative ranking, and optional training-only rationale alignment. Every original test example is evaluated without its explanation.",
            "Configuration: `training_logs/configuration.json`. Validation accuracy selects checkpoints and hyperparameters; validation cross-entropy resolves ties. Parameter, timing, memory, and component-loss measurements are exported alongside the results.",
            f"Rationale supervision mode: {CONFIG.get('rationale_mode', 'exploratory')}. Exploratory filtering does not constitute human verification.", "",
            "## Measured test results", ""]
    for _, row in main.iterrows():
        text.append(f"- {row['Model']}: accuracy {row['accuracy_mean_sd']}; category-macro accuracy {row['category_macro_accuracy_mean_sd']}; answer-position macro-F1 {row['macro_f1_mean_sd']}; {row['n_seeds']} completed seed(s), status {row['seed_status']}.")
    if not main.empty:
        top = main.loc[np.isclose(main["accuracy"], main["accuracy"].max(), rtol=0, atol=1e-12), "Model"].tolist()
        text += ["", "Highest observed mean accuracy among completed primary configurations: " + ", ".join(top) + ". This ranking alone is not a significance claim."]
    text += ["", "## Ablations and robustness", "", f"Ablation status: {statuses['ablations_status']}. Option-only diagnostic: {statuses['option_only_status']}.",
             "A0 and A4 reuse their independently trained primary runs when settings match. Other ablations initialize fresh pretrained weights. Check the active-component, seed, and rationale-evidence columns before comparing."]
    if not ablations.empty:
        for label, group in ablations.groupby("ablation", sort=False):
            text.append(f"- {label}: mean test accuracy {group['accuracy'].mean():.4f} over {len(group)} run(s).")
    for item in evaluated:
        robustness_item = item["robustness"]
        text.append(f"- {_run_key(item['record'])}: option permutations {robustness_item.get('permutation_status')}; semantic counterfactuals {robustness_item.get('semantic_counterfactual_status')}; reviewed hard distractors {robustness_item.get('reviewed_hard_distractor_status')}.")
    text += ["", "Option-order permutation tests assess ordering sensitivity. They are not semantic counterfactual evaluations. Both shared independent candidate scorers and option-set attention without candidate-position embeddings are permutation-equivariant in evaluation mode, apart from floating-point and tie-breaking effects.",
             "", "## Uncertainty and limitations", "", f"Multi-seed completion status: {statuses['multi_seed_status']}. Sample standard deviation uses ddof=1 and is unavailable for a single seed.",
             "Paired bootstrap intervals resample whole question groups jointly for both models. They describe test-question sampling uncertainty conditional on the fitted models. Seed-averaged intervals average matched seeds first and do not represent uncertainty over random initialization. Comparisons are exploratory and unadjusted for multiplicity.",
             "A/B/C/D are positions, not semantic classes. Position precision, recall, and F1 are supplemental diagnostics. Category-macro accuracy is reported only when all five categories occur in the evaluated subset.",
             f"Evaluated test questions whose correct answer text is repeated in another position: {int(per_seed['n_repeated_correct_text'].max()) if 'n_repeated_correct_text' in per_seed else 'not computed'}. Their two identical candidates receive tied scores, so positional accuracy depends on argmax tie-breaking; `answer_text_accuracy` accepts either identical position, and permutation-robustness and hard-negative diagnostics treat identical texts as one answer. Labels were not changed.",
             "The dataset is small, recurrent explanations and answers may encode shortcuts, and detected duplicates do not exhaust semantic overlap. Human review is needed to establish rationale correctness and semantic counterfactual labels. Missing experiments remain explicitly incomplete. Results from smoke mode must not enter the paper.", ""]
    (OUT / "research_summary.md").write_text("\n".join(text), encoding="utf-8")
    display(main)
    if not disagreement.empty:
        examples = disagreement.loc[disagreement["cora_fixes_banglabert"] | disagreement["cora_regresses_from_banglabert"] | disagreement["all_models_incorrect"]].head(5)
        if len(examples):
            display(examples[["original_row_id", "question", "category", "ground_truth_text", "banglabert_predicted_letter", "cora_bn_predicted_letter"]])
    return statuses
