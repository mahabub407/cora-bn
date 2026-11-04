# %% [markdown]
# ## 21. Model comparison and aggregated results
#
# From here on, results are **read from the saved run artifacts**, so the analysis can be re-run in a later session without retraining. Only runs whose manifest status is `completed` *and* whose fingerprint equals the current configuration are used; stale, failed or missing runs are listed and reported as *incomplete* — never imputed. Values are percentages (×100) reported as mean ± sample standard deviation (ddof = 1) over seeds; `(n=k/3)` marks experiments with fewer completed seeds. The primary protocol uses the fixed 0.5 threshold; validation-tuned thresholds are reported separately as a secondary analysis.
#
# Definitions used in the tables: *Macro-P/Macro-R* = unweighted means of per-label precision/recall; *Label Acc.* = mean per-label accuracy (= 1 − Hamming loss); *Exact Match* = all five labels correct.

# %%
MAIN_EXPERIMENTS = ["E1", "E2", "E3", "E4", "E5", "E6"]
ABLATION_EXPERIMENTS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]
N_SEEDS_EXPECTED = len(ALL_MODE_SEEDS)
BACKBONE_PAIRS = {"mbert": ("E1", "E4"), "distilbert": ("E2", "E5"), "banglabert": ("E3", "E6")}


def experiment_label(exp_id: str) -> str:
    spec = EXPERIMENT_REGISTRY[exp_id]
    if spec.group in ("baseline", "sacr"):
        return f"{BACKBONE_DISPLAY_NAMES[spec.backbone]} {'+ SACR-BN' if spec.architecture == 'sacr' else '(standard)'}"
    if spec.group == "supplementary":
        return f"SACR-BN, {spec.loss_type}"
    return spec.description


def collect_run_status() -> pd.DataFrame:
    rows = []
    for exp_id in EXPERIMENT_REGISTRY:
        canonical = canonical_id(exp_id)
        hp = resolve_hyperparameters(canonical, allow_search=False)
        for seed in ALL_MODE_SEEDS:
            name = run_name(canonical, seed)
            path = run_paths(name)["manifest"]
            expected = run_fingerprint(EXPERIMENT_REGISTRY[canonical], seed, hp, "final")[0] if hp is not None else None
            status, detail = "not run", "" if hp is not None else "no frozen hyperparameter selection yet"
            if path.is_file() and hp is None:
                status, detail = "stale", "run exists but its hyperparameter selection is missing"
            elif path.is_file():
                manifest = read_json(path)
                status = manifest.get("status", "unknown")
                if manifest.get("fingerprint") != expected:
                    status, detail = "stale", f"different configuration ({manifest.get('status')})"
                elif status == "completed" and not all(p.exists() for p in required_artifacts(name)):
                    status, detail = "incomplete artifacts", "missing files"
                elif status != "completed":
                    detail = manifest.get("error", "")
            rows.append({"experiment": exp_id, "canonical_run": name, "canonical": canonical, "seed": seed,
                         "hyperparameters": hp_tag(hp) if hp is not None else "", "status": status,
                         "usable": status == "completed", "detail": detail})
    return pd.DataFrame(rows)


RUN_STATUS = collect_run_status()
USABLE = {(r.canonical, int(r.seed)) for r in RUN_STATUS.itertuples() if r.usable}
METRICS = {key: read_json(run_paths(run_name(*key))["metrics"]) for key in sorted(USABLE)}
MANIFESTS = {key: read_json(run_paths(run_name(*key))["manifest"]) for key in sorted(USABLE)}


def usable(exp_id: str, seed: int) -> bool:
    return (canonical_id(exp_id), seed) in USABLE


def build_results_long() -> pd.DataFrame:
    rows = []
    for (exp, seed), m in METRICS.items():
        for split in ("validation", "test"):
            for policy in ("default_threshold", "tuned_thresholds"):
                block = m[split][policy]
                rows += [{"experiment": exp, "seed": seed, "split": split, "policy": policy, "label": "ALL", "metric": k, "value": v}
                         for k, v in block["aggregate"].items()]
                rows += [{"experiment": exp, "seed": seed, "split": split, "policy": policy, "label": label, "metric": k, "value": v}
                         for label, d in block["per_label"].items() for k, v in d.items() if isinstance(v, (int, float))]
            if "category" in m[split]:
                for k in ("accuracy", "macro_f1", "weighted_f1"):
                    rows.append({"experiment": exp, "seed": seed, "split": split, "policy": "argmax", "label": "CATEGORY",
                                 "metric": k, "value": m[split]["category"][k]})
    return pd.DataFrame(rows, columns=["experiment", "seed", "split", "policy", "label", "metric", "value"])


RESULTS_LONG = build_results_long()
write_csv(RESULTS_LONG, DIRS["metrics"] / "all_runs_metrics_long.csv")
write_csv(RUN_STATUS, DIRS["logs"] / "run_status.csv")


def metric_values(exp_id: str, metric: str, label: str = "ALL", split: str = "test", policy: str = "default_threshold") -> np.ndarray:
    canonical = canonical_id(exp_id)
    rows = RESULTS_LONG[(RESULTS_LONG["experiment"] == canonical) & (RESULTS_LONG["metric"] == metric) & (RESULTS_LONG["label"] == label)
                        & (RESULTS_LONG["split"] == split) & (RESULTS_LONG["policy"] == policy)].sort_values("seed")
    return rows["value"].to_numpy(dtype=float)


def summary_stats(values: np.ndarray) -> Tuple[float, float, int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan"), float("nan"), 0
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float("nan"), len(values)


def fmt_values(values: np.ndarray, scale: float = 100.0, digits: int = 2) -> str:
    mean, std, n = summary_stats(values)
    if n == 0:
        return "incomplete"
    text = f"{mean * scale:.{digits}f}" + (f" ± {std * scale:.{digits}f}" if n > 1 else "")
    return text + (f" (n={n}/{N_SEEDS_EXPECTED})" if n < N_SEEDS_EXPECTED else "")


def metric_table(exp_ids: Sequence[str], columns: Sequence[Tuple[str, str, str]], split: str = "test",
                 policy: str = "default_threshold") -> Tuple[pd.DataFrame, pd.DataFrame]:
    shown, numeric = [], []
    for exp_id in exp_ids:
        row = {"ID": exp_id, "Model": experiment_label(exp_id)}
        raw = {"experiment": exp_id, "model": experiment_label(exp_id), "split": split, "policy": policy}
        for title, metric, label in columns:
            values = metric_values(exp_id, metric, label, split, policy)
            row[title] = fmt_values(values)
            raw[f"{title} mean"], raw[f"{title} std"], raw[f"{title} n"] = summary_stats(values)
        shown.append(row)
        numeric.append(raw)
    return pd.DataFrame(shown), pd.DataFrame(numeric)


SEARCH_TABLE = search_results_frame()
if len(SEARCH_TABLE):
    write_csv(SEARCH_TABLE, DIRS["metrics"] / "hyperparameter_search_validation_results.csv")
    print("Validation-only hyperparameter search (validation macro-F1 at 0.5; the test partition was never used):")
    display(SEARCH_TABLE.pivot_table(index="experiment", columns="tag", values="val_macro_f1@0.5", aggfunc="first").round(4))
    display(SEARCH_TABLE[SEARCH_TABLE["selected"]][["experiment", "tag", "val_macro_f1@0.5", "val_micro_f1@0.5", "best_epoch"]])
print("Run status (all experiments x configured seeds):")
display(RUN_STATUS.pivot_table(index="experiment", columns="seed", values="status", aggfunc="first").reindex(list(EXPERIMENT_REGISTRY)))
if not USABLE:
    print("No completed runs match the current configuration yet - the result sections below will report 'incomplete'.")

TABLE1_COLUMNS = [("Macro-F1", "macro_f1", "ALL"), ("Micro-F1", "micro_f1", "ALL"), ("Macro-P", "macro_precision", "ALL"),
                  ("Macro-R", "macro_recall", "ALL"), ("Label Acc.", "mean_label_accuracy", "ALL"), ("Exact Match", "subset_accuracy", "ALL")]
TABLE1, TABLE1_NUMERIC = metric_table(["E1", "E2", "E3"], TABLE1_COLUMNS)
TABLE3, TABLE3_NUMERIC = metric_table(["E4", "E5", "E6"], [("Macro-F1", "macro_f1", "ALL"), ("Micro-F1", "micro_f1", "ALL"),
                                                           ("Sample-F1", "samples_f1", "ALL"), ("Hamming Loss", "hamming_loss", "ALL")])
ALL_MAIN_TABLE, ALL_MAIN_NUMERIC = metric_table(MAIN_EXPERIMENTS, TABLE1_COLUMNS + [("Sample-F1", "samples_f1", "ALL"),
                                                                                    ("Weighted-F1", "weighted_f1", "ALL"),
                                                                                    ("Hamming Loss", "hamming_loss", "ALL"),
                                                                                    ("Macro AUC", "macro_roc_auc", "ALL"),
                                                                                    ("Macro AP", "macro_average_precision", "ALL")])
TUNED_MAIN_TABLE, TUNED_MAIN_NUMERIC = metric_table(MAIN_EXPERIMENTS, TABLE1_COLUMNS[:2] + [("Sample-F1", "samples_f1", "ALL")],
                                                    policy="tuned_thresholds")
VALIDATION_MAIN_TABLE, _ = metric_table(MAIN_EXPERIMENTS, TABLE1_COLUMNS[:2], split="validation")


def paired_differences(exp_a: str, exp_b: str, metric: str = "macro_f1", label: str = "ALL", policy: str = "default_threshold",
                       split: str = "test") -> np.ndarray:
    """Per-seed differences a - b over seeds where both runs completed."""
    diffs = []
    for seed in ALL_MODE_SEEDS:
        if usable(exp_a, seed) and usable(exp_b, seed):
            ma, mb = METRICS[(canonical_id(exp_a), seed)], METRICS[(canonical_id(exp_b), seed)]
            pick = (lambda m: m[split][policy]["aggregate"][metric]) if label == "ALL" else (lambda m: m[split][policy]["per_label"][label][metric])
            diffs.append(pick(ma) - pick(mb))
    return np.array(diffs, dtype=float)


TABLE2 = pd.DataFrame([{"Backbone": BACKBONE_DISPLAY_NAMES[b], "Baseline": base, "SACR-BN": sacr,
                        "Baseline Macro-F1": fmt_values(metric_values(base, "macro_f1")),
                        "SACR-BN Macro-F1": fmt_values(metric_values(sacr, "macro_f1")),
                        "Difference (matched seeds)": fmt_values(paired_differences(sacr, base))}
                       for b, (base, sacr) in BACKBONE_PAIRS.items()])
ABLATION_TABLE = pd.DataFrame([{
    "Ablation": e, "Task Attn.": "✓" if EXPERIMENT_REGISTRY[e].use_task_attention else "–",
    "Gate": "✓" if EXPERIMENT_REGISTRY[e].use_sarcasm_gate else "–",
    "Label Relations": "✓" if EXPERIMENT_REGISTRY[e].use_label_relation_attention else "–",
    "Category Task": "✓" if EXPERIMENT_REGISTRY[e].use_auxiliary_category else "–",
    "Val Macro-F1": fmt_values(metric_values(e, "macro_f1", split="validation")),
    "Test Macro-F1": fmt_values(metric_values(e, "macro_f1")),
    "Δ vs A6": fmt_values(paired_differences(e, "A6")) if e != "A6" else "—",
    "Params (M)": (f"{MANIFESTS[(canonical_id(e), REF_SEED)]['parameters']['total'] / 1e6:.2f}" if usable(e, REF_SEED) else "n/a"),
    "New-module params": (f"{MANIFESTS[(canonical_id(e), REF_SEED)]['parameters']['new_modules']:,}" if usable(e, REF_SEED) else "n/a"),
} for e in ABLATION_EXPERIMENTS])

for name, table in [("table1_standard_baselines", TABLE1_NUMERIC), ("table3_sacr_bn_models", TABLE3_NUMERIC),
                    ("main_experiments_all_metrics", ALL_MAIN_NUMERIC), ("main_experiments_tuned_thresholds", TUNED_MAIN_NUMERIC)]:
    write_csv(table, DIRS["metrics"] / f"{name}.csv")
write_csv(TABLE2, DIRS["metrics"] / "table2_baseline_vs_sacr.csv")
write_csv(ABLATION_TABLE, DIRS["ablations"] / "ablation_results.csv")
print("Table 1 - standard transformer baselines (test, threshold 0.5, %):")
display(TABLE1)
print("Table 2 - baseline vs SACR-BN (test macro-F1, %; difference = mean of matched-seed differences):")
display(TABLE2)
print("Table 3 - SACR-BN models (test, threshold 0.5, %; Hamming loss also in %):")
display(TABLE3)
print("Secondary: validation-tuned per-label thresholds (test, %):")
display(TUNED_MAIN_TABLE)
print("Ablations (BanglaBERT; validation and test macro-F1, %):")
display(ABLATION_TABLE)


def load_history(exp_id: str, seed: int) -> Optional[pd.DataFrame]:
    path = run_paths(run_name(canonical_id(exp_id), seed))["history"]
    return pd.read_csv(path) if usable(exp_id, seed) and path.is_file() else None


def plot_learning_curves(column: str, ylabel: str, stem: str, title: str) -> None:
    if not USABLE:
        return
    fig, axes = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_COLUMN_IN, 2.5), sharey=True, layout="constrained")
    drew = False
    for ax, (backbone, (base, sacr)) in zip(axes, BACKBONE_PAIRS.items()):
        for exp_id, style in [(base, "--"), (sacr, "-")]:
            histories = [h for h in (load_history(exp_id, s) for s in ALL_MODE_SEEDS) if h is not None and column in h]
            for history in histories:
                ax.plot(history["epoch"], history[column], style, color=BACKBONE_COLORS[backbone], alpha=0.25, linewidth=0.8)
            if histories:
                mean_curve = pd.concat(histories).groupby("epoch")[column].mean()
                ax.plot(mean_curve.index, mean_curve.values, style, color=BACKBONE_COLORS[backbone], linewidth=1.8, marker="o", markersize=3)
                drew = True
        ax.set_title(BACKBONE_DISPLAY_NAMES[backbone])
        ax.set_xlabel("Epoch")
        ax.set_xlim(0.5, EFFECTIVE["epochs"] + 0.5)
        ax.set_xticks(range(1, EFFECTIVE["epochs"] + 1))
    axes[0].set_ylabel(ylabel)
    handles = [matplotlib.lines.Line2D([], [], color=INK_SECONDARY, linestyle="--", marker="o", markersize=3, label="Standard head (mean; seeds faint)"),
               matplotlib.lines.Line2D([], [], color=INK_SECONDARY, linestyle="-", marker="o", markersize=3, label="SACR-BN (mean; seeds faint)")]
    outside_legend(fig, handles)
    fig.suptitle(title + TITLE_SUFFIX, fontsize=9)
    if drew:
        save_figure(fig, stem, title, result_figure=True)
    else:
        plt.close(fig)


plot_learning_curves("train_loss_total", "Training loss", "fig08_training_loss_curves", "Training loss per epoch")
plot_learning_curves("val_loss_total", "Validation loss", "fig09_validation_loss_curves", "Validation loss per epoch")
plot_learning_curves("val_macro_f1@0.5", "Validation macro-F1", "fig10_validation_macro_f1_curves", "Validation macro-F1 (threshold 0.5) per epoch")


def bar_with_error(ax, x, values_list, color, hatch=None, label=None, width=0.36, annotate=True):
    means = [summary_stats(v)[0] * 100 for v in values_list]
    stds = [summary_stats(v)[1] * 100 for v in values_list]
    bars = ax.bar(x, means, width=width, color=color if not hatch else "white", edgecolor=color, hatch=hatch,
                  linewidth=1.0, label=label, yerr=[s if np.isfinite(s) else np.nan for s in stds], capsize=2,
                  error_kw={"elinewidth": 0.7, "ecolor": INK_SECONDARY})
    for xi, m in zip(x, means):   # missing runs are labelled, never drawn as zero-height bars
        if np.isfinite(m) and annotate:
            ax.text(xi, m + 1.0, f"{m:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK_SECONDARY)
        elif not np.isfinite(m):
            ax.text(xi, 1.0, "n/a", ha="center", va="bottom", fontsize=5.5, color=INK_MUTED, rotation=90)
    return bars


if any(usable(e, s) for e in MAIN_EXPERIMENTS for s in ALL_MODE_SEEDS):
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.4))
    x = np.arange(len(BACKBONE_PAIRS))
    for i, (backbone, (base, sacr)) in enumerate(BACKBONE_PAIRS.items()):
        bar_with_error(ax, [x[i] - 0.19], [metric_values(base, "macro_f1")], BACKBONE_COLORS[backbone], hatch="////",
                       label="Standard head" if i == 0 else None)
        bar_with_error(ax, [x[i] + 0.19], [metric_values(sacr, "macro_f1")], BACKBONE_COLORS[backbone],
                       label="SACR-BN" if i == 0 else None)
    ax.set_xticks(x, [BACKBONE_DISPLAY_NAMES[b] for b in BACKBONE_PAIRS])
    ax.set_ylabel("Test macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    legend_handles = [matplotlib.patches.Patch(facecolor="white", edgecolor=INK_SECONDARY, hatch="////", label="Standard head"),
                      matplotlib.patches.Patch(facecolor=INK_SECONDARY, edgecolor=INK_SECONDARY, label="SACR-BN")]
    ax.legend(handles=legend_handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Model comparison (mean ± s.d. over seeds)" + TITLE_SUFFIX)
    save_figure(fig, "fig11_model_comparison", "Test macro-F1 of E1-E6", result_figure=True)

if any(usable(e, s) for e in ABLATION_EXPERIMENTS for s in ALL_MODE_SEEDS):
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.4))
    x = np.arange(len(ABLATION_EXPERIMENTS))
    bar_with_error(ax, x - 0.19, [metric_values(e, "macro_f1", split="validation") for e in ABLATION_EXPERIMENTS], NEUTRAL_FILL,
                   label="Validation", annotate=False)
    bar_with_error(ax, x + 0.19, [metric_values(e, "macro_f1") for e in ABLATION_EXPERIMENTS], BACKBONE_COLORS["banglabert"], label="Test")
    ax.set_xticks(x, ABLATION_EXPERIMENTS)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("BanglaBERT ablations (mean ± s.d.)" + TITLE_SUFFIX)
    save_figure(fig, "fig16_ablation_study", "Validation and test macro-F1 of ablations A0-A6", result_figure=True)

# %% [markdown]
# ## 22. Per-label evaluation, confusion matrices, ROC and precision–recall curves
#
# Table 4 reports per-label precision, recall, F1, ROC-AUC and average precision on the test partition (threshold 0.5). Confusion matrices and curves use the **reference seed** fixed in Section 3 (not the best test seed).

# %%
_TABLE4_ROWS, _TABLE4_NUMERIC = [], []
for exp_id in MAIN_EXPERIMENTS:
    for label in LABEL_COLUMNS:
        row = {"ID": exp_id, "Model": experiment_label(exp_id), "Label": pretty_label(label)}
        raw = {"experiment": exp_id, "label": label}
        for title, metric in [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("AP", "average_precision")]:
            values = metric_values(exp_id, metric, label)
            row[title] = fmt_values(values)
            raw[f"{metric}_mean"], raw[f"{metric}_std"], raw[f"{metric}_n"] = summary_stats(values)
        _TABLE4_ROWS.append(row)
        _TABLE4_NUMERIC.append(raw)
TABLE4 = pd.DataFrame(_TABLE4_ROWS)
TABLE4_NUMERIC = pd.DataFrame(_TABLE4_NUMERIC)
TABLE4_F1_PIVOT = TABLE4.pivot(index="Label", columns="ID", values="F1").reindex([pretty_label(l) for l in LABEL_COLUMNS])
write_csv(TABLE4_NUMERIC, DIRS["metrics"] / "table4_per_label_metrics.csv")
print("Table 4 - per-label test performance (threshold 0.5, %): F1 overview")
display(TABLE4_F1_PIVOT)
display(TABLE4)

PREDICTION_CACHE: Dict[Tuple[str, int, str], pd.DataFrame] = {}


def load_predictions(exp_id: str, seed: int, split: str = "test") -> Optional[pd.DataFrame]:
    key = (canonical_id(exp_id), seed, split)
    if key not in PREDICTION_CACHE:
        if not usable(exp_id, seed):
            return None
        path = run_paths(run_name(*key[:2]))["val_predictions" if split == "val" else "test_predictions"]
        frame = pd.read_csv(path, dtype={"meme_id": str})
        PREDICTION_CACHE[key] = frame.drop(columns=["result_type"], errors="ignore")
    return PREDICTION_CACHE[key]


if any(usable(e, s) for e in MAIN_EXPERIMENTS for s in ALL_MODE_SEEDS):
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COLUMN_IN, 2.4))
    x = np.arange(len(LABEL_COLUMNS))
    width = 0.13
    for j, exp_id in enumerate(MAIN_EXPERIMENTS):
        spec = EXPERIMENT_REGISTRY[exp_id]
        bar_with_error(ax, x + (j - 2.5) * width, [metric_values(exp_id, "f1", label) for label in LABEL_COLUMNS],
                       BACKBONE_COLORS[spec.backbone], hatch="////" if spec.architecture == "standard" else None,
                       label=f"{exp_id}: {experiment_label(exp_id)}", width=width, annotate=False)
    ax.set_xticks(x, [pretty_label(l) for l in LABEL_COLUMNS])
    ax.set_ylabel("Test F1 (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=6.8)
    ax.set_title("Per-label F1 (mean ± s.d. over seeds; hatched = standard head)" + TITLE_SUFFIX)
    save_figure(fig, "fig12_per_label_f1", "Per-label test F1 for E1-E6", result_figure=True)

for exp_id in ["E6", "E3"]:
    pred = load_predictions(exp_id, REF_SEED)
    if pred is None:
        print(f"{exp_id} seed {REF_SEED}: not completed - confusion matrices and curves skipped.")
        continue
    fig, axes = plt.subplots(1, len(LABEL_COLUMNS), figsize=(IEEE_DOUBLE_COLUMN_IN, 2.0), layout="constrained")
    for ax, label in zip(axes, LABEL_COLUMNS):
        cm = confusion_matrix(pred[f"y_{label}"], pred[f"pred05_{label}"], labels=[0, 1])
        heatmap(cm, annot=True, fmt="d", cmap=SEQ_CMAP, cbar=False, square=True, linewidths=0.8, linecolor="white", ax=ax,
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"], annot_kws={"fontsize": 7})
        ax.set_title(pretty_label(label), fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True" if label == LABEL_COLUMNS[0] else "")
    fig.suptitle(f"Confusion matrices - {exp_id} {experiment_label(exp_id)}, seed {REF_SEED}, threshold 0.5" + TITLE_SUFFIX, fontsize=9)
    save_figure(fig, f"fig13_confusion_matrices_{exp_id}", f"Per-label confusion matrices for {exp_id}", result_figure=True)

    fig_roc, ax_roc = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.8))
    fig_pr, ax_pr = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.8))
    for label in LABEL_COLUMNS:
        y, p = pred[f"y_{label}"].to_numpy(), pred[f"p_{label}"].to_numpy()
        if 0 < y.sum() < len(y):
            fpr, tpr, _ = roc_curve(y, p)
            ax_roc.plot(fpr, tpr, color=LABEL_COLORS[label], label=f"{pretty_label(label)} (AUC {roc_auc_score(y, p):.3f})")
        if y.sum() > 0:
            precision, recall, _ = precision_recall_curve(y, p)
            ax_pr.step(recall, precision, where="post", color=LABEL_COLORS[label],
                       label=f"{pretty_label(label)} (AP {average_precision_score(y, p):.3f}; prev. {y.mean():.2f})")
    ax_roc.plot([0, 1], [0, 1], color=AXIS_COLOR, linewidth=0.8)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    ax_roc.set_title(f"ROC curves - {exp_id}, seed {REF_SEED}" + TITLE_SUFFIX)
    ax_roc.legend(loc="lower right", fontsize=6.5)
    ax_pr.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    ax_pr.set_title(f"Precision-recall curves - {exp_id}, seed {REF_SEED}" + TITLE_SUFFIX)
    ax_pr.legend(loc="lower left", fontsize=6.2)
    save_figure(fig_roc, f"fig14_roc_curves_{exp_id}", f"ROC curves per label for {exp_id}", result_figure=True)
    save_figure(fig_pr, f"fig15_pr_curves_{exp_id}", f"Precision-recall curves per label for {exp_id}", result_figure=True)

# %% [markdown]
# ## 23. Sarcasm-conditioned robustness and minority-label (violence) analysis
#
# **Hate speech under sarcasm.** Test memes are split by their *gold* sarcasm annotation (evaluation-time conditioning only) and hate-speech precision, recall and F1 are computed within each subgroup. The four joint cells (sarcasm × hate) are also reported with their support: for gold-positive cells the relevant quantity is recall (miss rate = 1 − recall), for gold-negative cells the false-positive rate. Small cells are flagged (`n < LOW_SUPPORT_THRESHOLD`) and should not support strong conclusions.
#
# **Violence (rarest label).** Positive support, precision, recall, false negatives and average precision per experiment, the precision–recall curve, and the effect of class weighting measured by the matched comparison E6 (main loss) vs S1 (alternative loss) on the same seeds.

# %%
def binary_scores(y: np.ndarray, y_hat: np.ndarray) -> Dict[str, float]:
    tp = int(((y == 1) & (y_hat == 1)).sum())
    fp = int(((y == 0) & (y_hat == 1)).sum())
    fn = int(((y == 1) & (y_hat == 0)).sum())
    tn = int(((y == 0) & (y_hat == 0)).sum())
    return {"n": len(y), "positives": tp + fn, "negatives": tn + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "f1": float(binary_f1_from_counts(tp, fp, fn)), "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "accuracy": (tp + tn) / len(y) if len(y) else float("nan")}


def sarcasm_subgroup_rows(exp_id: str, seed: int, prefix: str = "pred05_") -> List[Dict[str, Any]]:
    pred = load_predictions(exp_id, seed)
    if pred is None:
        return []
    rows = []
    s, h, h_hat = pred["y_sarcasm"].to_numpy(), pred["y_hate_speech"].to_numpy(), pred[f"{prefix}hate_speech"].to_numpy()
    groups = {"sarcastic (gold)": s == 1, "non-sarcastic (gold)": s == 0,
              "S=1,H=1": (s == 1) & (h == 1), "S=1,H=0": (s == 1) & (h == 0), "S=0,H=1": (s == 0) & (h == 1), "S=0,H=0": (s == 0) & (h == 0)}
    for group, mask in groups.items():
        rows.append({"experiment": exp_id, "seed": seed, "subgroup": group, **binary_scores(h[mask], h_hat[mask])})
    return rows


SUBGROUP_LONG = pd.DataFrame([r for e in MAIN_EXPERIMENTS + ["S1"] for s in ALL_MODE_SEEDS for r in sarcasm_subgroup_rows(e, s)])
if len(SUBGROUP_LONG):
    write_csv(SUBGROUP_LONG, DIRS["metrics"] / "sarcasm_conditioned_hate_speech_per_seed.csv")
    _agg = SUBGROUP_LONG.groupby(["experiment", "subgroup"], sort=False)
    TABLE5 = _agg.agg(support=("n", "mean"), positives=("positives", "mean"), precision=("precision", "mean"), precision_sd=("precision", "std"),
                      recall=("recall", "mean"), recall_sd=("recall", "std"), f1=("f1", "mean"), f1_sd=("f1", "std"),
                      fpr=("fpr", "mean"), seeds=("seed", "nunique")).reset_index()
    TABLE5["low_support"] = TABLE5["support"] < LOW_SUPPORT_THRESHOLD
    write_csv(TABLE5, DIRS["metrics"] / "table5_sarcasm_conditioned_hate_speech.csv")
    print("Hate-speech performance by gold sarcasm subgroup (test, threshold 0.5; means over seeds):")
    display(TABLE5[TABLE5["subgroup"].isin(["sarcastic (gold)", "non-sarcastic (gold)"])].round(4))
    print("Joint sarcasm x hate-speech cells (recall matters for H=1 cells, false-positive rate for H=0 cells):")
    display(TABLE5[~TABLE5["subgroup"].isin(["sarcastic (gold)", "non-sarcastic (gold)"])][
        ["experiment", "subgroup", "support", "recall", "fpr", "f1", "low_support"]].round(4))

    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COLUMN_IN, 2.3))
    exps = [e for e in MAIN_EXPERIMENTS if (SUBGROUP_LONG["experiment"] == e).any()]
    x = np.arange(len(exps))
    for offset, group, color, hatch in [(-0.19, "sarcastic (gold)", INK_SECONDARY, None), (0.19, "non-sarcastic (gold)", INK_MUTED, "////")]:
        vals = [SUBGROUP_LONG[(SUBGROUP_LONG["experiment"] == e) & (SUBGROUP_LONG["subgroup"] == group)]["f1"].to_numpy() for e in exps]
        bar_with_error(ax, x + offset, vals, color, hatch=hatch, label=f"Hate-speech F1, {group}")
    ax.set_xticks(x, [f"{e}\n{BACKBONE_DISPLAY_NAMES[EXPERIMENT_REGISTRY[e].backbone]}\n"
                      f"{'SACR-BN' if EXPERIMENT_REGISTRY[e].architecture == 'sacr' else 'standard'}" for e in exps], fontsize=6.5)
    ax.set_ylabel("Test F1 (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Hate-speech F1 on sarcastic vs. non-sarcastic memes (mean ± s.d.)" + TITLE_SUFFIX)
    save_figure(fig, "fig17_sarcasm_subgroups", "Hate-speech F1 conditioned on gold sarcasm", result_figure=True)
else:
    TABLE5 = pd.DataFrame()
    print("No completed runs: sarcasm-conditioned analysis skipped.")

_VIOLENCE_ROWS = []
for exp_id in MAIN_EXPERIMENTS + ["S1"]:
    row = {"ID": exp_id, "Model": experiment_label(exp_id), "Loss": EXPERIMENT_REGISTRY[exp_id].loss_type}
    for title, metric, policy in [("Pos. support", "support_positive", "default_threshold"), ("Precision", "precision", "default_threshold"),
                                  ("Recall", "recall", "default_threshold"), ("F1", "f1", "default_threshold"),
                                  ("False negatives", "fn", "default_threshold"), ("AP", "average_precision", "default_threshold"),
                                  ("Recall (tuned thr.)", "recall", "tuned_thresholds"), ("F1 (tuned thr.)", "f1", "tuned_thresholds")]:
        values = metric_values(exp_id, metric, "violent", policy=policy)
        row[title] = (fmt_values(values, scale=1, digits=1) if metric in ("support_positive", "fn") else fmt_values(values))
    _VIOLENCE_ROWS.append(row)
VIOLENCE_TABLE = pd.DataFrame(_VIOLENCE_ROWS)
write_csv(VIOLENCE_TABLE, DIRS["metrics"] / "violence_minority_label_analysis.csv")
print("Violence (minority label) on the test partition (% except counts):")
display(VIOLENCE_TABLE)

CLASS_WEIGHTING_EFFECT = pd.DataFrame([{
    "Metric": f"{name} ({label})", f"E6 ({EXPERIMENT_REGISTRY['E6'].loss_type})": fmt_values(metric_values("E6", metric, label, split=split)),
    f"S1 ({EXPERIMENT_REGISTRY['S1'].loss_type})": fmt_values(metric_values("S1", metric, label, split=split)),
    "E6 − S1 (matched seeds)": fmt_values(paired_differences("E6", "S1", metric, label, split=split)), "split": split}
    for split in ("validation", "test")
    for name, metric, label in [("Macro-F1", "macro_f1", "ALL"), ("F1", "f1", "violent"), ("Recall", "recall", "violent"),
                                ("Precision", "precision", "violent"), ("AP", "average_precision", "violent"),
                                ("F1", "f1", "sarcasm"), ("F1", "f1", "funny")]])
write_csv(CLASS_WEIGHTING_EFFECT, DIRS["metrics"] / "class_weighting_effect_E6_vs_S1.csv")
print("Effect of the loss weighting (E6 vs S1, %):")
display(CLASS_WEIGHTING_EFFECT)

_curves = [(e, load_predictions(e, REF_SEED)) for e in ["E3", "E6", "S1"]]
_curves = [(e, p) for e, p in _curves if p is not None and p["y_violent"].sum() > 0]
if _curves:
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.6))
    styles = {"E3": (BACKBONE_COLORS["banglabert"], "--"), "E6": (BACKBONE_COLORS["banglabert"], "-"), "S1": (PALETTE["violet"], "-")}
    for exp_id, pred in _curves:
        precision, recall, _ = precision_recall_curve(pred["y_violent"], pred["p_violent"])
        color, style = styles[exp_id]
        ax.step(recall, precision, where="post", color=color, linestyle=style,
                label=f"{exp_id} {experiment_label(exp_id)} (AP {average_precision_score(pred['y_violent'], pred['p_violent']):.3f})")
    prevalence = _curves[0][1]["y_violent"].mean()
    ax.axhline(prevalence, color=AXIS_COLOR, linewidth=0.8)
    ax.text(0.99, prevalence, f" prevalence {prevalence:.3f}", ha="right", va="bottom", fontsize=6.5, color=INK_MUTED)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.01))
    ax.set_title(f"Violence: precision-recall (seed {REF_SEED})" + TITLE_SUFFIX)
    ax.legend(loc="upper right", fontsize=6.2)
    save_figure(fig, "fig18_violence_pr_curves", "Precision-recall curves for the violent label", result_figure=True)

# %% [markdown]
# ## 24. Auxiliary category prediction and category-conditioned evaluation
#
# The nine-way auxiliary head is evaluated as a multiclass problem (accuracy, macro-F1, per-category precision/recall/F1, confusion matrix) for every experiment that has it. Separately, the five main labels are evaluated **within** each gold content category for E3 and E6. Within small categories some labels have no positive example, so the category-conditioned macro-F1 averages only labels with at least one positive in that category, and micro-F1 is shown alongside; categories below `LOW_SUPPORT_THRESHOLD` test memes are flagged.

# %%
_CATEGORY_EXPERIMENTS = [e for e in list(EXPERIMENT_REGISTRY) if not EXPERIMENT_REGISTRY[e].alias_of
                         and EXPERIMENT_REGISTRY[e].architecture == "sacr" and EXPERIMENT_REGISTRY[e].use_auxiliary_category]
CATEGORY_TABLE = pd.DataFrame([{"ID": e, "Model": experiment_label(e),
                                "Category accuracy": fmt_values(metric_values(e, "accuracy", "CATEGORY", policy="argmax")),
                                "Category macro-F1": fmt_values(metric_values(e, "macro_f1", "CATEGORY", policy="argmax")),
                                "Category weighted-F1": fmt_values(metric_values(e, "weighted_f1", "CATEGORY", policy="argmax"))}
                               for e in _CATEGORY_EXPERIMENTS])
write_csv(CATEGORY_TABLE, DIRS["metrics"] / "auxiliary_category_performance.csv")
print("Auxiliary nine-category task (test, %):")
display(CATEGORY_TABLE)

if usable("E6", REF_SEED) and "category" in METRICS[("E6", REF_SEED)]["test"]:
    _cat = METRICS[("E6", REF_SEED)]["test"]["category"]
    CATEGORY_PER_CLASS = pd.DataFrame(_cat["per_category"]).T.rename_axis("category").reset_index()
    write_csv(CATEGORY_PER_CLASS, DIRS["metrics"] / f"category_per_class_E6_seed{REF_SEED}.csv")
    display(CATEGORY_PER_CLASS.round(4))
    cm = np.array(_cat["confusion_matrix"])
    row_share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN + 0.6, 3.3))
    heatmap(row_share * 100, annot=cm, fmt="d", cmap=SEQ_CMAP, vmin=0, vmax=100, linewidths=0.6, linecolor="white", ax=ax,
                xticklabels=CATEGORY_NAMES, yticklabels=CATEGORY_NAMES, cbar_kws={"label": "Row share (%)", "shrink": 0.8},
                annot_kws={"fontsize": 6.2})
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.tick_params(axis="x", rotation=40, labelsize=6.5)
    ax.tick_params(axis="y", labelsize=6.5)
    ax.set_title(f"Auxiliary category confusion (E6, seed {REF_SEED}; counts)" + TITLE_SUFFIX)
    save_figure(fig, "fig19_category_confusion_matrix", "Nine-category confusion matrix of the auxiliary head", result_figure=True)


def category_conditioned_rows(exp_id: str, seed: int) -> List[Dict[str, Any]]:
    pred = load_predictions(exp_id, seed)
    if pred is None:
        return []
    rows = []
    for category in CATEGORY_NAMES:
        part = pred[pred["category_true"] == category]
        if len(part) == 0:
            continue
        y = part[[f"y_{l}" for l in LABEL_COLUMNS]].to_numpy()
        y_hat = part[[f"pred05_{l}" for l in LABEL_COLUMNS]].to_numpy()
        tp, fp, fn = ((y == 1) & (y_hat == 1)).sum(0), ((y == 0) & (y_hat == 1)).sum(0), ((y == 1) & (y_hat == 0)).sum(0)
        f1 = binary_f1_from_counts(tp, fp, fn)
        with_pos = y.sum(0) > 0
        rows.append({"experiment": exp_id, "seed": seed, "category": category, "support": len(part),
                     "labels_with_positives": int(with_pos.sum()),
                     "macro_f1_labels_with_positives": float(f1[with_pos].mean()) if with_pos.any() else float("nan"),
                     "micro_f1": float(binary_f1_from_counts(tp.sum(), fp.sum(), fn.sum())),
                     **{f"f1_{l}": float(f1[k]) if with_pos[k] else float("nan") for k, l in enumerate(LABEL_COLUMNS)}})
    return rows


CATEGORY_CONDITIONED_LONG = pd.DataFrame([r for e in ["E3", "E6"] for s in ALL_MODE_SEEDS for r in category_conditioned_rows(e, s)])
if len(CATEGORY_CONDITIONED_LONG):
    CATEGORY_CONDITIONED = (CATEGORY_CONDITIONED_LONG.groupby(["experiment", "category"], sort=False)
                            .agg(support=("support", "mean"), macro_f1=("macro_f1_labels_with_positives", "mean"),
                                 macro_f1_sd=("macro_f1_labels_with_positives", "std"), micro_f1=("micro_f1", "mean"),
                                 seeds=("seed", "nunique")).reset_index())
    CATEGORY_CONDITIONED["low_support"] = CATEGORY_CONDITIONED["support"] < LOW_SUPPORT_THRESHOLD
    write_csv(CATEGORY_CONDITIONED_LONG, DIRS["metrics"] / "category_conditioned_main_labels_per_seed.csv")
    write_csv(CATEGORY_CONDITIONED, DIRS["metrics"] / "category_conditioned_main_labels.csv")
    display(CATEGORY_CONDITIONED.round(4))
    fig, ax = plt.subplots(figsize=(IEEE_DOUBLE_COLUMN_IN, 2.3))
    x = np.arange(len(CATEGORY_NAMES))
    for offset, exp_id, hatch in [(-0.19, "E3", "////"), (0.19, "E6", None)]:
        vals = [CATEGORY_CONDITIONED_LONG[(CATEGORY_CONDITIONED_LONG["experiment"] == exp_id) &
                                          (CATEGORY_CONDITIONED_LONG["category"] == c)]["macro_f1_labels_with_positives"].to_numpy()
                for c in CATEGORY_NAMES]
        bar_with_error(ax, x + offset, vals, BACKBONE_COLORS["banglabert"], hatch=hatch, label=f"{exp_id} {experiment_label(exp_id)}", annotate=False)
    supports = CATEGORY_CONDITIONED.groupby("category")["support"].first().reindex(CATEGORY_NAMES)
    ax.set_xticks(x, [f"{c}\n(n={int(n) if np.isfinite(n) else 0})" for c, n in zip(CATEGORY_NAMES, supports)], fontsize=6.3)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title("Main-label macro-F1 within each content category (labels with positives only)" + TITLE_SUFFIX)
    save_figure(fig, "fig20_category_conditioned_f1", "Category-conditioned macro-F1 for E3 and E6", result_figure=True)

# %% [markdown]
# ## 25. Explainability: Integrated Gradients and interaction diagnostics
#
# **Method.** Integrated Gradients (Sundararajan et al., 2017) attributes the *pre-sigmoid logit* of one label of the trained E6 model (reference seed) to input tokens. Gradients are never taken with respect to integer token IDs: the path integral runs in the **word-embedding space** (`encoder.get_input_embeddings()` output) from a baseline in which every non-special token is replaced by `[PAD]` (`[CLS]`/`[SEP]` kept, same attention mask) to the actual input. Captum's `LayerIntegratedGradients` is used when installed; otherwise an in-notebook implementation of the same algorithm (trapezoidal rule) is used and labelled as such. The completeness gap (sum of attributions minus the logit difference) is reported for every example. Token attributions are summed over embedding dimensions; red = pushes the logit up, blue = pushes it down.
#
# **Example selection** is a fixed rule applied to the test predictions (not chosen by how attributions look): for each target label, the most confident true positive, the most confident false positive, the most confident false negative and — for hate speech — the most confident sarcastic hate-speech true positive.
#
# **Interpretation caveat.** Attributions, attention weights and gate activations are diagnostic evidence about what the network is sensitive to. They are not proof of causal reasoning, they depend on the baseline choice, and attention weights in particular are not faithful explanations by themselves. Bangla tokens in matplotlib figures are shown without complex-script shaping (matplotlib does not shape Bengali conjuncts); the HTML export renders the same attributions with correct shaping in a browser.

# %%
def find_bengali_font():
    """Return a FontProperties with Bengali glyph coverage, downloading Noto Sans Bengali if allowed; else None."""
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font

    def covers_bengali(path: str) -> bool:
        try:
            return 0x0995 in FT2Font(path).get_charmap()
        except Exception:
            return False

    for path in font_manager.findSystemFonts(fontext="ttf"):
        if any(key in Path(path).name.lower() for key in ("bengali", "bangla", "kalpurush", "solaiman", "vrinda", "nirmala", "mukti", "freeserif")):
            if covers_bengali(path):
                return font_manager.FontProperties(fname=path)
    if DOWNLOAD_BENGALI_FONT:
        import urllib.request
        target = DIRS["explainability"] / "fonts" / "NotoSansBengali-Regular.ttf"
        target.parent.mkdir(parents=True, exist_ok=True)
        urls = ["https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts/NotoSansBengali/hinted/ttf/NotoSansBengali-Regular.ttf",
                "https://github.com/notofonts/notofonts.github.io/raw/main/fonts/NotoSansBengali/hinted/ttf/NotoSansBengali-Regular.ttf",
                "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansbengali/NotoSansBengali%5Bwdth%2Cwght%5D.ttf"]
        for url in urls:
            if target.is_file() and covers_bengali(str(target)):
                break
            try:
                urllib.request.urlretrieve(url, target)
            except Exception:
                continue
        if target.is_file() and covers_bengali(str(target)):
            font_manager.fontManager.addfont(str(target))
            return font_manager.FontProperties(fname=str(target))
    return None


def baseline_ids_for(input_ids: torch.Tensor, tokenizer) -> torch.Tensor:
    special = torch.tensor(tokenizer.get_special_tokens_mask(input_ids[0].tolist(), already_has_special_tokens=True), dtype=torch.bool)
    baseline = input_ids.clone()
    baseline[0, ~special.to(baseline.device)] = tokenizer.pad_token_id
    return baseline


def integrated_gradients_manual(model, input_ids, attention_mask, baseline_ids, label_index: int, n_steps: int, batch_size: int):
    layer = model.encoder.get_input_embeddings()
    with torch.no_grad():
        x, x0 = layer(input_ids), layer(baseline_ids)
    alphas = torch.linspace(0.0, 1.0, n_steps + 1, device=input_ids.device)
    weights = torch.full_like(alphas, 1.0 / n_steps)
    weights[0] = weights[-1] = 0.5 / n_steps
    total = torch.zeros_like(x)
    for start in range(0, len(alphas), batch_size):
        a, w = alphas[start:start + batch_size], weights[start:start + batch_size]
        interpolated = (x0 + a.view(-1, 1, 1) * (x - x0)).detach().requires_grad_(True)
        handle = layer.register_forward_hook(lambda module, inputs, output: interpolated)
        try:
            with torch.enable_grad():
                out = model(input_ids.expand(len(a), -1), attention_mask.expand(len(a), -1))["logits"][:, label_index]
                grads = torch.autograd.grad(out.sum(), interpolated)[0]
        finally:
            handle.remove()
        total += (w.view(-1, 1, 1) * grads).sum(0, keepdim=True)
    return ((x - x0) * total).sum(-1)[0].detach()


def integrated_gradients(model, input_ids, attention_mask, baseline_ids, label_index: int, n_steps: int):
    """Token attributions for one label logit; returns (attributions [T], completeness gap, method name)."""
    model.eval()
    if CAPTUM_AVAILABLE:
        from captum.attr import LayerIntegratedGradients
        forward = lambda ids, mask: model(ids, mask)["logits"][:, label_index]  # noqa: E731
        lig = LayerIntegratedGradients(forward, model.encoder.get_input_embeddings())
        attributions = lig.attribute(inputs=input_ids, baselines=baseline_ids, additional_forward_args=(attention_mask,),
                                     n_steps=n_steps, internal_batch_size=IG_INTERNAL_BATCH_SIZE)
        token_attributions = attributions.sum(-1)[0].detach()
        method = "Integrated Gradients (Captum LayerIntegratedGradients on word embeddings, Gauss-Legendre)"
    else:
        token_attributions = integrated_gradients_manual(model, input_ids, attention_mask, baseline_ids, label_index, n_steps,
                                                         IG_INTERNAL_BATCH_SIZE)
        method = "Integrated Gradients (in-notebook implementation on word embeddings, trapezoidal rule)"
    with torch.no_grad():
        logit = float(model(input_ids, attention_mask)["logits"][0, label_index])
        baseline_logit = float(model(baseline_ids, attention_mask)["logits"][0, label_index])
    gap = float(token_attributions.sum()) - (logit - baseline_logit)
    return token_attributions.cpu().numpy(), gap, method, logit, baseline_logit


def select_explanation_examples(pred: pd.DataFrame) -> List[Tuple[str, str, int]]:
    chosen = []
    for label in IG_TARGET_LABELS:
        y, p, y_hat = pred[f"y_{label}"], pred[f"p_{label}"], pred[f"pred05_{label}"]
        rules = [("most confident true positive", (y == 1) & (y_hat == 1), False),
                 ("most confident false positive", (y == 0) & (y_hat == 1), False),
                 ("most confident false negative", (y == 1) & (y_hat == 0), True)]
        if label == "hate_speech":
            rules.append(("most confident sarcastic hate-speech true positive", (y == 1) & (y_hat == 1) & (pred["y_sarcasm"] == 1), False))
        picked = []
        for description, mask, ascending in rules:
            candidates = pred[mask & ~pred["row_uid"].isin([r for _, _, r in picked])].sort_values(f"p_{label}", ascending=ascending)
            if len(candidates):
                picked.append((label, description, int(candidates.iloc[0]["row_uid"])))
        chosen += picked[:IG_EXAMPLES_PER_LABEL]
    return chosen


def attribution_html(records: List[Dict[str, Any]]) -> str:
    blocks = []
    for rec in records:
        scale = max(1e-12, max(abs(a) for a in rec["attributions"]))
        spans = []
        for token, value in zip(rec["tokens"], rec["attributions"]):
            alpha = min(1.0, abs(value) / scale)
            rgb = "227,73,72" if value > 0 else "42,120,214"
            shown = html.escape(token[2:] if token.startswith("##") else token)
            gap = "" if token.startswith("##") else " "
            spans.append(f'{gap}<span style="background: rgba({rgb},{alpha:.2f}); padding:1px 2px; border-radius:3px" '
                         f'title="{value:+.4f}">{shown}</span>')
        blocks.append(f"<div style='margin:14px 0;font-family:\"Noto Sans Bengali\",\"Nirmala UI\",sans-serif'>"
                      f"<div style='font-size:13px;color:#52514e'>meme_id {html.escape(str(rec['meme_id']))} · label <b>{rec['label']}</b> · "
                      f"{html.escape(rec['selection'])} · gold={rec['gold']} · p={rec['probability']:.3f} · gap={rec['completeness_gap']:+.4f}</div>"
                      f"<div style='font-size:18px;line-height:2'>{''.join(spans)}</div></div>")
    legend = ("<p style='font-family:sans-serif;font-size:13px'>Integrated Gradients token attributions (red: raises the label logit; "
              "blue: lowers it). Diagnostic evidence only - not proof of causal reasoning.</p>")
    stamp = f"<p style='color:#e34948'>{RESULT_STAMP}</p>" if IS_DIAGNOSTIC else ""
    return f"<html><head><meta charset='utf-8'><title>SACR-BN Integrated Gradients</title></head><body>{stamp}{legend}{''.join(blocks)}</body></html>"


EXPLANATIONS: List[Dict[str, Any]] = []
if not RUN_EXPLAINABILITY:
    print("RUN_EXPLAINABILITY=False: section skipped.")
elif not run_paths(run_name("E6", REF_SEED))["checkpoint"].joinpath("model_state.pt").is_file() or not usable("E6", REF_SEED):
    print(f"No saved E6 checkpoint for the reference seed {REF_SEED} (CHECKPOINT_POLICY={CHECKPOINT_POLICY!r} or run not completed): "
          "Integrated Gradients skipped. Attention diagnostics below use saved predictions.")
else:
    _model, _spec = load_checkpoint(run_name("E6", REF_SEED))
    _model.float()
    _tokenizer = get_tokenizer("banglabert")
    _pred = load_predictions("E6", REF_SEED)
    _texts = DF.set_index("row_uid")
    BENGALI_FONT = find_bengali_font()
    for label, selection, row_uid in select_explanation_examples(_pred):
        k = LABEL_COLUMNS.index(label)
        text = backbone_texts(_texts.loc[[row_uid]].reset_index(), "banglabert")[0]
        encoded = _tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        ids, mask = encoded["input_ids"].to(DEVICE), encoded["attention_mask"].to(DEVICE)
        attributions, gap, method, logit, base_logit = integrated_gradients(_model, ids, mask, baseline_ids_for(ids, _tokenizer), k, EFFECTIVE["ig_n_steps"])
        stored = float(_pred.loc[_pred["row_uid"] == row_uid, f"p_{label}"].iloc[0])
        EXPLANATIONS.append({"label": label, "selection": selection, "row_uid": row_uid, "meme_id": _texts.loc[row_uid, ID_COLUMN],
                             "gold": int(_pred.loc[_pred["row_uid"] == row_uid, f"y_{label}"].iloc[0]),
                             "probability": 1 / (1 + math.exp(-logit)), "stored_test_probability": stored, "logit": logit,
                             "baseline_logit": base_logit, "completeness_gap": gap, "method": method, "n_steps": EFFECTIVE["ig_n_steps"],
                             "tokens": _tokenizer.convert_ids_to_tokens(ids[0].tolist()), "attributions": attributions.tolist()})
    del _model
    release_memory()
    if EXPLANATIONS:
        _rows = [{"example": i, "meme_id": e["meme_id"], "label": e["label"], "selection": e["selection"], "position": j, "token": t,
                  "attribution": a, "method": e["method"]}
                 for i, e in enumerate(EXPLANATIONS) for j, (t, a) in enumerate(zip(e["tokens"], e["attributions"]))]
        write_csv(pd.DataFrame(_rows), DIRS["explainability"] / "integrated_gradients_token_attributions.csv")
        write_json(DIRS["explainability"] / "integrated_gradients_summary.json",
                   [{k: v for k, v in e.items() if k not in ("tokens", "attributions")} for e in EXPLANATIONS])
        _page = attribution_html(EXPLANATIONS)
        (DIRS["explainability"] / "integrated_gradients_examples.html").write_text(_page, encoding="utf-8")
        if SHOW_INLINE:
            display(HTML(_page))
        print("Method:", EXPLANATIONS[0]["method"])
        display(pd.DataFrame([{k: e[k] for k in ("label", "selection", "meme_id", "gold", "probability", "stored_test_probability",
                                                  "completeness_gap")} for e in EXPLANATIONS]).round(4))
        for i, e in enumerate(EXPLANATIONS):
            tokens, values = e["tokens"][:40], np.array(e["attributions"][:40])
            fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, max(2.0, 0.16 * len(tokens) + 0.8)))
            y_pos = np.arange(len(tokens))[::-1]
            ax.barh(y_pos, values, color=[PALETTE["red"] if v > 0 else PALETTE["blue"] for v in values], height=0.7)
            ax.axvline(0, color=AXIS_COLOR, linewidth=0.8)
            if BENGALI_FONT is not None:
                ax.set_yticks(y_pos, tokens)
                for tick in ax.get_yticklabels():
                    tick.set_fontproperties(BENGALI_FONT)
                    tick.set_fontsize(6.5)
            else:
                ax.set_yticks(y_pos, [f"t{j}" for j in range(len(tokens))])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, symmetric=True))
            ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2))
            ax.set_xlabel(f"IG attribution to the '{e['label']}' logit")
            ax.grid(axis="y", visible=False)
            ax.set_title(f"meme {e['meme_id']}: {e['selection']} (p={e['probability']:.2f})" + TITLE_SUFFIX, fontsize=7.5)
            save_figure(fig, f"fig21_integrated_gradients_{i:02d}_{e['label']}", f"IG token attributions, example {i}", result_figure=True)

_E6_REF = load_predictions("E6", REF_SEED)
if _E6_REF is not None and any(c.startswith("rel_") for c in _E6_REF.columns):
    def mean_relation(frame: pd.DataFrame) -> pd.DataFrame:
        matrix = np.full((len(LABEL_COLUMNS), len(LABEL_COLUMNS)), np.nan)
        for a, target in enumerate(LABEL_COLUMNS):
            for b, source in enumerate(LABEL_COLUMNS):
                if a != b:
                    matrix[a, b] = frame[f"rel_{target}__from__{source}"].mean()
        return pd.DataFrame(matrix, index=[pretty_label(l) for l in LABEL_COLUMNS], columns=[pretty_label(l) for l in LABEL_COLUMNS])

    _relation_views = {"All test memes": _E6_REF, "Sarcastic (gold)": _E6_REF[_E6_REF["y_sarcasm"] == 1],
                       "Non-sarcastic (gold)": _E6_REF[_E6_REF["y_sarcasm"] == 0]}
    fig, axes = plt.subplots(1, 3, figsize=(IEEE_DOUBLE_COLUMN_IN, 2.9), layout="constrained")
    for ax, (title, frame) in zip(axes, _relation_views.items()):
        matrix = mean_relation(frame)
        write_csv(matrix.reset_index().rename(columns={"index": "attending_task"}),
                  DIRS["explainability"] / f"label_relation_attention_{re.sub(r'[^a-z]+', '_', title.lower()).strip('_')}.csv")
        heatmap(matrix * 100, annot=True, fmt=".0f", cmap=SEQ_CMAP, vmin=0, vmax=100, cbar=False, square=True, linewidths=0.8,
                    linecolor="white", ax=ax, annot_kws={"fontsize": 6.3}, yticklabels=ax is axes[0])
        ax.set_title(f"{title} (n={len(frame)})", fontsize=7.5)
        ax.set_xlabel("attended task (key)")
        ax.set_ylabel("attending task (query)" if ax is axes[0] else "")
        ax.grid(False)
        ax.tick_params(axis="x", rotation=40, labelsize=6.3)
        ax.tick_params(axis="y", labelsize=6.3)
    fig.suptitle(f"Mean label-relation attention (%) of E6, seed {REF_SEED}; diagonal masked by design" + TITLE_SUFFIX, fontsize=8.5)
    save_figure(fig, "fig22_label_relation_attention", "Average sample-dependent label-relation attention", result_figure=True)

if _E6_REF is not None and any(c.startswith("gate_mean_") for c in _E6_REF.columns):
    _targets = [l for l in LABEL_COLUMNS if l != "sarcasm"]
    GATE_SUMMARY = pd.DataFrame([{"task": pretty_label(t), "group": group, "mean_gate": frame[f"gate_mean_{t}"].mean(),
                                  "sd_gate": frame[f"gate_mean_{t}"].std(), "n": len(frame)}
                                 for t in _targets for group, frame in [("sarcastic (gold)", _E6_REF[_E6_REF["y_sarcasm"] == 1]),
                                                                         ("non-sarcastic (gold)", _E6_REF[_E6_REF["y_sarcasm"] == 0])]])
    GATE_SUMMARY["prelim_sarcasm_auc"] = (roc_auc_score(_E6_REF["y_sarcasm"], _E6_REF["sarcasm_prelim_prob"])
                                          if "sarcasm_prelim_prob" in _E6_REF and 0 < _E6_REF["y_sarcasm"].sum() < len(_E6_REF) else np.nan)
    write_csv(GATE_SUMMARY, DIRS["explainability"] / "sarcasm_gate_activation_summary.csv")
    display(GATE_SUMMARY.round(4))
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.2))
    x = np.arange(len(_targets))
    for offset, group, color, hatch in [(-0.19, "sarcastic (gold)", INK_SECONDARY, None), (0.19, "non-sarcastic (gold)", INK_MUTED, "////")]:
        part = GATE_SUMMARY[GATE_SUMMARY["group"] == group]
        ax.bar(x + offset, part["mean_gate"], width=0.36, color=color if not hatch else "white", edgecolor=color, hatch=hatch,
               yerr=part["sd_gate"], capsize=2, error_kw={"elinewidth": 0.7, "ecolor": INK_SECONDARY}, label=group)
    ax.set_xticks(x, [pretty_label(t) for t in _targets])
    ax.set_ylabel("Mean gate value")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.set_title(f"Sarcasm-gate activation by gold sarcasm (E6, seed {REF_SEED})" + TITLE_SUFFIX, fontsize=8)
    save_figure(fig, "fig23_sarcasm_gate_activation", "Mean sarcasm-gate activation per task", result_figure=True)

# %% [markdown]
# ## 26. Error analysis
#
# Exports for manual inspection (primary model E6, reference seed, threshold 0.5), each row carrying the original `meme_id`, Bangla text and — **for human readers only, never a model input** — the English translation: fully correct examples, false positives and false negatives per label, disagreements between E3 and E6 (cross-model conflicting predictions), seed-to-seed disagreements of E6, sarcasm-and-hate-speech cases, difficult violence cases (missed positives with the lowest probabilities, false alarms with the highest), and test records that belong to duplicate groups with conflicting annotations. The supplied annotations are treated as ground truth; some disagreements may reflect annotation noise, which this analysis can flag but not resolve.

# %%
ERROR_ANALYSIS_FILES = {}
_E6 = load_predictions("E6", REF_SEED)
if _E6 is None:
    print(f"E6 seed {REF_SEED} not completed: error analysis skipped.")
else:
    _text_cols = DF[["row_uid", TEXT_COLUMN, "english_translation", CATEGORY_COLUMN]].rename(
        columns={TEXT_COLUMN: "bengali_text", "english_translation": "english_translation_for_reading_only"})
    _E6_TEXT = _E6.merge(_text_cols, on="row_uid", how="left")
    _y = _E6_TEXT[[f"y_{l}" for l in LABEL_COLUMNS]].to_numpy()
    _p = _E6_TEXT[[f"pred05_{l}" for l in LABEL_COLUMNS]].to_numpy()
    _base_cols = ["row_uid", "meme_id", "bengali_text", "english_translation_for_reading_only", CATEGORY_COLUMN]

    def export(frame: pd.DataFrame, name: str) -> None:
        ERROR_ANALYSIS_FILES[name] = len(frame)
        write_csv(frame, DIRS["error_analysis"] / f"{name}.csv")

    export(_E6_TEXT[(_y == _p).all(1)][_base_cols + [f"y_{l}" for l in LABEL_COLUMNS] + [f"p_{l}" for l in LABEL_COLUMNS]],
           f"E6_seed{REF_SEED}_fully_correct")
    _errors = []
    for k, label in enumerate(LABEL_COLUMNS):
        for kind, mask in [("false_positive", (_y[:, k] == 0) & (_p[:, k] == 1)), ("false_negative", (_y[:, k] == 1) & (_p[:, k] == 0))]:
            part = _E6_TEXT[mask][_base_cols + [f"p_{label}"]].rename(columns={f"p_{label}": "probability"})
            _errors.append(part.assign(label=label, error_type=kind))
    _errors = pd.concat(_errors, ignore_index=True)
    export(_errors[_errors["error_type"] == "false_positive"].sort_values(["label", "probability"], ascending=[True, False]),
           f"E6_seed{REF_SEED}_false_positives")
    export(_errors[_errors["error_type"] == "false_negative"].sort_values(["label", "probability"]), f"E6_seed{REF_SEED}_false_negatives")
    _E3 = load_predictions("E3", REF_SEED)
    if _E3 is not None:
        _cmp = _E6_TEXT.merge(_E3[["row_uid"] + [f"pred05_{l}" for l in LABEL_COLUMNS] + [f"p_{l}" for l in LABEL_COLUMNS]],
                              on="row_uid", suffixes=("_E6", "_E3"))
        _rows = []
        for label in LABEL_COLUMNS:
            differ = _cmp[f"pred05_{label}_E6"] != _cmp[f"pred05_{label}_E3"]
            part = _cmp[differ][_base_cols + [f"y_{label}", f"p_{label}_E3", f"p_{label}_E6"]].rename(
                columns={f"y_{label}": "gold", f"p_{label}_E3": "prob_E3", f"p_{label}_E6": "prob_E6"})
            part["correct_model"] = np.where((part["prob_E6"] >= DEFAULT_THRESHOLD).astype(int) == part["gold"], "E6", "E3")
            _rows.append(part.assign(label=label))
        export(pd.concat(_rows, ignore_index=True), f"E3_vs_E6_disagreements_seed{REF_SEED}")
    _seed_preds = {s: load_predictions("E6", s) for s in ALL_MODE_SEEDS if usable("E6", s)}
    if len(_seed_preds) > 1:
        _stack = None
        for s, frame in _seed_preds.items():
            part = frame[["row_uid"] + [f"pred05_{l}" for l in LABEL_COLUMNS]].rename(columns={f"pred05_{l}": f"{l}_seed{s}" for l in LABEL_COLUMNS})
            _stack = part if _stack is None else _stack.merge(part, on="row_uid")
        _unstable = np.zeros(len(_stack), dtype=bool)
        for label in LABEL_COLUMNS:
            _unstable |= _stack[[f"{label}_seed{s}" for s in _seed_preds]].nunique(axis=1).to_numpy() > 1
        export(_stack[_unstable].merge(_text_cols, on="row_uid"), "E6_seed_disagreements")
    export(_E6_TEXT[(_E6_TEXT["y_sarcasm"] == 1) & ((_E6_TEXT["y_hate_speech"] == 1) | (_E6_TEXT["pred05_hate_speech"] == 1))][
        _base_cols + ["y_sarcasm", "y_hate_speech", "p_sarcasm", "p_hate_speech", "pred05_hate_speech"]], f"E6_seed{REF_SEED}_sarcasm_hate_cases")
    _viol = _E6_TEXT[_base_cols + ["y_violent", "p_violent", "pred05_violent"]]
    export(pd.concat([_viol[(_viol["y_violent"] == 1) & (_viol["pred05_violent"] == 0)].sort_values("p_violent").assign(case="missed_violence"),
                      _viol[(_viol["y_violent"] == 0) & (_viol["pred05_violent"] == 1)].sort_values("p_violent", ascending=False)
                      .assign(case="false_violence_alarm")]), f"E6_seed{REF_SEED}_difficult_violence_cases")
    _conflict_uids = set()
    if len(DUPLICATE_GROUPS):
        for uids in DUPLICATE_GROUPS.loc[DUPLICATE_GROUPS["label_conflict"], "row_uids"]:
            _conflict_uids |= {int(u) for u in uids.split()}
    export(_E6_TEXT[_E6_TEXT["row_uid"].isin(_conflict_uids)][_base_cols + [f"y_{l}" for l in LABEL_COLUMNS] + [f"pred05_{l}" for l in LABEL_COLUMNS]],
           f"E6_seed{REF_SEED}_annotation_conflict_group_cases")
    print("Error-analysis exports (rows):", ERROR_ANALYSIS_FILES)
    display(_errors.groupby(["label", "error_type"]).size().unstack(fill_value=0))
    display(_errors.sort_values("probability", ascending=False).head(5)[["meme_id", "label", "error_type", "probability", "bengali_text"]])

# %% [markdown]
# ## 27. Statistical summaries and paired bootstrap confidence intervals
#
# **Seed variability:** mean, sample s.d. (ddof = 1), minimum, maximum and number of completed seeds for each experiment and key metric (test, threshold 0.5).
#
# **Paired cluster bootstrap** for differences in test macro-F1 between matched configurations (each SACR-BN model vs. its baseline, BanglaBERT vs. the other backbones under SACR-BN, every ablation vs. the complete model, and the loss-weighting study). Resampling units are the leakage groups of the test partition (memes sharing a pHash or normalized text are resampled together); the **same** resampled groups are used for both models. Within each replicate, the macro-F1 difference is computed per seed and averaged over the seeds where both runs completed. Intervals are percentile intervals at `CONFIDENCE_LEVEL`. They describe uncertainty due to the finite test sample given the trained models, are unadjusted for multiple comparisons and are not significance tests; no p-values are produced.

# %%
_STAT_ROWS = []
for exp_id in [e for e in EXPERIMENT_REGISTRY if not EXPERIMENT_REGISTRY[e].alias_of]:
    for metric in ["macro_f1", "micro_f1", "samples_f1", "hamming_loss", "subset_accuracy", "macro_roc_auc"]:
        values = metric_values(exp_id, metric)
        finite = values[np.isfinite(values)]
        if len(finite):
            _STAT_ROWS.append({"experiment": exp_id, "metric": metric, "mean": finite.mean(), "sd": finite.std(ddof=1) if len(finite) > 1 else np.nan,
                               "min": finite.min(), "max": finite.max(), "seeds_completed": len(finite), "seeds_expected": N_SEEDS_EXPECTED})
SEED_SUMMARY = pd.DataFrame(_STAT_ROWS)
write_csv(SEED_SUMMARY, DIRS["statistics"] / "seed_summary_test_metrics.csv")
display(SEED_SUMMARY.round(4) if len(SEED_SUMMARY) else "No completed runs yet.")

_GROUP_OF_ROW = dict(zip(SPLIT_MANIFEST["row_uid"], SPLIT_MANIFEST["group_id"]))


def group_counts(pred: pd.DataFrame, prefix: str, group_index: Dict[int, int]) -> np.ndarray:
    """Per-group [TP, FP, FN] counts for each label: array [G, 3, 5]."""
    groups = pred["row_uid"].map(_GROUP_OF_ROW).map(group_index).to_numpy()
    y = pred[[f"y_{l}" for l in LABEL_COLUMNS]].to_numpy()
    y_hat = pred[[f"{prefix}{l}" for l in LABEL_COLUMNS]].to_numpy()
    out = np.zeros((len(group_index), 3, len(LABEL_COLUMNS)))
    np.add.at(out[:, 0, :], groups, (y == 1) & (y_hat == 1))
    np.add.at(out[:, 1, :], groups, (y == 0) & (y_hat == 1))
    np.add.at(out[:, 2, :], groups, (y == 1) & (y_hat == 0))
    return out


def paired_cluster_bootstrap(exp_a: str, exp_b: str, prefix: str = "pred05_", iterations: int = None) -> Dict[str, Any]:
    iterations = EFFECTIVE["bootstrap_iterations"] if iterations is None else iterations
    seeds = [s for s in ALL_MODE_SEEDS if usable(exp_a, s) and usable(exp_b, s)]
    if not seeds:
        return {"comparison": f"{exp_a} - {exp_b}", "status": "incomplete (no matched completed seeds)"}
    reference = load_predictions(exp_a, seeds[0])
    group_ids = sorted(set(reference["row_uid"].map(_GROUP_OF_ROW)))
    group_index = {g: i for i, g in enumerate(group_ids)}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weights = rng.multinomial(len(group_ids), np.full(len(group_ids), 1 / len(group_ids)), size=iterations).astype(float)   # [B, G]
    observed, replicate_diffs = [], np.zeros(iterations)
    for seed in seeds:
        pa, pb = load_predictions(exp_a, seed), load_predictions(exp_b, seed)
        if set(pa["row_uid"]) != set(pb["row_uid"]):
            raise RuntimeError(f"{exp_a} and {exp_b} were evaluated on different test records - refusing to compare.")
        ca, cb = group_counts(pa, prefix, group_index), group_counts(pb, prefix, group_index)
        macro = lambda c: binary_f1_from_counts(c[:, 0, :], c[:, 1, :], c[:, 2, :]).mean(-1)  # noqa: E731
        observed.append(float(macro(ca.sum(0, keepdims=True))[0] - macro(cb.sum(0, keepdims=True))[0]))
        boot_a = np.einsum("bg,gkl->bkl", weights, ca)
        boot_b = np.einsum("bg,gkl->bkl", weights, cb)
        replicate_diffs += (macro(boot_a) - macro(boot_b)) / len(seeds)
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(replicate_diffs, [alpha, 1 - alpha])
    return {"comparison": f"{exp_a} - {exp_b}", "status": "ok", "seeds": seeds, "observed_mean_difference": float(np.mean(observed)),
            "per_seed_differences": observed, "ci_low": float(low), "ci_high": float(high), "confidence_level": CONFIDENCE_LEVEL,
            "iterations": iterations, "resampling_unit": "test leakage group", "test_groups": len(group_ids),
            "threshold_policy": "0.5" if prefix == "pred05_" else "validation-tuned"}


BOOTSTRAP_COMPARISONS = [("E4", "E1"), ("E5", "E2"), ("E6", "E3"), ("E6", "E4"), ("E6", "E5"),
                         ("A6", "A0"), ("A6", "A1"), ("A6", "A2"), ("A6", "A3"), ("A6", "A4"), ("A6", "A5"), ("E6", "S1")]
BOOTSTRAP_RESULTS = pd.DataFrame([paired_cluster_bootstrap(a, b) for a, b in BOOTSTRAP_COMPARISONS])
write_csv(BOOTSTRAP_RESULTS, DIRS["statistics"] / "paired_cluster_bootstrap_macro_f1.csv")
print(f"Paired cluster bootstrap of test macro-F1 differences ({EFFECTIVE['bootstrap_iterations']} replicates; exploratory, unadjusted):")
display(BOOTSTRAP_RESULTS.round(4))
