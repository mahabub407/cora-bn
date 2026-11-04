# %% 4. Dataset import and verified schema
import collections
import hashlib
import json
import math
import re
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from normalizer import normalize

EXPECTED_COLUMNS = ["Category", "Question (Bangla)", "Option A", "Option B", "Option C", "Option D", "Correct Option", "Explanation (Bangla)"]
EXPECTED_CATEGORIES = {"Causal": 285, "Physical": 262, "Intentional": 234, "Temporal": 126, "Social": 96}
LETTERS = "ABCD"
LABEL_MAP = {letter: index for index, letter in enumerate(LETTERS)}


def discover_dataset():
    explicit = CONFIG.get("dataset_path")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Configured dataset_path does not exist: {path}")
        return path
    roots = [Path(CONFIG.get("input_root", "/kaggle/input")), Path.cwd()]
    candidates = sorted({p.resolve() for root in roots if root.exists()
                         for p in root.rglob(CONFIG["dataset_filename"]) if p.is_file()})
    if not candidates:
        raise FileNotFoundError("Attach the Excel dataset to Kaggle or set CONFIG['dataset_path'] to its local path.")
    # Identical attachments are harmless. Different versions require an explicit selection.
    digests = {hashlib.sha256(p.read_bytes()).hexdigest() for p in candidates}
    if len(digests) > 1:
        raise ValueError(f"Found different dataset versions; set dataset_path explicitly: {candidates}")
    return candidates[0]


DATASET_PATH = discover_dataset()
DATASET_SHA256 = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()
with pd.ExcelFile(DATASET_PATH, engine="openpyxl") as workbook:
    if CONFIG["sheet_name"] not in workbook.sheet_names:
        raise ValueError(f"Expected sheet {CONFIG['sheet_name']!r}; found {workbook.sheet_names}")
    raw_df = pd.read_excel(workbook, sheet_name=CONFIG["sheet_name"], dtype=object)
if raw_df.columns.tolist() != EXPECTED_COLUMNS:
    raise ValueError(f"Dataset schema differs from specification. Actual: {raw_df.columns.tolist()}")
print("Dataset:", DATASET_PATH, "Sheet:", CONFIG["sheet_name"], "Shape:", raw_df.shape)
print("Columns:", raw_df.columns.tolist())
display(raw_df.head(5))
display(raw_df.isna().sum().rename("null_values").to_frame())
display(raw_df["Category"].value_counts().rename("examples").to_frame())
display(raw_df["Correct Option"].value_counts().reindex(list(LETTERS), fill_value=0).rename("examples").to_frame())

DATA_REPORT = {
    "dataset_sha256": DATASET_SHA256,
    "sheet": CONFIG["sheet_name"], "raw_rows": int(len(raw_df)),
    "columns": raw_df.columns.tolist(),
    "null_counts": {k: int(v) for k, v in raw_df.isna().sum().items()},
    "category_counts": {str(k): int(v) for k, v in raw_df["Category"].value_counts().items()},
    "label_counts": {str(k): int(v) for k, v in raw_df["Correct Option"].value_counts().items()},
    "unique_questions_raw": int(raw_df["Question (Bangla)"].nunique()),
    "unique_explanations_raw": int(raw_df["Explanation (Bangla)"].nunique()),
    "duplicate_rows_raw": int(raw_df.duplicated().sum()),
    "discrepancies": [],
}
for key, expected in {"raw_rows": 1003, "unique_questions_raw": 993, "unique_explanations_raw": 336,
                      "category_counts": EXPECTED_CATEGORIES}.items():
    if DATA_REPORT[key] != expected:
        DATA_REPORT["discrepancies"].append({"field": key, "expected": expected, "actual": DATA_REPORT[key]})
print("Specification discrepancies:", DATA_REPORT["discrepancies"] or "None")

# %% 5. Integrity checks and conservative preprocessing
def clean_text(value):
    """NFC Unicode and whitespace cleaning; preserve punctuation, digits and Bengali joiners."""
    if value is None or (not isinstance(value, (str, list, tuple)) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFC", str(value))
    # U+200C/U+200D may carry orthographic meaning; retain them. Drop other format controls.
    text = "".join(" " if c.isspace() else c for c in text
                   if unicodedata.category(c) not in {"Cc", "Cf"} or c.isspace() or c in "\u200c\u200d")
    return re.sub(r"\s+", " ", text).strip()


def preprocess_text(text, backbone):
    cleaned = clean_text(text)
    if backbone == "banglabert":
        return normalize(cleaned) if cleaned else ""
    return cleaned


GENERIC_EXPLANATIONS = tuple(CONFIG.get("generic_explanation_phrases", [
    "কারণ সমস্যায় সাহায্য প্রয়োজন", "কারণ প্রতিটি বস্তুর নিজস্ব বৈশিষ্ট্য রয়েছে",
    "কারণ সব কাজের পেছনে উন্নতির উদ্দেশ্য থাকে", "কারণ সময় অনুযায়ী কাজ করা উচিত",
    "কারণ সবার সাথে ভদ্র ব্যবহার করা উচিত",
]))
quality_records = []
canonical_records = []
for index, raw in raw_df.iterrows():
    row_id = f"xbn-{index + 2:06d}"  # Excel row number, including the header.
    question = clean_text(raw["Question (Bangla)"])
    options = [clean_text(raw[f"Option {letter}"]) for letter in LETTERS]
    explanation = clean_text(raw["Explanation (Bangla)"])
    category = clean_text(raw["Category"])
    letter = clean_text(raw["Correct Option"])
    flags = []
    if not question:
        flags.append("missing_question")
    if any(not option for option in options):
        flags.append("missing_option")
    if letter not in LABEL_MAP:
        flags.append("invalid_label")
    if category not in EXPECTED_CATEGORIES:
        flags.append("invalid_or_missing_category")
    if len(set(options)) < 4:
        flags.append("repeated_options")
    if not explanation:
        flags.append("missing_explanation")
    elif len(explanation.split()) < int(CONFIG.get("rationale_min_words", 5)):
        flags.append("short_explanation")
    if any(phrase in explanation for phrase in GENERIC_EXPLANATIONS):
        flags.append("generic_explanation_requires_semantic_review")
    if question and len(question.split()) < 3:
        flags.append("unusually_short_question")
    label = LABEL_MAP.get(letter, -1)
    if label >= 0 and options.count(options[label]) > 1:
        flags.append("correct_answer_repeated_ambiguous_position")
    structural_invalid = any(flag in flags for flag in [
        "missing_question", "missing_option", "invalid_label", "invalid_or_missing_category"])
    quality_records.append({"original_row_id": row_id, "excel_row": index + 2,
                            "included": not structural_invalid, "flags": flags})
    if not structural_invalid:
        canonical_records.append({"original_row_id": row_id, "question": question, "options": options,
                                  "label": label, "category": category, "explanation": explanation,
                                  "question_key": preprocess_text(question, "banglabert"),
                                  "correct_answer": options[label]})
df = pd.DataFrame(canonical_records)
if df.empty:
    raise ValueError("No structurally valid examples remain; inspect data_quality_report.csv.")
quality_by_id = {record["original_row_id"]: record for record in quality_records}
for _, repeated in df.groupby("question_key", sort=False):
    if len(repeated) < 2:
        continue
    answer_keys = {preprocess_text(answer, "banglabert") for answer in repeated.correct_answer}
    option_sets = {tuple(sorted(preprocess_text(option, "banglabert") for option in options))
                   for options in repeated.options}
    for row_id in repeated.original_row_id:
        quality_by_id[row_id]["flags"].append("duplicate_question")
        if len(answer_keys) > 1:
            quality_by_id[row_id]["flags"].append("duplicate_question_different_correct_text_review")
        if len(option_sets) > 1:
            quality_by_id[row_id]["flags"].append("duplicate_question_different_answer_set")
quality_df = pd.DataFrame([{**r, "flags": ";".join(r["flags"])} for r in quality_records])
quality_df.to_csv(OUT / "dataset/data_quality_report.csv", index=False)
flagged = quality_df.loc[quality_df["flags"].ne("")].merge(
    raw_df.assign(original_row_id=[f"xbn-{i + 2:06d}" for i in range(len(raw_df))]), on="original_row_id")
flagged["reviewer_decision"] = "pending"
flagged["reviewer_notes"] = ""
flagged.to_csv(OUT / "reviews/flagged_dataset_rows.csv", index=False)
DATA_REPORT.update({"included_rows": len(df), "quarantined_rows": int((~quality_df.included).sum()),
                    "normalized_duplicate_questions": int(df.question_key.duplicated().sum()),
                    "flag_counts": dict(collections.Counter(flag for r in quality_records for flag in r["flags"]))})
print(json.dumps(DATA_REPORT, indent=2, ensure_ascii=False))
print("Flags identify review candidates, not proven annotation errors. Labels have not been changed.")
display(pd.DataFrame({"original": raw_df["Question (Bangla)"].head(),
                      "general_cleaned": raw_df["Question (Bangla)"].head().map(clean_text),
                      "BanglaBERT_official": raw_df["Question (Bangla)"].head().map(lambda x: preprocess_text(x, "banglabert"))}))

# %% 6. Exploratory analysis using observed data only
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def save_data_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "figures" / f"{name}.pdf", bbox_inches="tight")
    plt.show()
    plt.close(fig)


def export_text_counts(counter, filename, text_column):
    table = pd.DataFrame(counter.most_common(), columns=[text_column, "count"])
    table.insert(0, "pattern_id", [f"P{i + 1:03d}" for i in range(len(table))])
    table.to_csv(OUT / "dataset" / filename, index=False)
    return table


answer_counts = export_text_counts(collections.Counter(df.correct_answer), "answer_text_counts.csv", "answer_text")
distractor_counts = export_text_counts(collections.Counter(option for row in df.itertuples()
                                      for i, option in enumerate(row.options) if i != row.label),
                                      "distractor_text_counts.csv", "distractor_text")
explanation_counts = export_text_counts(collections.Counter(df.explanation), "explanation_counts.csv", "explanation")
display(answer_counts.head(15)); display(distractor_counts.head(15)); display(explanation_counts.head(15))
fig, ax = plt.subplots(figsize=(6.4, 3.5))
df.category.value_counts().reindex(EXPECTED_CATEGORIES).plot.bar(ax=ax, color="#38669c", rot=20)
ax.set(xlabel="Reasoning category", ylabel="Number of questions")
save_data_figure(fig, "category_distribution")
fig, ax = plt.subplots(figsize=(5, 3.4))
df.label.map(dict(enumerate(LETTERS))).value_counts().reindex(list(LETTERS), fill_value=0).plot.bar(ax=ax, color="#38669c", rot=0)
ax.set(xlabel="Correct candidate position", ylabel="Number of questions")
save_data_figure(fig, "answer_position_distribution")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
axes[0].hist(df.question.str.split().str.len(), bins=20, color="#38669c")
axes[0].set(xlabel="Question length (whitespace tokens)", ylabel="Number of questions")
axes[1].hist([len(option.split()) for options in df.options for option in options], bins=15, color="#58a18b")
axes[1].set(xlabel="Candidate answer length (whitespace tokens)", ylabel="Number of choices")
save_data_figure(fig, "question_and_answer_lengths")
for table, name, label in [(answer_counts, "common_answer_patterns", "Answer pattern ID"),
                           (explanation_counts, "repeated_explanations", "Explanation pattern ID")]:
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    table.head(12).plot.bar(x="pattern_id", y="count", legend=False, ax=ax, color="#38669c", rot=0)
    ax.set(xlabel=label + " (Bangla text in corresponding CSV)", ylabel="Number of occurrences")
    save_data_figure(fig, name)

# %% 8. Exact and near-duplicate grouping followed by category-aware splitting
# Similarity is used only to define leakage groups before splitting. The fixed threshold
# does not use labels, validation performance, or any trained model. Connected components
# ensure transitive matches cannot cross splits. This is lexical, not exhaustive semantic deduplication.
NEAR_DUPLICATE_THRESHOLD = float(CONFIG.get("near_duplicate_threshold", 0.86))
if not 0 < NEAR_DUPLICATE_THRESHOLD <= 1:
    raise ValueError("near_duplicate_threshold must be in (0, 1].")
question_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False,
                                     norm="l2", sublinear_tf=True)
question_vectors = question_vectorizer.fit_transform(df.question_key)
question_similarity = cosine_similarity(question_vectors)
parents = np.arange(len(df))


def group_root(index):
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = int(parents[index])
    return int(index)


def union_questions(left, right):
    a, b = group_root(left), group_root(right)
    if a != b:
        parents[max(a, b)] = min(a, b)


near_i, near_j = np.where(np.triu(question_similarity >= NEAR_DUPLICATE_THRESHOLD, k=1))
for left, right in zip(near_i, near_j):
    union_questions(int(left), int(right))
for indices in df.groupby("question_key").indices.values():
    for index in indices[1:]:
        union_questions(int(indices[0]), int(index))
df["group_id"] = [f"qg-{group_root(i):06d}" for i in range(len(df))]
pair_rows = [{"left_id": df.iloc[i].original_row_id, "right_id": df.iloc[j].original_row_id,
              "cosine_similarity": float(question_similarity[i, j]),
              "left_question": df.iloc[i].question, "right_question": df.iloc[j].question,
              "same_group": True} for i, j in zip(near_i, near_j)]
pd.DataFrame(pair_rows, columns=["left_id", "right_id", "cosine_similarity", "left_question", "right_question", "same_group"]).to_csv(
    OUT / "dataset/near_duplicate_pairs.csv", index=False)


def stratified_group_assignment(frame, ratios, seed):
    categories = list(EXPECTED_CATEGORIES)
    counts = pd.crosstab(frame.group_id, frame.category).reindex(columns=categories, fill_value=0)
    values = counts.to_numpy(dtype=float)
    sizes = values.sum(axis=1)
    if len(counts) < 3:
        raise ValueError("Fewer than three duplicate groups; leakage-safe three-way splitting is impossible.")
    targets = np.asarray(ratios)[:, None] * values.sum(axis=0)[None, :]
    size_targets = np.asarray(ratios) * len(frame)
    rng = np.random.default_rng(seed)
    best = None
    # Different seeded tie orders improve category balance without consulting text labels or metrics.
    for _ in range(int(CONFIG.get("split_search_attempts", 64))):
        order = np.lexsort((rng.random(len(counts)), -sizes))
        assigned = np.zeros_like(targets)
        assigned_sizes = np.zeros(3)
        allocation = np.full(len(counts), -1, dtype=int)
        for group_index in order:
            scores = []
            for split_index in range(3):
                candidate = assigned.copy()
                candidate[split_index] += values[group_index]
                candidate_sizes = assigned_sizes.copy()
                candidate_sizes[split_index] += sizes[group_index]
                score = np.square((candidate - targets) / np.maximum(targets, 1)).mean()
                score += np.square((candidate_sizes - size_targets) / np.maximum(size_targets, 1)).mean()
                scores.append(score)
            minimum = np.min(scores)
            ties = np.flatnonzero(np.isclose(scores, minimum, rtol=0, atol=1e-12))
            selected = int(rng.choice(ties))
            allocation[group_index] = selected
            assigned[selected] += values[group_index]
            assigned_sizes[selected] += sizes[group_index]
        score = float(np.square((assigned - targets) / np.maximum(targets, 1)).mean()
                      + np.square((assigned_sizes - size_targets) / np.maximum(size_targets, 1)).mean())
        if np.any(assigned_sizes == 0) or np.any(assigned == 0):
            score += 1000
        if best is None or score < best[0]:
            best = (score, allocation.copy())
    allocation = best[1]
    # Greedy placement can strand late category deficits. Whole-group local moves
    # improve the same prespecified category/size objective without breaking groups.
    assigned = np.stack([values[allocation == index].sum(axis=0) for index in range(3)])
    assigned_sizes = assigned.sum(axis=1)
    current_score = float(np.square((assigned - targets) / np.maximum(targets, 1)).mean()
                          + np.square((assigned_sizes - size_targets) / np.maximum(size_targets, 1)).mean())
    for _ in range(20):
        improved = False
        for group_index in rng.permutation(len(counts)):
            source = int(allocation[group_index])
            for destination in rng.permutation(3):
                if destination == source:
                    continue
                candidate = assigned.copy()
                candidate[source] -= values[group_index]
                candidate[destination] += values[group_index]
                candidate_sizes = candidate.sum(axis=1)
                if np.any(candidate <= 0):
                    continue
                score = float(np.square((candidate - targets) / np.maximum(targets, 1)).mean()
                              + np.square((candidate_sizes - size_targets) / np.maximum(size_targets, 1)).mean())
                if score < current_score - 1e-12:
                    allocation[group_index] = destination
                    assigned, assigned_sizes, current_score = candidate, candidate_sizes, score
                    source = int(destination)
                    improved = True
        if not improved:
            break
    names = ["train", "validation", "test"]
    return {group_id: names[int(index)] for group_id, index in zip(counts.index, allocation)}


split_ratios = [float(CONFIG[k]) for k in ["train_ratio", "validation_ratio", "test_ratio"]]
if not np.isclose(sum(split_ratios), 1) or min(split_ratios) <= 0:
    raise ValueError("Train/validation/test ratios must be positive and sum to one.")
split_map = stratified_group_assignment(df, split_ratios, int(CONFIG["seed"]))
df["split"] = df.group_id.map(split_map)
split_frames = {name: df.loc[df.split.eq(name)].copy().reset_index(drop=True)
                for name in ["train", "validation", "test"]}
for name, frame in split_frames.items():
    if frame.empty or set(frame.category) != set(EXPECTED_CATEGORIES):
        raise ValueError(f"Split {name} lacks examples or categories; inspect grouping before training.")
for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]:
    assert set(split_frames[left].original_row_id).isdisjoint(split_frames[right].original_row_id)
    assert set(split_frames[left].group_id).isdisjoint(split_frames[right].group_id)
    assert set(split_frames[left].question_key).isdisjoint(split_frames[right].question_key)
assert all(df.iloc[i].split == df.iloc[j].split for i, j in zip(near_i, near_j))
assert sum(map(len, split_frames.values())) == len(df)
split_definition = {"dataset_sha256": DATASET_SHA256, "seed": int(CONFIG["seed"]),
                    "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
                    "method": "char_wb TF-IDF (3,5), cosine connected components, seeded category-aware greedy allocation and whole-group local refinement",
                    "ratios": split_ratios,
                    "assignments": df[["original_row_id", "group_id", "split"]].to_dict("records")}
SPLIT_ID = hashlib.sha256(json.dumps(split_definition, sort_keys=True).encode()).hexdigest()[:20]
split_definition["split_id"] = SPLIT_ID
split_definition["group_count"] = int(df.group_id.nunique())
split_definition["largest_group"] = int(df.groupby("group_id").size().max())
split_definition["counts"] = {name: len(frame) for name, frame in split_frames.items()}
(OUT / "dataset/split_manifest.json").write_text(json.dumps(split_definition, indent=2, ensure_ascii=False), encoding="utf-8")
df[["original_row_id", "group_id", "split"]].to_csv(OUT / "dataset/split_indices.csv", index=False)
display(pd.crosstab(df.split, df.category).reindex(["train", "validation", "test"]))
display(pd.crosstab(df.split, df.label.map(dict(enumerate(LETTERS)))).reindex(["train", "validation", "test"]))
print("Locked split ID:", SPLIT_ID, "Rows:", split_definition["counts"],
      "Groups:", split_definition["group_count"], "Largest group:", split_definition["largest_group"])
DATA_REPORT["split"] = {k: v for k, v in split_definition.items() if k != "assignments"}

# %% 18–19. Human review inputs and training-only rationale eligibility
rationale_mode = CONFIG.get("rationale_mode", "exploratory")
if rationale_mode not in {"off", "exploratory", "verified"}:
    raise ValueError("rationale_mode must be off, exploratory, or verified.")
training_explanation_counts = collections.Counter(split_frames["train"].explanation)
rationale_repeat_limit = max(2, int(math.ceil(len(split_frames["train"]) * float(CONFIG.get("rationale_max_repeat_fraction", 0.05)))))


def rationale_flags(row):
    explanation = clean_text(row.explanation)
    answer = clean_text(row.options[int(row.label)])
    reasons = []
    if not explanation:
        reasons.append("empty")
    if len(explanation.split()) < int(CONFIG.get("rationale_min_words", 5)):
        reasons.append("short")
    if training_explanation_counts.get(explanation, 0) > rationale_repeat_limit:
        reasons.append("repeated_in_training")
    if any(phrase in explanation for phrase in GENERIC_EXPLANATIONS):
        reasons.append("generic_phrase")
    if answer and answer in explanation and len(explanation.split()) <= len(answer.split()) + 3:
        reasons.append("possible_answer_copy")
    return reasons


def export_frame(frame, path):
    exported = frame.copy()
    if "options" in exported:
        for i, letter in enumerate(LETTERS):
            exported[f"option_{letter}"] = exported.options.map(lambda options: options[i])
        exported["options"] = exported.options.map(lambda options: json.dumps(options, ensure_ascii=False))
    exported.to_csv(path, index=False)


rationale_template = split_frames["train"][["original_row_id", "question", "explanation", "correct_answer"]].copy()
rationale_template["approved_explanation"] = ""
rationale_template["reviewer_decision"] = "pending"
rationale_template["reviewer_name"] = ""
rationale_template["reviewer_notes"] = ""
rationale_template["approval_status"] = "pending"
rationale_template.to_csv(OUT / "reviews/rationale_review_template.csv", index=False)
verified_explanations = {}
review_path = CONFIG.get("rationale_review_csv")
if review_path:
    reviewed = pd.read_csv(Path(review_path).expanduser(), dtype=str, keep_default_na=False)
    required = {"original_row_id", "approved_explanation", "reviewer_decision", "approval_status"}
    if not required.issubset(reviewed.columns):
        raise ValueError(f"Rationale review CSV requires {sorted(required)}")
    if reviewed.original_row_id.duplicated().any():
        raise ValueError("Rationale review CSV contains duplicate original_row_id values.")
    approved = reviewed.loc[reviewed.approval_status.str.lower().eq("approved") & reviewed.reviewer_decision.str.lower().eq("approved")]
    training_ids = set(split_frames["train"].original_row_id)
    if not set(approved.original_row_id).issubset(training_ids):
        raise ValueError("Rationale supervision CSV includes approved non-training IDs. Only training rationales are allowed.")
    for row in approved.itertuples():
        explanation = clean_text(row.approved_explanation)
        if not explanation:
            raise ValueError(f"Approved rationale is empty for {row.original_row_id}")
        verified_explanations[row.original_row_id] = explanation
for name, frame in split_frames.items():
    frame["rationale_eligible"] = False
    frame["rationale_filter_reason"] = "evaluation_explanations_never_supplied"
    if name == "train":
        reasons = frame.apply(rationale_flags, axis=1)
        frame["rationale_filter_reason"] = reasons.map(lambda values: ";".join(values))
        if rationale_mode == "exploratory":
            frame["rationale_eligible"] = reasons.map(lambda values: not values)
        elif rationale_mode == "verified":
            frame["rationale_eligible"] = frame.original_row_id.isin(verified_explanations)
            frame["explanation"] = [verified_explanations.get(row.original_row_id, row.explanation) for row in frame.itertuples()]
            frame["rationale_filter_reason"] = np.where(frame.rationale_eligible, "human_approved", "human_approval_unavailable")
    export_frame(frame, OUT / "dataset" / f"{name}.csv")
DATA_REPORT["rationale"] = {"mode": rationale_mode, "eligible_training_rows": int(split_frames["train"].rationale_eligible.sum()),
                             "training_repeat_limit": rationale_repeat_limit,
                             "verified_available": len(verified_explanations),
                             "status": ("automatically_filtered_unverified" if rationale_mode == "exploratory" else
                                        "human_verified" if rationale_mode == "verified" and verified_explanations else
                                        "unavailable" if rationale_mode == "verified" else "disabled")}
print("Rationale supervision:", DATA_REPORT["rationale"])


def write_revision_template(filename):
    template = df[["original_row_id", "split", "question", "category"]].rename(columns={"question": "original_question"}).copy()
    for i, letter in enumerate(LETTERS):
        template[f"original_option_{letter}"] = df.options.map(lambda values: values[i])
        template[f"revised_option_{letter}"] = ""
    template["original_correct_option"] = df.label.map(dict(enumerate(LETTERS)))
    template["revised_question"] = ""
    template["revised_correct_option"] = ""
    template["modification_type"] = ""
    template["reviewer_decision"] = "pending"
    template["reviewer_name"] = ""
    template["reviewer_notes"] = ""
    template["approval_status"] = "pending"
    template.to_csv(OUT / "reviews" / filename, index=False)


write_revision_template("counterfactual_review_template.csv")
write_revision_template("hard_distractor_review_template.csv")


def load_approved_revisions(path, kind):
    frames = {name: split_frames[name].iloc[:0].copy().assign(source_original_row_id=pd.Series(dtype=str))
              for name in split_frames}
    if not path:
        return frames, {"status": "unavailable", "approved_count": 0, "reason": "No reviewed CSV attached"}
    review = pd.read_csv(Path(path).expanduser(), dtype=str, keep_default_na=False)
    required = {"original_row_id", "revised_question", "revised_correct_option", "modification_type",
                "reviewer_decision", "approval_status", *[f"revised_option_{letter}" for letter in LETTERS]}
    if not required.issubset(review.columns):
        raise ValueError(f"{kind} review CSV missing columns: {sorted(required - set(review.columns))}")
    selected = review.loc[review.approval_status.str.lower().eq("approved") & review.reviewer_decision.str.lower().eq("approved")]
    original_lookup = df.set_index("original_row_id")
    rows = []
    for index, row in selected.iterrows():
        if row.original_row_id not in original_lookup.index:
            raise ValueError(f"Unknown source ID in {kind}: {row.original_row_id}")
        source = original_lookup.loc[row.original_row_id]
        question = clean_text(row.revised_question)
        options = [clean_text(row[f"revised_option_{letter}"]) for letter in LETTERS]
        letter = clean_text(row.revised_correct_option)
        if not question or any(not option for option in options) or letter not in LABEL_MAP or len(set(options)) != 4:
            raise ValueError(f"Invalid approved revision in {kind} CSV row {index + 2}")
        if not clean_text(row.modification_type):
            raise ValueError(f"Approved revision requires modification_type at row {index + 2}")
        question_key = preprocess_text(question, "banglabert")
        # Revisions inherit source split. Reject accidental copies of another split,
        # including near-duplicate matches under the same predefined lexical rule.
        similarities = cosine_similarity(question_vectorizer.transform([question_key]), question_vectors)[0]
        other_split = df.split.ne(source.split).to_numpy()
        exact_other = df.question_key.eq(question_key).to_numpy() & other_split
        if np.any(exact_other) or np.any((similarities >= NEAR_DUPLICATE_THRESHOLD) & other_split):
            raise ValueError(f"Approved {kind} revision {index + 2} overlaps a different source split; review it.")
        revised_id = f"{kind}-{row.original_row_id}-{index + 2:06d}"
        rows.append({"original_row_id": revised_id, "source_original_row_id": row.original_row_id,
                     "question": question, "options": options, "label": LABEL_MAP[letter],
                     "category": source.category, "explanation": "", "rationale_eligible": False,
                     "rationale_filter_reason": "revision_has_no_reviewed_rationale", "question_key": question_key,
                     "group_id": source.group_id, "split": source.split, "correct_answer": options[LABEL_MAP[letter]],
                     "modification_type": clean_text(row.modification_type)})
    if rows:
        revisions = pd.DataFrame(rows)
        revised_vectors = question_vectorizer.transform(revisions.question_key)
        revised_similarity = cosine_similarity(revised_vectors)
        for i, j in zip(*np.where(np.triu(revised_similarity >= NEAR_DUPLICATE_THRESHOLD, 1))):
            if revisions.iloc[i].split != revisions.iloc[j].split:
                raise ValueError(f"Approved {kind} revisions overlap each other across source splits.")
        frames = {name: revisions.loc[revisions.split.eq(name)].copy().reset_index(drop=True) for name in split_frames}
        for name, frame in frames.items():
            export_frame(frame, OUT / "dataset" / f"approved_{kind}_{name}.csv")
    return frames, {"status": "available" if rows else "unavailable", "approved_count": len(rows),
                    "counts_by_split": {name: len(frame) for name, frame in frames.items()},
                    "input_csv_sha256": hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()}


CF_FRAMES, cf_status = load_approved_revisions(CONFIG.get("counterfactual_review_csv"), "counterfactual")
HARD_FRAMES, hard_status = load_approved_revisions(CONFIG.get("hard_distractor_review_csv"), "hard_distractor")
# Also check across the two optional review files, since one may provide training
# counterfactuals while the other provides the held-out hard-distractor benchmark.
all_reviewed = pd.concat([frame for family in [CF_FRAMES, HARD_FRAMES] for frame in family.values()], ignore_index=True)
if len(all_reviewed) > 1:
    if all_reviewed.groupby("question_key").split.nunique().gt(1).any():
        raise ValueError("Identical approved revised questions occur in different source splits.")
    review_similarity = cosine_similarity(question_vectorizer.transform(all_reviewed.question_key))
    for i, j in zip(*np.where(np.triu(review_similarity >= NEAR_DUPLICATE_THRESHOLD, 1))):
        if all_reviewed.iloc[i].split != all_reviewed.iloc[j].split:
            raise ValueError("Approved revisions from the optional CSV files overlap across source splits.")
DATA_REPORT["semantic_counterfactuals"] = cf_status
DATA_REPORT["human_reviewed_hard_distractors"] = hard_status
(OUT / "dataset/data_report.json").write_text(json.dumps(DATA_REPORT, indent=2, ensure_ascii=False), encoding="utf-8")
print("Semantic counterfactual data:", cf_status)
print("Reviewed hard distractor data:", hard_status)
assert clean_text(None) == "" and clean_text(float("nan")) == ""
assert LABEL_MAP == {"A": 0, "B": 1, "C": 2, "D": 3}
assert df.label.between(0, 3).all() and all(len(options) == 4 for options in df.options)
assert not any(frame.empty for frame in split_frames.values())
print("Dataset checks passed after execution: schema, labels, missing-value handling, group isolation, all five categories per split.")
