# %% [markdown]
# ## 4. Dataset discovery and import
#
# The notebook searches `/kaggle/input/**/bengali_meme_dataset.csv`, `/kaggle/working/`, the current folder and `./data/`. One match is used directly; several byte-identical copies are accepted with a notice; several *different* files stop execution until you set `DATASET_PATH`. The CSV is read as strict UTF-8 with every cell as text (so `"No"`, `"NA"` or IDs are never coerced), the file's SHA-256 identifies the exact dataset version, and `RAW_DF` is kept untouched for the whole session (verified in Section 30). All processing happens on the working copy `DF`.

# %%
UPLOAD_INSTRUCTIONS = f"""
Could not find {DATASET_FILENAME!r}.
On Kaggle: (1) click 'Add Input' (or File -> Add input) and upload the CSV as a new Dataset, keeping the filename
{DATASET_FILENAME!r}; (2) re-run this cell - the file is discovered automatically under /kaggle/input/<your-dataset>/.
Elsewhere: place the CSV next to the notebook, in ./data/, or set DATASET_PATH in Section 3.
"""


def discover_dataset(explicit_path, filename: str):
    """Return (path, all_candidates). Never guesses between different files."""
    if explicit_path:
        path = Path(explicit_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"DATASET_PATH={explicit_path!r} does not exist or is not a file.")
        return path.resolve(), [path.resolve()]
    patterns = [f"/kaggle/input/**/{filename}", f"/kaggle/working/{filename}", f"./{filename}", f"./data/{filename}"]
    candidates = sorted({Path(match).resolve() for pattern in patterns for match in glob.glob(pattern, recursive=True)
                         if Path(match).is_file()})
    if not candidates:
        raise FileNotFoundError(UPLOAD_INSTRUCTIONS)
    if len(candidates) == 1:
        return candidates[0], candidates
    digests = {path: sha256_file(path) for path in candidates}
    if len(set(digests.values())) == 1:
        print(f"Found {len(candidates)} byte-identical copies; using {candidates[0]}:")
        for path in candidates:
            print("   ", path)
        return candidates[0], candidates
    listing = "\n".join(f"   {path}  sha256={digest[:16]}" for path, digest in digests.items())
    raise RuntimeError(f"Several DIFFERENT files named {filename!r} were found:\n{listing}\n"
                       "Set DATASET_PATH in Section 3 to the intended file; the notebook will not choose for you.")


DATASET_FILE, DATASET_CANDIDATES = discover_dataset(DATASET_PATH, DATASET_FILENAME)
DATASET_SHA256 = sha256_file(DATASET_FILE)
try:
    RAW_DF = pd.read_csv(DATASET_FILE, encoding="utf-8-sig", dtype=str, keep_default_na=False, na_filter=False)
except UnicodeDecodeError as exc:
    raise ValueError(f"{DATASET_FILE} is not valid UTF-8. Re-export the CSV as UTF-8; the notebook does not guess encodings.") from exc


def frame_fingerprint(frame: pd.DataFrame) -> str:
    return sha256_text(frame.to_csv(index=False))


RAW_FINGERPRINT = frame_fingerprint(RAW_DF)
_missing_columns = [c for c in EXPECTED_COLUMNS if c not in RAW_DF.columns]
if _missing_columns:
    raise ValueError(f"Required columns missing from the CSV: {_missing_columns}. Found: {list(RAW_DF.columns)}")
EXTRA_COLUMNS = [c for c in RAW_DF.columns if c not in EXPECTED_COLUMNS]

DF = RAW_DF.copy()  # working copy; RAW_DF is never modified
DF.insert(0, "row_uid", np.arange(len(DF), dtype=np.int64))  # 0-based position in the supplied CSV (stable record key)
write_json(DIRS["data_audit"] / "dataset_identity.json", {
    "path": str(DATASET_FILE), "sha256": DATASET_SHA256, "raw_frame_fingerprint": RAW_FINGERPRINT,
    "rows": int(len(RAW_DF)), "columns": list(RAW_DF.columns), "candidates_found": [str(p) for p in DATASET_CANDIDATES]})
print(f"Loaded {DATASET_FILE}\n  rows={len(RAW_DF):,} columns={RAW_DF.shape[1]} sha256={DATASET_SHA256}")
if EXTRA_COLUMNS:
    print("  Extra columns (ignored):", EXTRA_COLUMNS)
display(RAW_DF.head(3))

# %% [markdown]
# ## 5. Dataset validation and quality audit
#
# Twelve executable checks run on every execution and report **which records are affected and which treatment applies**. Hard violations (unknown annotation values, unknown categories, missing columns) stop the notebook; everything else is recorded and handled explicitly:
#
# | Finding | Treatment |
# |---|---|
# | Placeholder captions such as `No Caption` | Kept in the audit and manifest; excluded from modelling when `PLACEHOLDER_POLICY="exclude"` (a text-only model has no input for them). Labels untouched. |
# | Invalid pHash (e.g. an Excel-corrupted `9.88E+15`) | Treated as missing for leakage grouping; record retained. |
# | Repeated valid pHash | Records grouped; the whole group goes to one partition. |
# | Exact / normalized duplicate texts | Records grouped; whole group in one partition; labels untouched. |
# | Conflicting annotations inside such groups | Retained as supplied and flagged for manual review — never relabelled. |
# | Control/format characters, line breaks | Removed or replaced by the text cleaner in Section 7. |
#
# The *audit* normalization used for duplicate detection (NFKC → case-fold → keep letters, combining marks and digits) only defines duplicate keys; it is not the model input.

# %%
QUALITY_ROWS: List[Dict[str, Any]] = []


def record_issue(issue: str, severity: str, frame: pd.DataFrame, details, treatment: str, group_key=None) -> None:
    """Record one row per affected record. `details` may be a string or a per-row sequence."""
    detail_list = list(details) if isinstance(details, (list, tuple, np.ndarray, pd.Series)) else [details] * len(frame)
    for (row_uid, meme_id), detail in zip(frame[["row_uid", ID_COLUMN]].itertuples(index=False, name=None), detail_list):
        QUALITY_ROWS.append({"issue_type": issue, "severity": severity, "row_uid": int(row_uid), "meme_id": meme_id,
                             "group_key": group_key, "details": detail, "treatment": treatment})


PLACEHOLDER_KEYS = {"".join(ch for ch in unicodedata.normalize("NFKC", p).casefold() if unicodedata.category(ch)[0] in "LMN")
                    for p in PLACEHOLDER_TEXTS}


def audit_text_key(text: str) -> str:
    """Duplicate-detection key: NFKC, case-fold, keep only letters, combining marks and digits (audit use only)."""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(ch for ch in normalized if unicodedata.category(ch)[0] in "LMN")


def is_placeholder_text(text: str) -> bool:
    stripped = str(text).strip()
    return stripped == "" or audit_text_key(stripped) in PLACEHOLDER_KEYS


def text_script(text: str) -> str:
    bangla = any(0x0980 <= ord(ch) <= 0x09FF for ch in text)
    latin = any(ch.isascii() and ch.isalpha() for ch in text)
    return {(True, False): "bangla_only", (False, True): "latin_only", (True, True): "bangla_and_latin"}.get((bangla, latin), "neither")


AUDIT_SUMMARY: Dict[str, Any] = {}
# ---- (1) dimensions and columns ----
AUDIT_SUMMARY["rows"], AUDIT_SUMMARY["columns"] = int(len(DF)), list(RAW_DF.columns)
AUDIT_SUMMARY["row_count_matches_expected"] = bool(len(DF) == EXPECTED_ROW_COUNT)
if len(DF) != EXPECTED_ROW_COUNT:
    print(f"WARNING: expected {EXPECTED_ROW_COUNT} rows, found {len(DF)}. Continuing; the audit below describes this file.")

# ---- (3) binary labels: exact Yes/No after trimming whitespace, anything else is rejected ----
_bad_labels = []
for _col in LABEL_COLUMNS:
    _raw = DF[_col].astype(str)
    _stripped = _raw.str.strip()
    _unknown = ~_stripped.isin([POSITIVE_VALUE, NEGATIVE_VALUE])
    if _unknown.any():
        _bad_labels.append((_col, DF.loc[_unknown, ["row_uid", ID_COLUMN, _col]].head(20).to_dict("records"), int(_unknown.sum())))
    _padded = (_raw != _stripped) & ~_unknown
    if _padded.any():
        record_issue("label_value_whitespace", "info", DF.loc[_padded], f"{_col} value had surrounding whitespace",
                     "trimmed before conversion; value unchanged")
if _bad_labels:
    raise ValueError("Unknown annotation values (only 'Yes'/'No' are accepted):\n" +
                     "\n".join(f"  {col}: {n} rows, e.g. {examples}" for col, examples, n in _bad_labels))
for _col in LABEL_COLUMNS:
    DF[_col] = (DF[_col].astype(str).str.strip() == POSITIVE_VALUE).astype(np.int64)
Y_ALL = DF[LABEL_COLUMNS].to_numpy(dtype=np.int64)

# ---- (4) category labels ----
CATEGORY_TO_ID = {name: index for index, name in enumerate(CATEGORY_NAMES)}
ID_TO_CATEGORY = {index: name for name, index in CATEGORY_TO_ID.items()}
_category = DF[CATEGORY_COLUMN].astype(str).str.strip()
_cat_missing = _category == ""
_cat_unknown = ~_cat_missing & ~_category.isin(CATEGORY_NAMES)
if _cat_unknown.any():
    raise ValueError(f"Unknown category values: {sorted(_category[_cat_unknown].unique())[:20]}. Expected {CATEGORY_NAMES}.")
DF[CATEGORY_COLUMN] = _category  # whitespace-trimmed copy in the working frame (values validated above)
if _cat_missing.any():
    record_issue("missing_category", "warning", DF.loc[_cat_missing], "empty category",
                 "category target set to ignore_index (-100): excluded from the auxiliary loss only; main labels used")
DF["category_id"] = [CATEGORY_TO_ID.get(value, -100) for value in _category]
write_json(DIRS["configs"] / "category_mapping.json", {"category_to_id": CATEGORY_TO_ID, "id_to_category": ID_TO_CATEGORY,
                                                       "ignore_index_for_missing": -100})
write_json(DIRS["configs"] / "label_columns.json", {"label_columns": LABEL_COLUMNS, "positive": POSITIVE_VALUE,
                                                    "negative": NEGATIVE_VALUE, "encoding": {POSITIVE_VALUE: 1, NEGATIVE_VALUE: 0}})

# ---- (2), (11), (12) text: empty, placeholders, control characters, script, lengths ----
_text = DF[TEXT_COLUMN].astype(str)
DF["is_placeholder"] = _text.map(is_placeholder_text)
_empty = _text.str.strip() == ""
if _empty.any():
    record_issue("empty_text", "warning", DF.loc[_empty], "empty or whitespace-only text",
                 "excluded from modelling (no input text); labels unchanged")
_placeholder = DF["is_placeholder"] & ~_empty
if _placeholder.any():
    record_issue("placeholder_text", "warning", DF.loc[_placeholder], _text[_placeholder].tolist(),
                 "excluded from modelling" if PLACEHOLDER_POLICY == "exclude" else "kept as model input (PLACEHOLDER_POLICY='keep')")
_no_alnum = (_text.map(audit_text_key) == "") & ~DF["is_placeholder"]
if _no_alnum.any():
    record_issue("no_alphanumeric_content", "info", DF.loc[_no_alnum], _text[_no_alnum].tolist(),
                 "kept (emoji/punctuation can carry meaning)")
_control = _text.map(lambda t: sorted({f"U+{ord(ch):04X}" for ch in t if unicodedata.category(ch) in ("Cc", "Cf") and ch not in "\n\r\t"}))
_has_control = _control.map(len) > 0
if _has_control.any():
    record_issue("control_or_format_characters", "info", DF.loc[_has_control], _control[_has_control].map(", ".join).tolist(),
                 "BOM/zero-width/bidi marks removed by clean_text; ZWJ/ZWNJ (U+200D/U+200C) kept as meaningful in Bangla")
_newlines = _text.str.contains(r"[\r\n]", regex=True)
DF["text_script"] = _text.map(text_script)
DF["char_length"] = _text.str.strip().str.len()
DF["word_length"] = _text.str.split().map(len)

# ---- (7) meme_id ----
_ids_numeric = DF[ID_COLUMN].astype(str).str.strip().str.fullmatch(r"\d+")
if (~_ids_numeric).any():
    record_issue("non_integer_meme_id", "warning", DF.loc[~_ids_numeric], "meme_id is not an integer", "kept as text identifier")
_dup_ids = DF[ID_COLUMN].duplicated(keep=False)
if _dup_ids.any():
    record_issue("duplicate_meme_id", "warning", DF.loc[_dup_ids], "meme_id occurs more than once",
                 "row_uid (CSV position) is used as the record key; meme_id kept for reference")
for _col in ("width", "height"):
    _bad = ~DF[_col].astype(str).str.strip().str.fullmatch(r"[1-9]\d*")
    if _bad.any():
        record_issue(f"invalid_{_col}", "info", DF.loc[_bad], f"{_col} not a positive integer", "metadata only; never used as a feature")

# ---- (8) pHash validity and repeats ----
DF["phash_normalized"] = DF[PHASH_COLUMN].astype(str).str.strip().str.lower()
DF["phash_valid"] = DF["phash_normalized"].str.fullmatch(r"[0-9a-f]{16}")
if (~DF["phash_valid"]).any():
    record_issue("invalid_phash", "warning", DF.loc[~DF["phash_valid"]], DF.loc[~DF["phash_valid"], PHASH_COLUMN].tolist(),
                 "treated as missing for leakage grouping (not a valid 64-bit hex pHash); record retained")
DF["text_key"] = _text.map(audit_text_key)

# ---- (9), (10) repeated pHash / exact / normalized duplicate groups and annotation conflicts ----
def describe_groups(group_type: str, keys: pd.Series, eligible: pd.Series) -> List[Dict[str, Any]]:
    rows = []
    frame = DF.loc[eligible].assign(_key=keys[eligible])
    for key, members in frame.groupby("_key", sort=True):
        if len(members) < 2:
            continue
        vectors = ["".join(map(str, v)) for v in members[LABEL_COLUMNS].to_numpy()]
        rows.append({"group_type": group_type, "group_key": sha256_text(str(key))[:12], "n_records": len(members),
                     "row_uids": " ".join(map(str, members["row_uid"])), "meme_ids": " ".join(members[ID_COLUMN].astype(str)),
                     "label_vectors(" + ",".join(c[:4] for c in LABEL_COLUMNS) + ")": " ".join(vectors),
                     "categories": " | ".join(members[CATEGORY_COLUMN].astype(str)),
                     "identical_raw_text": members[TEXT_COLUMN].nunique() == 1,
                     "label_conflict": len(set(vectors)) > 1, "category_conflict": members[CATEGORY_COLUMN].nunique() > 1,
                     "example_text": str(members[TEXT_COLUMN].iloc[0])[:80].replace("\n", " / ")})
    return rows


_group_rows = (describe_groups("repeated_valid_phash", DF["phash_normalized"], DF["phash_valid"]) +
               describe_groups("exact_duplicate_text", _text, ~_empty) +
               describe_groups("normalized_duplicate_text", DF["text_key"], (DF["text_key"] != "")))
DUPLICATE_GROUPS = pd.DataFrame(_group_rows)
if len(DUPLICATE_GROUPS):
    for _, _g in DUPLICATE_GROUPS.iterrows():
        _members = DF[DF["row_uid"].isin([int(x) for x in _g["row_uids"].split()])]
        _treat = ("grouped into one partition; " + ("placeholder rows follow PLACEHOLDER_POLICY" if _members["is_placeholder"].all()
                                                     else "labels unchanged"))
        record_issue(_g["group_type"], "warning", _members, f"group of {_g['n_records']} records", _treat, group_key=_g["group_key"])
        if _g["label_conflict"] or _g["category_conflict"]:
            record_issue("conflicting_annotations_in_" + _g["group_type"], "warning", _members,
                         f"label_conflict={_g['label_conflict']} category_conflict={_g['category_conflict']}",
                         "retained as supplied (never relabelled); flagged for manual review", group_key=_g["group_key"])

QUALITY_REPORT = pd.DataFrame(QUALITY_ROWS, columns=["issue_type", "severity", "row_uid", "meme_id", "group_key", "details", "treatment"])
QUALITY_SUMMARY = (QUALITY_REPORT.groupby(["issue_type", "severity", "treatment"], dropna=False)
                   .agg(records=("row_uid", "nunique")).reset_index().sort_values(["severity", "issue_type"]))
AUDIT_SUMMARY.update({
    "empty_text": int(_empty.sum()), "placeholder_text": int(_placeholder.sum()),
    "placeholder_examples": sorted(_text[_placeholder].unique().tolist()),
    "rows_with_line_breaks": int(_newlines.sum()), "rows_with_control_or_format_chars": int(_has_control.sum()),
    "duplicate_meme_ids": int(_dup_ids.sum()), "invalid_phash": int((~DF["phash_valid"]).sum()),
    "repeated_valid_phash_groups": int((DUPLICATE_GROUPS.get("group_type", pd.Series(dtype=str)) == "repeated_valid_phash").sum()),
    "exact_duplicate_text_groups": int((DUPLICATE_GROUPS.get("group_type", pd.Series(dtype=str)) == "exact_duplicate_text").sum()),
    "normalized_duplicate_text_groups": int((DUPLICATE_GROUPS.get("group_type", pd.Series(dtype=str)) == "normalized_duplicate_text").sum()),
    "groups_with_label_conflicts": int(DUPLICATE_GROUPS["label_conflict"].sum()) if len(DUPLICATE_GROUPS) else 0,
    "missing_category": int(_cat_missing.sum()), "script_counts": DF["text_script"].value_counts().to_dict(),
    "char_length": DF["char_length"].describe(percentiles=[.5, .9, .99]).round(2).to_dict(),
    "word_length": DF["word_length"].describe(percentiles=[.5, .9, .99]).round(2).to_dict(),
})
LABEL_DISTRIBUTION = pd.DataFrame({"label": LABEL_COLUMNS, "positives": Y_ALL.sum(0), "negatives": len(Y_ALL) - Y_ALL.sum(0)})
LABEL_DISTRIBUTION["prevalence"] = LABEL_DISTRIBUTION["positives"] / len(Y_ALL)
LABEL_DISTRIBUTION["imbalance_ratio_neg_per_pos"] = LABEL_DISTRIBUTION["negatives"] / LABEL_DISTRIBUTION["positives"].clip(lower=1)
CATEGORY_DISTRIBUTION = (_category.value_counts().reindex(CATEGORY_NAMES, fill_value=0).rename_axis("category")
                         .reset_index(name="records"))
CATEGORY_DISTRIBUTION["share"] = CATEGORY_DISTRIBUTION["records"] / len(DF)

write_csv(QUALITY_REPORT, DIRS["data_audit"] / "data_quality_report.csv", stamp=False)
write_csv(QUALITY_SUMMARY, DIRS["data_audit"] / "data_quality_summary.csv", stamp=False)
write_csv(DUPLICATE_GROUPS, DIRS["data_audit"] / "duplicate_and_repeated_groups.csv", stamp=False)
if len(DUPLICATE_GROUPS):
    write_csv(DUPLICATE_GROUPS[DUPLICATE_GROUPS["label_conflict"] | DUPLICATE_GROUPS["category_conflict"]],
              DIRS["data_audit"] / "conflicting_annotation_groups.csv", stamp=False)
write_csv(LABEL_DISTRIBUTION, DIRS["data_audit"] / "label_distribution.csv", stamp=False)
write_csv(CATEGORY_DISTRIBUTION, DIRS["data_audit"] / "category_distribution.csv", stamp=False)
write_json(DIRS["data_audit"] / "data_quality_summary.json", AUDIT_SUMMARY)

print("Audit summary (all records as supplied):")
print(json.dumps({k: v for k, v in AUDIT_SUMMARY.items() if k not in ("columns", "char_length", "word_length")}, indent=1, ensure_ascii=False))
display(QUALITY_SUMMARY)
display(LABEL_DISTRIBUTION.round(4))
display(CATEGORY_DISTRIBUTION.round(4))
if len(DUPLICATE_GROUPS):
    print("Repeated-pHash groups with different texts (template re-use):",
          int(((DUPLICATE_GROUPS["group_type"] == "repeated_valid_phash") & ~DUPLICATE_GROUPS["identical_raw_text"]).sum()))
    display(DUPLICATE_GROUPS.drop(columns=["row_uids"]).head(15))

# %% [markdown]
# ## 6. Exploratory data analysis
#
# Descriptive statistics of the dataset **as supplied** (all records). These figures describe the data; they are not model results and they do not feed any modelling decision. Figure styling: one fixed colour per entity (backbone colours are reused in every later figure), sequential blue for magnitudes, a blue–grey–red diverging scale for signed quantities, hairline grids, 300-DPI PNG + vector PDF with embedded TrueType fonts. Bangla text never appears in matplotlib figures except the explainability plots (Section 25), because matplotlib does not shape Bengali conjuncts; original texts stay in the CSV exports.

# %%
from matplotlib.colors import LinearSegmentedColormap

PALETTE = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
           "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
CATEGORICAL_COLORS = list(PALETTE.values())   # fixed order, validated for colour-vision deficiency on adjacent pairs
INK, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRID_COLOR, AXIS_COLOR, NEUTRAL_FILL = "#e1e0d9", "#c3c2b7", "#d9d8d2"
BACKBONE_COLORS = {"mbert": PALETTE["blue"], "distilbert": PALETTE["orange"], "banglabert": PALETTE["aqua"]}
LABEL_COLORS = {label: CATEGORICAL_COLORS[i] for i, label in enumerate(LABEL_COLUMNS)}
SEQ_CMAP = LinearSegmentedColormap.from_list("sacr_sequential_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                                       "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = LinearSegmentedColormap.from_list("sacr_diverging", ["#0d366b", "#2a78d6", "#9ec5f4", "#f0efec", "#f3a9a8", "#e34948", "#8f1f1f"])
IEEE_SINGLE_COLUMN_IN, IEEE_DOUBLE_COLUMN_IN = 3.5, 7.16
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": FIGURE_DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": AXIS_COLOR, "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY, "axes.grid": True,
    "grid.color": GRID_COLOR, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
FIGURE_INDEX: List[Dict[str, Any]] = []


def save_figure(fig, stem: str, description: str, result_figure: bool = False) -> List[Path]:
    """Save PNG (FIGURE_DPI) and PDF; diagnostic result figures get a visible stamp; registers the figure."""
    if result_figure and IS_DIAGNOSTIC:  # faint diagonal watermark: impossible to miss, never collides with legends
        fig.text(0.5, 0.5, "SOFTWARE TEST - NOT RESEARCH RESULTS" if ALLOW_TEST_ONLY_MODELS else "SMOKE DIAGNOSTIC - NOT RESEARCH RESULTS",
                 ha="center", va="center", rotation=22, fontsize=17, color=PALETTE["red"], alpha=0.13, zorder=10)
    paths = []
    for extension in (["png", "pdf"] if SAVE_PDF_FIGURES else ["png"]):
        path = DIRS["figures"] / f"{stem}.{extension}"
        fig.savefig(path, dpi=FIGURE_DPI if extension == "png" else None)
        paths.append(path)
    FIGURE_INDEX.append({"figure": stem, "description": description, "files": ", ".join(p.name for p in paths),
                         "result_type": RESULT_STAMP if result_figure else "DATA_DESCRIPTION"})
    if SHOW_INLINE:
        display(fig)
    plt.close(fig)
    return paths


def heatmap(data, *, ax, **kwargs):
    """seaborn heatmap without the background grid (gridlines must not cross cells)."""
    sns.heatmap(data, ax=ax, **kwargs)
    ax.grid(False)
    return ax


def outside_legend(fig, handles=None, ncol: int = 2):
    """Figure-level legend below the panels (constrained layout keeps it clear of tick labels)."""
    kwargs = {"ncol": ncol, "frameon": False}
    if handles is not None:
        kwargs["handles"] = handles
    try:
        return fig.legend(loc="outside lower center", **kwargs)
    except (ValueError, TypeError):  # matplotlib < 3.7 or non-constrained figure
        return fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), **kwargs)


def pretty_label(label: str) -> str:
    return label.replace("_", " ").capitalize()


# Figure 1 - binary label distribution (100% stacked bars with direct count labels)
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.1))
_pos = LABEL_DISTRIBUTION["positives"].to_numpy()
_neg = LABEL_DISTRIBUTION["negatives"].to_numpy()
_names = [pretty_label(l) for l in LABEL_COLUMNS]
_y = np.arange(len(LABEL_COLUMNS))[::-1]
ax.barh(_y, _pos / len(DF) * 100, color=PALETTE["blue"], height=0.62, label="Yes (positive)")
ax.barh(_y, _neg / len(DF) * 100, left=_pos / len(DF) * 100, color=NEUTRAL_FILL, height=0.62, label="No (negative)")
for yi, p, n in zip(_y, _pos, _neg):
    ax.text(1.5, yi, f"{p:,} ({p / len(DF):.1%})", va="center", ha="left", fontsize=6.8, color="white" if p / len(DF) > 0.18 else INK)
    ax.text(98.5, yi, f"{n:,}", va="center", ha="right", fontsize=6.8, color=INK_SECONDARY)
ax.set_yticks(_y, _names)
ax.set_xlim(0, 100)
ax.set_xlabel("Share of memes (%)")
ax.set_title(f"Binary label distribution (n = {len(DF):,})")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
save_figure(fig, "fig01_label_distribution", "Positive/negative counts per binary label (all supplied records)")

# Figure 2 - nine-category distribution
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.4))
_cd = CATEGORY_DISTRIBUTION.sort_values("records")
ax.barh(_cd["category"], _cd["records"], color=PALETTE["blue"], height=0.62)
for i, (count, share) in enumerate(zip(_cd["records"], _cd["share"])):
    ax.text(count + _cd["records"].max() * 0.01, i, f"{count:,} ({share:.1%})", va="center", fontsize=6.8, color=INK_SECONDARY)
ax.set_xlim(0, _cd["records"].max() * 1.25)
ax.set_xlabel("Memes")
ax.set_title("Content category distribution")
ax.grid(axis="y", visible=False)
save_figure(fig, "fig02_category_distribution", "Records per content category (all supplied records)")

# Figure 3 - label co-occurrence counts
COOCCURRENCE = pd.DataFrame(Y_ALL.T @ Y_ALL, index=_names, columns=_names)
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.9))
heatmap(COOCCURRENCE, annot=True, fmt="d", cmap=SEQ_CMAP, linewidths=0.8, linecolor="white", square=True,
            cbar_kws={"label": "Memes with both labels", "shrink": 0.8}, ax=ax, annot_kws={"fontsize": 7})
ax.set_title("Label co-occurrence (diagonal = label frequency)")
ax.tick_params(axis="x", rotation=30)
save_figure(fig, "fig03_label_cooccurrence", "Pairwise label co-occurrence counts")

# Figure 4 - label correlation (phi coefficient = Pearson correlation of binary indicators)
CORRELATION = pd.DataFrame(np.corrcoef(Y_ALL.T), index=_names, columns=_names)
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.9))
heatmap(CORRELATION, annot=True, fmt=".2f", cmap=DIV_CMAP, vmin=-1, vmax=1, center=0, linewidths=0.8, linecolor="white",
            square=True, cbar_kws={"label": "Phi coefficient", "shrink": 0.8}, ax=ax, annot_kws={"fontsize": 7})
ax.set_title("Label correlation (phi)")
ax.tick_params(axis="x", rotation=30)
save_figure(fig, "fig04_label_correlation", "Phi correlation between binary labels")

# Figure 5 - text length distributions (characters and whitespace tokens)
fig, axes = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COLUMN_IN, 2.2), layout="constrained")
for ax, column, xlabel in zip(axes, ["char_length", "word_length"], ["Characters per caption", "Whitespace tokens per caption"]):
    values = DF[column].to_numpy()
    upper = np.percentile(values, 99.5)
    ax.hist(np.clip(values, 0, upper), bins=40, color=PALETTE["blue"], edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(values), color=INK, linewidth=0.8)
    ax.text(np.median(values), ax.get_ylim()[1] * 0.95, f" median {np.median(values):.0f}", fontsize=6.8, va="top")
    ax.set_xlabel(xlabel + " (clipped at 99.5th pct.)")
    ax.set_ylabel("Memes")
fig.suptitle("Caption length distribution (OCR Bangla text)", fontsize=9)
save_figure(fig, "fig05_text_length_distribution", "Distribution of caption lengths")

# Figure 6 - label cardinality
CARDINALITY = pd.Series(Y_ALL.sum(1)).value_counts().reindex(range(len(LABEL_COLUMNS) + 1), fill_value=0)
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.0))
ax.bar(CARDINALITY.index, CARDINALITY.values, color=PALETTE["blue"], width=0.62)
for x, v in zip(CARDINALITY.index, CARDINALITY.values):
    ax.text(x, v + CARDINALITY.max() * 0.015, f"{v:,}", ha="center", va="bottom", fontsize=6.8, color=INK_SECONDARY)
ax.set_xlabel("Number of positive labels per meme")
ax.set_ylabel("Memes")
ax.set_ylim(0, CARDINALITY.max() * 1.15)
ax.set_title(f"Label cardinality (mean {Y_ALL.sum(1).mean():.2f})")
ax.grid(axis="x", visible=False)
save_figure(fig, "fig06_label_cardinality", "Distribution of the number of positive labels per meme")

# Figure 6b - label prevalence by category (supports the category-conditioned analysis)
CATEGORY_LABEL_PREVALENCE = DF.groupby(CATEGORY_COLUMN)[LABEL_COLUMNS].mean().reindex(CATEGORY_NAMES) * 100
fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 3.0))
heatmap(CATEGORY_LABEL_PREVALENCE.set_axis(_names, axis=1), annot=True, fmt=".0f", cmap=SEQ_CMAP, vmin=0, vmax=100,
            linewidths=0.8, linecolor="white", cbar_kws={"label": "Positive share (%)", "shrink": 0.8}, ax=ax, annot_kws={"fontsize": 6.8})
ax.set_title("Label prevalence (%) by content category")
ax.set_ylabel("")
ax.tick_params(axis="x", rotation=30)
save_figure(fig, "fig06b_category_label_prevalence", "Positive-label prevalence per category")

CLASS_IMBALANCE_REPORT = LABEL_DISTRIBUTION.assign(
    minority_class=np.where(LABEL_DISTRIBUTION["prevalence"] < 0.5, "positive", "negative"),
    minority_share=np.minimum(LABEL_DISTRIBUTION["prevalence"], 1 - LABEL_DISTRIBUTION["prevalence"]))
write_csv(CLASS_IMBALANCE_REPORT, DIRS["data_audit"] / "class_imbalance_report.csv", stamp=False)
write_csv(COOCCURRENCE.reset_index().rename(columns={"index": "label"}), DIRS["data_audit"] / "label_cooccurrence.csv", stamp=False)
write_csv(CORRELATION.reset_index().rename(columns={"index": "label"}), DIRS["data_audit"] / "label_correlation_phi.csv", stamp=False)
write_csv(CARDINALITY.rename_axis("positive_labels").reset_index(name="memes"), DIRS["data_audit"] / "label_cardinality.csv", stamp=False)
display(CLASS_IMBALANCE_REPORT.round(4))

# %% [markdown]
# ## 7. Bangla preprocessing and model-specific normalization
#
# Conservative cleaning shared by all backbones (`clean_text`):
#
# 1. Unicode **NFC** (canonical) normalization. Note that Bengali `য়/ড়/ঢ়` are Unicode composition exclusions, so NFC consistently uses the base letter + nukta form, which is also how Wikipedia (mBERT/DistilBERT pre-training text) stores them.
# 2. Line breaks, tabs and other C0/C1 control characters → a single space (memes often split one sentence across lines).
# 3. Removal of invisible format characters that carry no meaning (BOM `U+FEFF`, zero-width space, soft hyphen, word joiner, bidi marks) while **keeping ZWJ/ZWNJ** (`U+200D/U+200C`), which are orthographically meaningful in Bangla (e.g. র‍্য).
# 4. Whitespace collapsing and trimming.
#
# No lower-casing (all encoders are cased), stop-word removal, stemming, transliteration or punctuation stripping: emojis, digits, hashtags, Bangla punctuation (।) and code-mixed English words are preserved because they can signal sarcasm or humour.
#
# **BanglaBERT** additionally receives the official csebuetnlp `normalize()` (default arguments: NFKC plus Bangla-specific fixes; punctuation, URLs and emojis kept), exactly as its model card requires, for training, validation, test and explanation alike. mBERT and DistilBERT receive the shared cleaned text. None of these steps learns statistics from any partition, so applying them to every record is leakage-free.

# %%
# BOM, zero-width space, soft hyphen, word joiner, bidi marks/embeddings/overrides/isolates, non-character U+FFFE
FORMAT_CHARACTERS_TO_REMOVE = {chr(c) for c in (0xFEFF, 0x200B, 0x00AD, 0x2060, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C,
                                                0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069, 0xFFFE)}
MEANINGFUL_JOINERS = {chr(0x200C), chr(0x200D)}   # ZWNJ, ZWJ
LINE_BREAK_CHARACTERS = {"\n", "\t", "\v", "\f", chr(0x2028), chr(0x2029)}   # incl. Unicode line/paragraph separators


def clean_text(text: str) -> str:
    """Shared conservative cleaner (see the markdown above for each step)."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    pieces = []
    for ch in text:
        if ch in MEANINGFUL_JOINERS:
            pieces.append(ch)
        elif ch in LINE_BREAK_CHARACTERS:
            pieces.append(NEWLINE_REPLACEMENT)
        elif unicodedata.category(ch) == "Cc":
            pieces.append(" ")
        elif ch in FORMAT_CHARACTERS_TO_REMOVE:
            continue
        else:
            pieces.append(ch)
    return re.sub(r"\s+", " ", "".join(pieces)).strip()


def normalize_for_banglabert(cleaned_text: str) -> str:
    """Official BanglaBERT normalization applied on top of the shared cleaner."""
    if banglabert_official_normalize is None:
        raise RuntimeError("The official csebuetnlp normalizer is not available (see Section 2).")
    return banglabert_official_normalize(cleaned_text)


DF["text_clean"] = DF[TEXT_COLUMN].astype(str).map(clean_text)
DF["text_banglabert"] = DF["text_clean"].map(normalize_for_banglabert) if NORMALIZER_AVAILABLE else ""
DF["modeling_eligible"] = (DF["text_clean"] != "") & ~(DF["is_placeholder"] & (PLACEHOLDER_POLICY == "exclude"))
DF["exclusion_reason"] = np.where(DF["text_clean"] == "", "empty_text_after_cleaning",
                                  np.where(DF["is_placeholder"] & (PLACEHOLDER_POLICY == "exclude"), "placeholder_text", ""))

_raw_text = DF[TEXT_COLUMN].astype(str)
PREPROCESSING_STATS = {
    "records": int(len(DF)),
    "changed_by_nfc": int((_raw_text.map(lambda t: unicodedata.normalize("NFC", t)) != _raw_text).sum()),
    "line_breaks_replaced": int(_newlines.sum()),
    "format_characters_removed": int(_raw_text.map(lambda t: any(ch in FORMAT_CHARACTERS_TO_REMOVE for ch in t)).sum()),
    "changed_by_clean_text": int((DF["text_clean"] != _raw_text).sum()),
    "changed_by_banglabert_normalizer_after_cleaning": int((DF["text_banglabert"] != DF["text_clean"]).sum()) if NORMALIZER_AVAILABLE else None,
    "modeling_eligible": int(DF["modeling_eligible"].sum()),
    "excluded_from_modeling": DF.loc[~DF["modeling_eligible"], "exclusion_reason"].value_counts().to_dict(),
    "empty_banglabert_text_among_eligible": int(((DF["text_banglabert"] == "") & DF["modeling_eligible"]).sum()) if NORMALIZER_AVAILABLE else None,
}
write_json(DIRS["data_audit"] / "preprocessing_statistics.json", PREPROCESSING_STATS)
_examples = DF[(DF["text_clean"] != _raw_text) | ((DF["text_banglabert"] != DF["text_clean"]) & NORMALIZER_AVAILABLE)].head(8)
PREPROCESSING_EXAMPLES = pd.DataFrame({"meme_id": _examples[ID_COLUMN], "raw": _examples[TEXT_COLUMN].map(repr),
                                       "clean_text": _examples["text_clean"], "banglabert_normalized": _examples["text_banglabert"]})
write_csv(PREPROCESSING_EXAMPLES, DIRS["data_audit"] / "preprocessing_examples.csv", stamp=False)
print(json.dumps(PREPROCESSING_STATS, indent=1))
display(PREPROCESSING_EXAMPLES)

# %% [markdown]
# ## 8. Group-aware multi-label splitting and integrity checks
#
# **Leakage groups.** Records are nodes of a graph; an edge joins two records that share a *valid* pHash or the same audit text key (identical normalized text; placeholders never link). Connected components (union–find) are the units of splitting, so overlapping image/text duplicate relations are resolved consistently and a group always lands in exactly one partition.
#
# **Group-aware approximate multi-label stratification** (deterministic, seed 42). This is *not* ordinary iterative stratification, which is not group-aware. Each group is summarised by a count vector: positives of the five labels, the four sarcasm × hate-speech cells, the nine category counts and its size. With target counts $T_{s,f}=\rho_s\sum_g F_{g,f}$ for partitions $s$ with ratios $\rho=(0.70,0.15,0.15)$, the procedure minimises the weighted chi-square-like discrepancy
# $$J=\sum_s\sum_f w_f\,\frac{(A_{s,f}-T_{s,f})^2}{\max(T_{s,f},1)},\qquad A_{s,f}=\sum_{g\in s}F_{g,f},$$
# with weights 1.0 (labels), 0.5 (joint sarcasm–hate cells), 0.5 (categories) and 3.0 (size). (1) *Greedy*: groups are visited by decreasing size, then decreasing rare-label content, then a seeded random tie-break, and each is placed in the partition with the smallest increase of $J$ (this fills partitions in proportion to their remaining relative demand, the idea behind iterative stratification). (2) *Refinement*: deterministic passes of single-group moves and pairwise group swaps accepted only when $J$ strictly decreases. Achieved proportions are reported because group constraints can prevent an exact 70/15/15 division.
#
# The split is built **once**, persisted under `splits/`, and reused by every model, seed, ablation and later session. If a persisted manifest exists it is loaded and verified against the dataset hash instead of being regenerated.

# %%
class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.rank[ra] += self.rank[ra] == self.rank[rb]


def build_leakage_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Connected components over shared valid pHash and identical audit text key (placeholders excluded)."""
    frame = frame.reset_index(drop=True)
    uf = UnionFind(len(frame))
    link_types = collections.defaultdict(set)
    for link, keys, usable in [("phash", frame["phash_normalized"], frame["phash_valid"]),
                               ("text", frame["text_key"], (frame["text_key"] != "") & ~frame["is_placeholder"])]:
        positions = collections.defaultdict(list)
        for position, (key, ok) in enumerate(zip(keys, usable)):
            if ok:
                positions[key].append(position)
        for members in positions.values():
            for other in members[1:]:
                uf.union(members[0], other)
            if len(members) > 1:
                for member in members:
                    link_types[member].add(link)
    roots = [uf.find(i) for i in range(len(frame))]
    first_uid = {}
    for root, uid in zip(roots, frame["row_uid"]):
        first_uid[root] = min(first_uid.get(root, uid), uid)
    ordered_roots = sorted(first_uid, key=first_uid.get)
    root_to_group = {root: index for index, root in enumerate(ordered_roots)}
    out = frame[["row_uid"]].copy()
    out["group_id"] = [root_to_group[r] for r in roots]
    out["group_size"] = out.groupby("group_id")["row_uid"].transform("size")
    group_links = collections.defaultdict(set)
    for position, group in enumerate(out["group_id"]):
        group_links[group] |= link_types[position]
    out["group_link_types"] = out["group_id"].map(lambda g: "+".join(sorted(group_links[g])) or "singleton")
    return out


def _split_features(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    labels = frame[LABEL_COLUMNS].to_numpy(dtype=float)
    s, h = labels[:, LABEL_COLUMNS.index("sarcasm")], labels[:, LABEL_COLUMNS.index("hate_speech")]
    joint = np.stack([s * h, s * (1 - h), (1 - s) * h, (1 - s) * (1 - h)], axis=1)
    categories = np.zeros((len(frame), len(CATEGORY_NAMES)))
    valid = frame["category_id"].to_numpy() >= 0
    categories[np.where(valid)[0], frame["category_id"].to_numpy()[valid]] = 1
    features = np.concatenate([labels, joint, categories, np.ones((len(frame), 1))], axis=1)
    weights = np.concatenate([np.full(labels.shape[1], 1.0), np.full(4, 0.5), np.full(len(CATEGORY_NAMES), 0.5), [3.0]])
    return features, weights


def group_aware_multilabel_split(frame: pd.DataFrame, ratios: Dict[str, float], seed: int, passes: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Assign each leakage group to train/val/test (see markdown). Returns per-row split names and diagnostics."""
    split_names = list(ratios)
    rho = np.array([ratios[s] for s in split_names])
    row_features, weights = _split_features(frame)
    group_ids = frame["group_id"].to_numpy()
    n_groups = int(group_ids.max()) + 1
    group_features = np.zeros((n_groups, row_features.shape[1]))
    np.add.at(group_features, group_ids, row_features)
    totals = group_features.sum(0)
    targets = rho[:, None] * totals[None, :]
    denominator = np.maximum(targets, 1.0)

    def objective(allocated: np.ndarray) -> float:
        return float(((((allocated - targets) ** 2) / denominator) * weights).sum())

    rng = np.random.default_rng(seed)
    tie_break = rng.permutation(n_groups)
    sizes = group_features[:, -1]
    rarity = (group_features[:, :len(LABEL_COLUMNS)] / np.maximum(totals[:len(LABEL_COLUMNS)], 1)).sum(1)
    order = np.lexsort((tie_break, -rarity, -sizes))
    allocated = np.zeros_like(targets)
    assignment = np.full(n_groups, -1)
    for g in order:
        f = group_features[g]
        delta = ((((allocated + f - targets) ** 2) - ((allocated - targets) ** 2)) / denominator) @ weights
        best = int(np.argmin(delta))
        assignment[g] = best
        allocated[best] += f
    greedy_objective = objective(allocated)

    moves = swaps = 0
    passes_run = 0
    for _ in range(passes):
        passes_run += 1
        changed = 0
        for g in order:  # single-group moves
            s, f = assignment[g], group_features[g]
            remove = ((((allocated[s] - f - targets[s]) ** 2) - ((allocated[s] - targets[s]) ** 2)) / denominator[s]) @ weights
            best_t, best_delta = None, -1e-9
            for t in range(len(split_names)):
                if t == s:
                    continue
                add = ((((allocated[t] + f - targets[t]) ** 2) - ((allocated[t] - targets[t]) ** 2)) / denominator[t]) @ weights
                if remove + add < best_delta:
                    best_t, best_delta = t, remove + add
            if best_t is not None:
                allocated[s] -= f
                allocated[best_t] += f
                assignment[g] = best_t
                moves += 1
                changed += 1
        for g in order:  # pairwise swaps, vectorised over candidate partners
            s = assignment[g]
            for t in range(len(split_names)):
                if t == s:
                    continue
                partners = np.where(assignment == t)[0]
                if len(partners) == 0:
                    continue
                diff = group_features[partners] - group_features[g]
                es, et = allocated[s] - targets[s], allocated[t] - targets[t]
                delta = ((((es + diff) ** 2) - es ** 2) / denominator[s]) @ weights + ((((et - diff) ** 2) - et ** 2) / denominator[t]) @ weights
                k = int(np.argmin(delta))
                if delta[k] < -1e-9:
                    h = partners[k]
                    allocated[s] += diff[k]
                    allocated[t] -= diff[k]
                    assignment[g], assignment[h] = t, s
                    swaps += 1
                    changed += 1
                    break
        if changed == 0:
            break
    diagnostics = {"groups": n_groups, "greedy_objective": greedy_objective, "final_objective": objective(allocated),
                   "refinement_passes": passes_run, "moves": moves, "swaps": swaps, "seed": seed,
                   "feature_weights": {"labels": 1.0, "sarcasm_x_hate_cells": 0.5, "categories": 0.5, "size": 3.0}}
    return np.array(split_names)[assignment[group_ids]], diagnostics


def verify_split_integrity(manifest: pd.DataFrame) -> Dict[str, Any]:
    """Assert the leakage guarantees; returns a JSON-serialisable report."""
    active = manifest[manifest["split"].isin(["train", "val", "test"])]
    report: Dict[str, Any] = {"checks": {}}

    def disjoint(column: str, values_filter=None) -> Dict[str, int]:
        overlaps = {}
        for a, b in itertools.combinations(["train", "val", "test"], 2):
            va = active.loc[active["split"] == a, column]
            vb = active.loc[active["split"] == b, column]
            if values_filter is not None:
                va, vb = va[values_filter(va)], vb[values_filter(vb)]
            overlaps[f"{a}-{b}"] = len(set(va) & set(vb))
        return overlaps

    report["checks"]["row_uid_overlap"] = disjoint("row_uid")
    report["checks"]["meme_id_overlap"] = disjoint(ID_COLUMN)
    report["checks"]["group_overlap"] = disjoint("group_id")
    keyed = active.merge(DF[["row_uid", "text_key"]], on="row_uid", how="left")   # manifest already carries pHash/placeholder flags
    text_split = keyed[(keyed["text_key"] != "") & ~keyed["is_placeholder"]].groupby("text_key")["split"].nunique()
    phash_split = keyed[keyed["phash_valid"]].groupby("phash_normalized")["split"].nunique()
    report["checks"]["normalized_texts_crossing_splits"] = int((text_split > 1).sum())
    report["checks"]["valid_phash_crossing_splits"] = int((phash_split > 1).sum())
    report["checks"]["rows_assigned_once"] = bool(manifest["row_uid"].is_unique)
    failures = [name for name, value in report["checks"].items()
                if (isinstance(value, dict) and any(value.values())) or (isinstance(value, int) and not isinstance(value, bool) and value > 0)
                or value is False]
    report["passed"] = not failures
    if failures:
        raise AssertionError(f"Split integrity violated: {failures} -> {report['checks']}")
    labels = active
    overall = labels[LABEL_COLUMNS].mean()
    report["prevalence_max_abs_deviation_pct_points"] = {
        split: float((labels.loc[labels["split"] == split, LABEL_COLUMNS].mean() - overall).abs().max() * 100) for split in ["train", "val", "test"]}
    report["positive_support"] = {split: labels.loc[labels["split"] == split, LABEL_COLUMNS].sum().astype(int).to_dict()
                                  for split in ["train", "val", "test"]}
    report["every_label_has_positives_in_every_split"] = all(v > 0 for d in report["positive_support"].values() for v in d.values())
    return report


ELIGIBLE = DF[DF["modeling_eligible"]].copy()
SPLIT_FILES = {name: DIRS["splits"] / name for name in ["dataset_split_manifest.csv", "train_indices.csv", "val_indices.csv",
                                                        "test_indices.csv", "split_statistics.csv", "split_integrity_report.json"]}
_persisted_candidates = [DIRS["splits"]] + ([RESEARCH_ROOT / "splits"] if IS_SMOKE else [])
_persisted_dir = next((d for d in _persisted_candidates if (d / "dataset_split_manifest.csv").is_file()), None)

_groups = build_leakage_groups(ELIGIBLE)
ELIGIBLE = ELIGIBLE.drop(columns=[c for c in ("group_id", "group_size", "group_link_types") if c in ELIGIBLE]).merge(_groups, on="row_uid")
_regenerated, SPLIT_DIAGNOSTICS = group_aware_multilabel_split(ELIGIBLE, SPLIT_RATIOS, SPLIT_SEED, SPLIT_REFINEMENT_PASSES)
ELIGIBLE["split"] = _regenerated

if _persisted_dir is not None:
    _report_path = _persisted_dir / "split_integrity_report.json"
    _persisted_report = read_json(_report_path) if _report_path.is_file() else {}
    if _persisted_report.get("dataset_sha256") != DATASET_SHA256:
        raise RuntimeError(f"The persisted split in {_persisted_dir} was built from a different dataset file "
                           f"(sha256 {_persisted_report.get('dataset_sha256')} vs {DATASET_SHA256}). Use a new OUTPUT_ROOT; "
                           "the notebook will not silently regenerate a split.")
    _persisted = pd.read_csv(_persisted_dir / "dataset_split_manifest.csv", dtype={ID_COLUMN: str}, keep_default_na=False)
    _persisted_map = dict(zip(_persisted["row_uid"].astype(int), _persisted["split"].astype(str)))
    _eligibility_mismatch = [u for u, e in zip(DF["row_uid"], DF["modeling_eligible"])
                             if (_persisted_map.get(int(u)) == "excluded") == bool(e)]
    if set(_persisted_map) != set(DF["row_uid"].astype(int)) or _eligibility_mismatch:
        raise RuntimeError("The persisted split manifest does not cover exactly the current records/eligibility. Use a new OUTPUT_ROOT.")
    REGENERATION_MATCHES_PERSISTED = bool((ELIGIBLE["row_uid"].map(_persisted_map) == ELIGIBLE["split"]).all())
    ELIGIBLE["split"] = ELIGIBLE["row_uid"].map(_persisted_map)
    SPLIT_SOURCE = f"loaded from {_persisted_dir}"
    if not REGENERATION_MATCHES_PERSISTED:
        print("NOTE: re-running the splitter would give a different assignment (library/code change). "
              "The persisted split is used unchanged, as required.")
else:
    REGENERATION_MATCHES_PERSISTED = True
    SPLIT_SOURCE = "created in this session"

SPLIT_MANIFEST = DF[["row_uid", ID_COLUMN, "phash_normalized", "phash_valid", CATEGORY_COLUMN, "category_id"] + LABEL_COLUMNS +
                    ["is_placeholder", "modeling_eligible", "exclusion_reason"]].merge(
    ELIGIBLE[["row_uid", "group_id", "group_size", "group_link_types", "split"]], on="row_uid", how="left")
SPLIT_MANIFEST["split"] = SPLIT_MANIFEST["split"].fillna("excluded")
SPLIT_MANIFEST["group_id"] = SPLIT_MANIFEST["group_id"].fillna(-1).astype(int)
SPLIT_MANIFEST["group_size"] = SPLIT_MANIFEST["group_size"].fillna(0).astype(int)
SPLIT_MANIFEST["group_link_types"] = SPLIT_MANIFEST["group_link_types"].fillna("")
SPLIT_HASH = sha256_text(DATASET_SHA256 + "|" + "\n".join(f"{u},{s}" for u, s in zip(SPLIT_MANIFEST["row_uid"], SPLIT_MANIFEST["split"])))[:16]
SPLIT_INTEGRITY = verify_split_integrity(SPLIT_MANIFEST)

_stats_rows = []
for _split in ["train", "val", "test", "excluded"]:
    _part = SPLIT_MANIFEST[SPLIT_MANIFEST["split"] == _split]
    _row = {"split": _split, "records": len(_part), "share_of_modelled": len(_part) / max(1, SPLIT_MANIFEST["modeling_eligible"].sum())
            if _split != "excluded" else np.nan, "groups": _part["group_id"].nunique() if _split != "excluded" else 0}
    for _label in LABEL_COLUMNS:
        _row[f"{_label}_positives"] = int(_part[_label].sum())
        _row[f"{_label}_prevalence"] = _part[_label].mean() if len(_part) else np.nan
    for _cat in CATEGORY_NAMES:
        _row[f"category_{_cat}"] = int((_part[CATEGORY_COLUMN] == _cat).sum())
    _stats_rows.append(_row)
SPLIT_STATISTICS = pd.DataFrame(_stats_rows)
SPLIT_INTEGRITY.update({"dataset_sha256": DATASET_SHA256, "split_hash": SPLIT_HASH, "split_seed": SPLIT_SEED,
                        "target_ratios": SPLIT_RATIOS, "split_source": SPLIT_SOURCE,
                        "regeneration_matches_persisted": REGENERATION_MATCHES_PERSISTED,
                        "achieved_ratios": {s: float(SPLIT_STATISTICS.set_index("split").loc[s, "share_of_modelled"]) for s in ["train", "val", "test"]},
                        "algorithm": "group-aware greedy + local-search approximate multi-label stratification (see notebook Section 8)",
                        "diagnostics": SPLIT_DIAGNOSTICS, "placeholder_policy": PLACEHOLDER_POLICY,
                        "excluded_records": int((SPLIT_MANIFEST["split"] == "excluded").sum())})

if _persisted_dir is None or _persisted_dir != DIRS["splits"]:
    write_csv(SPLIT_MANIFEST, SPLIT_FILES["dataset_split_manifest.csv"], stamp=False)
    for _split in ["train", "val", "test"]:
        write_csv(SPLIT_MANIFEST.loc[SPLIT_MANIFEST["split"] == _split, ["row_uid", ID_COLUMN, "group_id"]],
                  SPLIT_FILES[f"{_split}_indices.csv"], stamp=False)
    write_csv(SPLIT_STATISTICS, SPLIT_FILES["split_statistics.csv"], stamp=False)
    write_json(SPLIT_FILES["split_integrity_report.json"], SPLIT_INTEGRITY)
print(f"Split {SPLIT_SOURCE}; split hash {SPLIT_HASH}; integrity checks passed: {SPLIT_INTEGRITY['passed']}")
print("Achieved proportions:", {k: round(v, 4) for k, v in SPLIT_INTEGRITY["achieved_ratios"].items()},
      "| max prevalence deviation (pp):", {k: round(v, 2) for k, v in SPLIT_INTEGRITY["prevalence_max_abs_deviation_pct_points"].items()})
display(SPLIT_STATISTICS[["split", "records", "share_of_modelled", "groups"] + [f"{l}_positives" for l in LABEL_COLUMNS] +
                         [f"{l}_prevalence" for l in LABEL_COLUMNS]].round(4))
print("Leakage checks:", json.dumps(SPLIT_INTEGRITY["checks"]))

# %% [markdown]
# ### Active partitions for this session
#
# Full mode uses the complete partitions. Smoke mode draws small deterministic subsets **from the same persisted partitions** (at least two positives per label when available), so no smoke example can leak across partitions either.

# %%
def deterministic_subset(frame: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    if size >= len(frame):
        return frame
    rng = np.random.default_rng(seed)
    order = list(frame.index[rng.permutation(len(frame))])
    chosen: List[int] = []
    for label in LABEL_COLUMNS:
        chosen += [i for i in order if frame.at[i, label] == 1 and i not in chosen][:2]
    chosen_set = set(chosen)
    chosen += [i for i in order if i not in chosen_set][: max(0, size - len(chosen))]
    return frame.loc[sorted(chosen[:size])]


_modelled = DF.merge(SPLIT_MANIFEST[["row_uid", "split", "group_id"]], on="row_uid")
SPLIT_FRAMES: Dict[str, pd.DataFrame] = {}
for _split in ["train", "val", "test"]:
    _frame = _modelled[_modelled["split"] == _split].sort_values("row_uid").reset_index(drop=True)
    if IS_SMOKE:
        _frame = deterministic_subset(_frame, EFFECTIVE["subset_sizes"][_split], SPLIT_SEED).reset_index(drop=True)
    SPLIT_FRAMES[_split] = _frame
ACTIVE_SPLIT_SIZES = {k: len(v) for k, v in SPLIT_FRAMES.items()}
print("Active partition sizes:", ACTIVE_SPLIT_SIZES, "(smoke subsets)" if IS_SMOKE else "")

# %% [markdown]
# ## 9. Tokenization, Dataset classes and DataLoaders
#
# Each backbone uses its **own** tokenizer, loaded with `AutoTokenizer` from the exact checkpoint (or from an explicitly configured local copy of it). Model identity is checked (`electra` / `bert` / `distilbert`); a mismatch stops execution rather than substituting another model. Texts are tokenised once per backbone with truncation at `MAX_LENGTH` and padded dynamically per batch (right padding, attention mask = 1 for real tokens). `token_type_ids` are not passed: all inputs are single segments, for which BERT/ELECTRA default to zeros and DistilBERT has none. Token-length statistics, truncation and `[UNK]` rates are reported per backbone.

# %%
EXPECTED_MODEL_TYPES = {"banglabert": "electra", "mbert": "bert", "distilbert": "distilbert"}
EXPECTED_SIGNATURES = {"banglabert": (768, 12), "mbert": (768, 12), "distilbert": (768, 6)}   # (hidden size, layers)


def model_source(backbone: str) -> Dict[str, Any]:
    local = MODEL_LOCAL_PATHS.get(backbone)
    if local:
        path = Path(local).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"MODEL_LOCAL_PATHS[{backbone!r}]={local!r} is not a directory.")
        return {"source": str(path.resolve()), "revision": None, "kind": "local_path", "hub_id": MODEL_CHECKPOINTS[backbone]}
    return {"source": MODEL_CHECKPOINTS[backbone], "revision": MODEL_REVISIONS.get(backbone), "kind": "huggingface_hub",
            "hub_id": MODEL_CHECKPOINTS[backbone]}


def hub_failure_message(backbone: str, exc: Exception) -> str:
    return (f"Could not load {MODEL_CHECKPOINTS[backbone]!r} ({type(exc).__name__}: {exc}).\n"
            "  * On Kaggle, enable Internet (Session options -> Internet) and re-run; or\n"
            f"  * attach the official model folder as a Kaggle dataset and set MODEL_LOCAL_PATHS[{backbone!r}] to it.\n"
            "  The notebook never substitutes a different model or tokenizer.")


BACKBONE_CONFIGS: Dict[str, Any] = {}
TOKENIZERS: Dict[str, Any] = {}


def get_backbone_config(backbone: str):
    if backbone not in BACKBONE_CONFIGS:
        src = model_source(backbone)
        try:
            config = AutoConfig.from_pretrained(src["source"], revision=src["revision"])
        except Exception as exc:  # network / cache / permission problems
            raise RuntimeError(hub_failure_message(backbone, exc)) from exc
        if config.model_type != EXPECTED_MODEL_TYPES[backbone]:
            raise RuntimeError(f"{src['source']} has model_type={config.model_type!r}; expected {EXPECTED_MODEL_TYPES[backbone]!r} "
                               f"for {MODEL_CHECKPOINTS[backbone]}. Refusing to substitute a different architecture.")
        signature = (config.hidden_size, config.num_hidden_layers)
        if signature != EXPECTED_SIGNATURES[backbone]:
            message = (f"{src['source']} has (hidden, layers)={signature}, but the official {MODEL_CHECKPOINTS[backbone]} has "
                       f"{EXPECTED_SIGNATURES[backbone]}.")
            if not ALLOW_TEST_ONLY_MODELS:
                raise RuntimeError(message + " Point MODEL_LOCAL_PATHS at the official checkpoint files.")
            print("TEST-ONLY MODEL:", message)
        BACKBONE_CONFIGS[backbone] = config
    return BACKBONE_CONFIGS[backbone]


def get_tokenizer(backbone: str):
    if backbone not in TOKENIZERS:
        get_backbone_config(backbone)
        src = model_source(backbone)
        try:
            tokenizer = AutoTokenizer.from_pretrained(src["source"], revision=src["revision"])
        except Exception as exc:
            raise RuntimeError(hub_failure_message(backbone, exc)) from exc
        if tokenizer.pad_token_id is None:
            raise RuntimeError(f"Tokenizer of {src['source']} has no padding token.")
        TOKENIZERS[backbone] = tokenizer
    return TOKENIZERS[backbone]


def backbone_texts(frame: pd.DataFrame, backbone: str) -> List[str]:
    """Model input text: official normalizer output for BanglaBERT, shared cleaned text otherwise."""
    if backbone == "banglabert":
        if not NORMALIZER_AVAILABLE:
            raise RuntimeError("BanglaBERT requires the official normalizer (Section 2).")
        return frame["text_banglabert"].tolist()
    return frame["text_clean"].tolist()


class MemeTextDataset(Dataset):
    """Pre-tokenised records: token ids, five binary labels, category id (-100 = missing) and the record key."""

    def __init__(self, input_ids: List[List[int]], labels: np.ndarray, category_ids: np.ndarray, row_uids: np.ndarray):
        if not (len(input_ids) == len(labels) == len(category_ids) == len(row_uids)):
            raise ValueError("MemeTextDataset inputs must have equal length")
        if labels.ndim != 2 or labels.shape[1] != len(LABEL_COLUMNS):
            raise ValueError(f"labels must have shape [N, {len(LABEL_COLUMNS)}], got {labels.shape}")
        self.input_ids, self.labels = input_ids, labels.astype(np.float32)
        self.category_ids, self.row_uids = category_ids.astype(np.int64), row_uids.astype(np.int64)

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {"input_ids": self.input_ids[index], "labels": self.labels[index],
                "category_labels": self.category_ids[index], "row_uid": self.row_uids[index]}


def make_collate_fn(pad_token_id: int) -> Callable:
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        longest = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full((len(batch), longest), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), longest), dtype=torch.long)
        for i, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[i, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :length] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "labels": torch.tensor(np.stack([item["labels"] for item in batch]), dtype=torch.float32),
                "category_labels": torch.tensor([item["category_labels"] for item in batch], dtype=torch.long),
                "row_uid": torch.tensor([item["row_uid"] for item in batch], dtype=torch.long)}
    return collate


TOKENIZED_SPLITS: Dict[str, Dict[str, MemeTextDataset]] = {}


def get_tokenized_splits(backbone: str) -> Dict[str, MemeTextDataset]:
    if backbone not in TOKENIZED_SPLITS:
        tokenizer = get_tokenizer(backbone)
        datasets = {}
        for split, frame in SPLIT_FRAMES.items():
            encoded = tokenizer(backbone_texts(frame, backbone), truncation=True, max_length=MAX_LENGTH, padding=False)
            datasets[split] = MemeTextDataset(encoded["input_ids"], frame[LABEL_COLUMNS].to_numpy(),
                                              frame["category_id"].to_numpy(), frame["row_uid"].to_numpy())
        TOKENIZED_SPLITS[backbone] = datasets
    return TOKENIZED_SPLITS[backbone]


def make_loader(dataset: MemeTextDataset, batch_size: int, shuffle: bool, backbone: str, seed: Optional[int] = None) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed if seed is not None else RANDOM_SEED)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None,
                      collate_fn=make_collate_fn(get_tokenizer(backbone).pad_token_id), num_workers=NUM_WORKERS,
                      worker_init_fn=seed_worker if NUM_WORKERS > 0 else None, pin_memory=DEVICE.type == "cuda")


TOKEN_LENGTH_ROWS, TOKEN_LENGTHS = [], {}
for _backbone in BACKBONES_IN_USE:
    _tok = get_tokenizer(_backbone)
    for _split, _frame in SPLIT_FRAMES.items():
        _ids = _tok(backbone_texts(_frame, _backbone), truncation=False, padding=False)["input_ids"]
        _lengths = np.array([len(x) for x in _ids])
        _unk = _tok.unk_token_id
        _n_tokens = sum(len(x) - 2 for x in _ids)
        TOKEN_LENGTHS.setdefault(_backbone, []).extend(_lengths.tolist())
        TOKEN_LENGTH_ROWS.append({"backbone": _backbone, "tokenizer": type(_tok).__name__, "split": _split, "records": len(_lengths),
                                  "mean": _lengths.mean(), "median": np.median(_lengths), "p95": np.percentile(_lengths, 95),
                                  "p99": np.percentile(_lengths, 99), "max": _lengths.max(),
                                  "truncated_share_at_max_length": float((_lengths > MAX_LENGTH).mean()),
                                  "unk_token_rate": (sum(x.count(_unk) for x in _ids) / max(1, _n_tokens)) if _unk is not None else np.nan})
    get_tokenized_splits(_backbone)
TOKEN_LENGTH_STATISTICS = pd.DataFrame(TOKEN_LENGTH_ROWS)
write_csv(TOKEN_LENGTH_STATISTICS, DIRS["data_audit"] / "tokenizer_length_statistics.csv", stamp=False)
display(TOKEN_LENGTH_STATISTICS.round(4))

if TOKEN_LENGTHS:
    fig, ax = plt.subplots(figsize=(IEEE_SINGLE_COLUMN_IN, 2.3))
    _upper = max(np.percentile(v, 99.5) for v in TOKEN_LENGTHS.values())
    _bins = np.linspace(0, _upper, 40)
    for _backbone, _values in TOKEN_LENGTHS.items():
        ax.hist(np.clip(_values, 0, _upper), bins=_bins, histtype="step", linewidth=1.4, color=BACKBONE_COLORS[_backbone],
                label=BACKBONE_DISPLAY_NAMES[_backbone])
    ax.axvline(MAX_LENGTH, color=INK, linewidth=0.8)
    ax.text(MAX_LENGTH, ax.get_ylim()[1] * 0.95, " MAX_LENGTH", fontsize=6.8, va="top")
    ax.set_xlabel("Subword tokens per caption (incl. special tokens)")
    ax.set_ylabel("Memes")
    ax.set_title("Tokenizer length distribution by backbone")
    ax.legend()
    save_figure(fig, "fig07_token_length_distribution", "Tokenized lengths per backbone tokenizer (active partitions)")

    _probe_backbone = BACKBONES_IN_USE[0]
    _probe = next(iter(make_loader(get_tokenized_splits(_probe_backbone)["train"], 4, shuffle=True, seed=RANDOM_SEED, backbone=_probe_backbone)))
    assert _probe["input_ids"].shape == _probe["attention_mask"].shape and _probe["labels"].shape[1] == len(LABEL_COLUMNS)
    assert torch.all(_probe["attention_mask"].sum(1) >= 2), "every sequence must contain at least [CLS] and [SEP]"
    print("DataLoader probe:", {k: tuple(v.shape) for k, v in _probe.items()})
