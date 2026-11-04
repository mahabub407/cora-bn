"""Fast SACR-BN software tests: data pipeline, split, models, losses, optimisation, metrics, IG (tiny random encoders).

Runs notebook Sections 1-17 (smoke mode, tiny local encoders, real CSV) and then checks properties of the defined
objects. No downloads, no research results. Usage: python3 .build/test_sacr_bn_models.py
"""
import ast
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sacr_bn_testlib as T  # noqa: E402

BUILD = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "sacr_bn_unit_tests"


def define_section_functions(ns: dict, section: int) -> None:
    """Execute only the function definitions of a later section (e.g. Section 25 IG helpers)."""
    for _, sec, source in T.code_cells_by_section():
        if sec == section:
            tree = ast.parse(source)
            functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=functions, type_ignores=[]), f"section_{section}_functions", "exec"), ns)


def main() -> None:
    started = time.perf_counter()
    models = T.build_tiny_models(WORK / "tiny_models")
    import shutil
    shutil.rmtree(WORK / "outputs", ignore_errors=True)
    ns = T.run_notebook(T.test_overrides(WORK / "outputs" / "SACR_BN", models, RUN_MODE="smoke"), WORK / "unit_log.txt", last_section=17)
    import numpy as np
    import pandas as pd
    import torch
    results = {}

    def check(name, condition, detail=""):
        if not condition:
            raise AssertionError(f"{name} failed {detail}")
        results[name] = "passed"

    # ---------------- data, labels, audit ----------------
    raw, df, labels = ns["RAW_DF"], ns["DF"], ns["LABEL_COLUMNS"]
    check("row_count", len(raw) == 5126 and len(df) == 5126)
    check("columns", list(raw.columns) == ns["EXPECTED_COLUMNS"])
    check("labels_yes_no_converted", ((raw[labels] == "Yes").to_numpy().astype(int) == df[labels].to_numpy()).all())
    check("label_prevalence", df[labels].sum().to_dict() == {"sarcasm": 3999, "funny": 3605, "vulgar": 1172, "violent": 354, "hate_speech": 2003})
    check("category_ids", sorted(df["category_id"].unique().tolist()) == list(range(9)))
    check("placeholders_found", int(df["is_placeholder"].sum()) == 7)
    check("invalid_phash_flagged", int((~df["phash_valid"]).sum()) == 1)
    q = ns["QUALITY_REPORT"]
    check("audit_reports_affected_records", {"placeholder_text", "invalid_phash", "repeated_valid_phash", "normalized_duplicate_text"} <= set(q["issue_type"]))
    check("raw_frame_unmodified", ns["frame_fingerprint"](raw) == ns["RAW_FINGERPRINT"])

    # ---------------- preprocessing ----------------
    clean = ns["clean_text"]
    zwj = chr(0x200D)
    check("clean_keeps_zwj", zwj in clean("র" + zwj + "্যাব"))
    check("clean_removes_bom_and_newlines", clean(chr(0xFEFF) + "এক\r\nদুই\tতিন ") == "এক দুই তিন")
    check("clean_keeps_emoji_digits_hashtags", clean("#বাংলা ১২৩ 😀 abc") == "#বাংলা ১২৩ 😀 abc")
    frame = ns["SPLIT_FRAMES"]["train"]
    check("banglabert_uses_official_normalizer", ns["backbone_texts"](frame, "banglabert") == frame["text_banglabert"].tolist())
    check("mbert_uses_clean_text", ns["backbone_texts"](frame, "mbert") == frame["text_clean"].tolist())
    check("never_uses_translation", ns["TEXT_COLUMN"] == "bengali_text")

    # ---------------- split ----------------
    manifest = ns["SPLIT_MANIFEST"]
    check("split_integrity", ns["SPLIT_INTEGRITY"]["passed"])
    check("excluded_are_placeholders", set(manifest.loc[manifest["split"] == "excluded", "row_uid"]) == set(df.loc[df["is_placeholder"], "row_uid"]))
    groups = manifest[manifest["group_id"] >= 0].groupby("group_id")["split"].nunique()
    check("groups_in_one_split", int(groups.max()) == 1)
    ratios = ns["SPLIT_INTEGRITY"]["achieved_ratios"]
    check("ratios_close_to_target", all(abs(ratios[k] - v) < 0.01 for k, v in ns["SPLIT_RATIOS"].items()), ratios)
    deviation = ns["SPLIT_INTEGRITY"]["prevalence_max_abs_deviation_pct_points"]
    check("prevalence_preserved", max(deviation.values()) < 1.0, deviation)
    regenerated, _ = ns["group_aware_multilabel_split"](ns["ELIGIBLE"], ns["SPLIT_RATIOS"], ns["SPLIT_SEED"], ns["SPLIT_REFINEMENT_PASSES"])
    check("split_deterministic", (regenerated == ns["ELIGIBLE"]["split"].to_numpy()).all())
    tampered = manifest.copy()
    multi = tampered[(tampered["group_size"] > 1) & (tampered["split"] != "excluded")].iloc[0]
    other = "val" if multi["split"] != "val" else "test"
    tampered.loc[tampered["row_uid"] == multi["row_uid"], "split"] = other
    try:
        ns["verify_split_integrity"](tampered)
        check("leakage_detected", False)
    except AssertionError:
        results["leakage_detected"] = "passed"
    for name in ["dataset_split_manifest.csv", "train_indices.csv", "val_indices.csv", "test_indices.csv", "split_statistics.csv",
                 "split_integrity_report.json"]:
        check(f"split_file_{name}", (ns["DIRS"]["splits"] / name).is_file())

    # ---------------- models ----------------
    tiny = ns["tiny_test_encoder"]
    registry = ns["EXPERIMENT_REGISTRY"]
    torch.manual_seed(0)
    model = ns["build_model"](registry["E6"], tiny("electra")).eval()
    import inspect
    check("forward_takes_no_labels", "labels" not in inspect.signature(model.forward).parameters)
    ids = torch.randint(5, 97, (4, 10))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        out = model(ids, mask, return_details=True)
        out2 = model(torch.randint(5, 97, (4, 10)), mask, return_details=True)
    check("relation_attention_sample_dependent", not torch.allclose(out["relation_attention"][0], out["relation_attention"][1]))
    check("relation_attention_input_dependent", not torch.allclose(out["relation_attention"], out2["relation_attention"]))
    check("gate_probability_range", bool(((out["sarcasm_probability"] > 0) & (out["sarcasm_probability"] < 1)).all()))
    check("gate_shape", tuple(out["gates"].shape) == (4, 4, 48))
    gate = ns["SarcasmAwareGate"](48, 5, 0, 0.1).eval()
    z = torch.randn(3, 5, 48)
    gated, info = gate(z)
    check("sarcasm_representation_unchanged_by_gate", torch.equal(gated[:, 0], z[:, 0]) and not torch.allclose(gated[:, 1:], z[:, 1:]))
    check("gate_uses_predicted_probability", torch.allclose(info["sarcasm_probability"], torch.sigmoid(info["sarcasm_prelim_logits"])))
    counts = {e: ns["count_parameters"](ns["build_model"](registry[e], tiny("bert")))["new_modules"] for e in ["E3", "A1", "A2", "A3", "A4", "A5", "E6"]}
    check("parameter_counts_monotonic", counts["E3"] < counts["A1"] < counts["A2"] < min(counts["A3"], counts["A4"]) <= max(counts["A3"], counts["A4"]) < counts["E6"]
          and counts["A5"] < counts["E6"], counts)
    a5 = ns["build_model"](registry["A5"], tiny("distilbert"))
    check("disabled_module_absent", a5.category_head is None and a5.sarcasm_gate is not None)
    a2 = ns["build_model"](registry["A2"], tiny("bert"))
    check("ablation_a2_modules", a2.sarcasm_gate is None and a2.label_relation is None and a2.task_attention is not None)
    check("architecture_self_test", (ns["ARCHITECTURE_SELF_TEST"]["status"] == "passed").all() and len(ns["ARCHITECTURE_SELF_TEST"]) == 36)

    # mixed precision: CPU bfloat16 autocast emulates the reduced-precision dtype interplay (LayerNorm in FP32, matmuls in
    # low precision) of the CUDA FP16/BF16 path that cannot be executed without a GPU
    for exp_id in ["E3", "A1", "A2", "A3", "A4", "A5", "E6"]:
        for family in ["electra", "bert", "distilbert"]:
            amp_model = ns["build_model"](registry[exp_id], tiny(family)).train()
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                amp_out = amp_model(ids, mask)
            amp_loss = ns["MultiTaskLoss"](registry[exp_id], torch.ones(5))(amp_out, (torch.rand(4, 5) > 0.5).float(), torch.tensor([0, 1, 2, 3]))
            amp_loss["total"].backward()
            assert torch.isfinite(amp_loss["total"]), (exp_id, family)
    results["mixed_precision_dtype_safety_cpu_bf16"] = "passed"

    # ---------------- losses ----------------
    import torch.nn.functional as F
    pos_weight = torch.tensor([0.5, 1.0, 2.0, 4.0, 1.5])
    logits = torch.randn(6, 5)
    y = (torch.rand(6, 5) > 0.5).float()
    cats = torch.tensor([0, 1, -100, 3, 4, 8])
    outputs = {"logits": logits, "category_logits": torch.randn(6, 9), "sarcasm_prelim_logits": torch.randn(6)}
    loss = ns["MultiTaskLoss"](registry["E6"], pos_weight)(outputs, y, cats)
    manual_main = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
    manual_cat = F.cross_entropy(outputs["category_logits"][cats != -100], cats[cats != -100])
    manual_pre = F.binary_cross_entropy_with_logits(outputs["sarcasm_prelim_logits"], y[:, 0], pos_weight=pos_weight[:1])
    check("weighted_bce_main", torch.allclose(loss["main"], manual_main, atol=1e-6))
    check("category_ignore_index", torch.allclose(loss["category"], manual_cat, atol=1e-6))
    check("prelim_loss", torch.allclose(loss["sarcasm_prelim"], manual_pre, atol=1e-6))
    check("total_loss", torch.allclose(loss["total"], manual_main + ns["CATEGORY_LOSS_WEIGHT"] * manual_cat + ns["SARCASM_PRELIM_LOSS_WEIGHT"] * manual_pre, atol=1e-6))
    base = ns["MultiTaskLoss"](registry["E3"], pos_weight)({"logits": logits, "category_logits": None, "sarcasm_prelim_logits": None}, y, cats)
    check("baseline_has_no_aux_losses", float(base["category"]) == 0 and float(base["sarcasm_prelim"]) == 0 and torch.allclose(base["total"], manual_main))
    s1 = ns["MultiTaskLoss"](registry["S1"], pos_weight, "bce")(outputs, y, cats)
    check("unweighted_bce_loss", torch.allclose(s1["main"], F.binary_cross_entropy_with_logits(logits, y), atol=1e-6))
    asl = ns["asymmetric_loss_with_logits"](logits, y, 4.0, 0.0, 0.05)
    check("asl_finite_nonnegative", bool(torch.isfinite(asl).all() and (asl >= 0).all()))
    train = ns["SPLIT_FRAMES"]["train"][labels].to_numpy()
    expected = np.minimum((len(train) - train.sum(0)) / train.sum(0), ns["POS_WEIGHT_CAP"])
    check("pos_weight_from_training_only", np.allclose(ns["POS_WEIGHT"].numpy(), expected))

    # ---------------- optimisation: layer-wise LR decay, weight EMA ----------------
    hp = dict(ns["BASE_HYPERPARAMETERS"])
    optimizer = ns["build_optimizer"](model, hp)
    groups = {g["name"]: g for g in optimizer.param_groups}
    n_layers = model.encoder.config.num_hidden_layers
    check("llrd_top_layer_full_lr", abs(max(g["lr"] for n, g in groups.items() if n.startswith("encoder")) - hp["encoder_learning_rate"]) < 1e-15)
    check("llrd_embeddings_decayed", abs(groups["encoder_d00_decay"]["lr"] - hp["encoder_learning_rate"] * hp["layerwise_lr_decay"] ** n_layers) < 1e-15)
    check("no_decay_groups", all(g["weight_decay"] == 0.0 for n, g in groups.items() if n.endswith("no_decay"))
          and all(g["weight_decay"] == hp["weight_decay"] for n, g in groups.items() if n.endswith("_decay") and not n.endswith("no_decay")))
    check("head_lr", all(g["lr"] == hp["head_learning_rate"] for n, g in groups.items() if n.startswith("head")))
    ids_in_groups = [id(p) for g in optimizer.param_groups for p in g["params"]]
    check("all_params_in_optimizer_once", len(ids_in_groups) == len(set(ids_in_groups)) == len(list(model.parameters())))
    depth = ns["encoder_depth"]
    check("encoder_depth_parsing", depth("encoder.encoder.layer.3.attention.self.query.weight", 12) == 4
          and depth("encoder.transformer.layer.5.ffn.lin1.weight", 6) == 6 and depth("encoder.embeddings.word_embeddings.weight", 12) == 0
          and depth("encoder.embeddings_project.weight", 12) == 0 and depth("encoder.pooler.dense.weight", 12) == 13)
    ema_model = ns["build_model"](registry["A2"], tiny("bert"))
    ema = ns["WeightEMA"](ema_model, 0.9)
    before = {n: p.detach().clone() for n, p in ema_model.named_parameters()}
    with torch.no_grad():
        for parameter in ema_model.parameters():
            parameter.add_(1.0)
    ema.update(ema_model)
    warm = min(0.9, 2.0 / 11.0)
    ema.swap_in(ema_model)
    check("ema_average", all(torch.allclose(p, before[n] + (1.0 - warm), atol=1e-6) for n, p in ema_model.named_parameters()))
    ema.swap_out(ema_model)
    check("ema_restores_live_weights", all(torch.allclose(p, before[n] + 1.0) for n, p in ema_model.named_parameters()))

    # ---------------- validation-only hyperparameter search plumbing ----------------
    candidates = ns["search_candidates"]()
    check("search_candidates", len(candidates) == int(np.prod([len(v) for v in ns["EFFECTIVE"]["search_space"].values()]))
          and len({ns["hp_tag"](c) for c in candidates}) == len(candidates))
    root = ns["hyperparameter_root"]
    check("hyperparameter_roots", root("A3") == "E6" and root("S1") == "E6" and root("A0") == "E3" and root("A6") == "E6" and root("E2") == "E2")
    check("no_selection_before_search", ns["resolve_hyperparameters"]("E6", allow_search=False) is None)
    ns["RUN_HYPERPARAMETER_SEARCH"] = False
    hp_e6, hp_a3, hp_s1 = (ns["resolve_hyperparameters"](e) for e in ("E6", "A3", "S1"))
    ns["RUN_HYPERPARAMETER_SEARCH"] = True
    check("ablations_inherit_e6", hp_a3 == hp_e6)
    check("s1_uses_the_other_bce", hp_s1["loss_type"] == ns["alternative_loss"](hp_e6["loss_type"]) != hp_e6["loss_type"]
          and {k: v for k, v in hp_s1.items() if k != "loss_type"} == {k: v for k, v in hp_e6.items() if k != "loss_type"})
    scheduler, warmup = ns["build_linear_warmup_scheduler"](torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0), 100, 0.1)
    factors = [scheduler.lr_lambdas[0](s) for s in (0, 5, 10, 55, 100)]
    check("linear_warmup_decay", warmup == 10 and np.allclose(factors, [0.0, 0.5, 1.0, 0.5, 0.0]), factors)

    # ---------------- metrics and thresholds ----------------
    y_true = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [1, 1, 0, 0, 1], [0, 1, 1, 0, 0]])
    probs = np.array([[0.9, 0.2, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1], [0.8, 0.7, 0.1, 0.1, 0.6], [0.3, 0.6, 0.7, 0.2, 0.2]])
    m = ns["compute_multilabel_metrics"](y_true, probs, 0.5)
    check("perfect_predictions", m["aggregate"]["subset_accuracy"] == 1.0 and m["aggregate"]["samples_f1"] == 1.0)
    check("undefined_auc_is_nan", np.isnan(m["per_label"]["violent"]["roc_auc"]))
    check("macro_f1_zero_division", abs(m["aggregate"]["macro_f1"] - 0.8) < 1e-12)
    tie = ns["tune_thresholds"](np.array([[1, 0, 0, 0, 0]] * 2 + [[0, 0, 0, 0, 0]] * 2), np.array([[0.95] * 5, [0.95] * 5, [0.05] * 5, [0.05] * 5]))
    check("threshold_tie_break_closest_to_default", tie["sarcasm"]["threshold"] == 0.5, tie["sarcasm"]["threshold"])
    check("metric_self_test", isinstance(ns["METRIC_SELF_TEST"], dict))

    # ---------------- fingerprint ----------------
    fp1 = ns["run_fingerprint"](registry["E6"], 42, hp)[0]
    old = ns["BATCH_SIZE"]
    ns["BATCH_SIZE"] = old * 2
    fp2 = ns["run_fingerprint"](registry["E6"], 42, hp)[0]
    ns["BATCH_SIZE"] = old
    check("fingerprint_tracks_hyperparameters", fp1 != fp2 and ns["run_fingerprint"](registry["E6"], 42, hp)[0] == fp1)
    check("fingerprint_tracks_searched_values", fp1 != ns["run_fingerprint"](registry["E6"], 42, {**hp, "encoder_learning_rate": 5e-5})[0])
    check("fingerprint_tracks_stage", fp1 != ns["run_fingerprint"](registry["E6"], 42, hp, "search")[0])
    check("fingerprint_tracks_seed", fp1 != ns["run_fingerprint"](registry["E6"], 52, hp)[0])
    check("alias_same_run", ns["canonical_id"]("A6") == "E6" and ns["canonical_id"]("A0") == "E3")

    # ---------------- integrated gradients ----------------
    define_section_functions(ns, 25)
    torch.manual_seed(3)
    ig_model = ns["build_model"](registry["E6"], tiny("electra")).eval()
    ig_ids = torch.randint(5, 97, (1, 9))
    ig_ids[0, 0], ig_ids[0, -1] = 2, 3
    ig_mask = torch.ones_like(ig_ids)
    baseline = ig_ids.clone()
    baseline[0, 1:-1] = 0
    manual = ns["integrated_gradients_manual"](ig_model, ig_ids, ig_mask, baseline, 4, 400, 64).numpy()
    with torch.no_grad():
        delta = float(ig_model(ig_ids, ig_mask)["logits"][0, 4] - ig_model(baseline, ig_mask)["logits"][0, 4])
    check("manual_ig_completeness", abs(manual.sum() - delta) < 1e-3 * max(1.0, abs(delta)), (manual.sum(), delta))
    if ns["CAPTUM_AVAILABLE"]:
        from captum.attr import LayerIntegratedGradients
        lig = LayerIntegratedGradients(lambda i, m: ig_model(i, m)["logits"][:, 4], ig_model.encoder.get_input_embeddings())
        captum_attr = lig.attribute(ig_ids, baselines=baseline, additional_forward_args=(ig_mask,), n_steps=400,
                                    method="riemann_trapezoid").sum(-1)[0].detach().numpy()
        check("captum_matches_manual_ig", np.allclose(captum_attr, manual, atol=1e-4 * max(1.0, np.abs(manual).max())), (captum_attr, manual))
        _, gap, method, _, _ = ns["integrated_gradients"](ig_model, ig_ids, ig_mask, baseline, 4, 64)
        check("notebook_ig_uses_captum", "Captum" in method and abs(gap) < 0.05 * max(1.0, abs(delta)), (method, gap))

    captum_flag = ns["CAPTUM_AVAILABLE"]
    ns["CAPTUM_AVAILABLE"] = False   # emulate a session where Captum could not be installed or imported
    _, gap_fallback, method_fallback, _, _ = ns["integrated_gradients"](ig_model, ig_ids, ig_mask, baseline, 4, 64)
    ns["CAPTUM_AVAILABLE"] = captum_flag
    check("fallback_ig_used_and_labelled", "in-notebook" in method_fallback and abs(gap_fallback) < 0.05 * max(1.0, abs(delta)),
          (method_fallback, gap_fallback))

    report = {"status": "passed", "tests": len(results), "seconds": round(time.perf_counter() - started, 1), "results": results,
              "environment": {k: ns["ENVIRONMENT_INFO"]["packages"].get(k) for k in ("torch", "transformers", "pandas", "numpy", "scikit-learn", "captum")}
              | {"python": ns["ENVIRONMENT_INFO"]["python"].split()[0]},
              "scope": "software tests with tiny random local encoders; no research results"}
    tag = f"py{sys.version_info.major}{sys.version_info.minor}_transformers{report['environment']['transformers']}"
    (BUILD / "sacr_bn" / "test_reports").mkdir(exist_ok=True)
    (BUILD / "sacr_bn" / "test_reports" / f"model_test_report__{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
