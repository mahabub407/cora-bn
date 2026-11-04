"""End-to-end execution of every SACR-BN notebook code cell with TINY RANDOM local encoders (no downloads).

Scenarios (all on the real CSV, CPU):
  1. smoke mode, all 30 sections                     -> validation-only search (frozen, no test outputs), every
                                                        experiment/ablation completes, all artifacts written
  2. smoke mode again on the same output folder      -> resume: completed runs verified and skipped, no new search
  3. full mode, 2 seeds x 2 epochs, all experiments  -> search + multi-seed aggregation, early stopping, bootstrap CIs
  4. full mode with one changed hyperparameter        -> refuses to reuse runs/selections (fingerprint mismatch)
  5. corrupted label value in a copy of the CSV       -> Section 5 rejects unknown annotations
  6. partial schedule (only E1)                       -> every analysis section still runs and reports "incomplete"
  7. search switched off                              -> defaults used; S1 still takes the other BCE variant
Outputs are stamped SOFTWARE_TEST_ONLY and are never research results. Usage: python3 .build/test_sacr_bn_notebook.py
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sacr_bn_testlib as T  # noqa: E402

BUILD = Path(__file__).resolve().parent
WORK = Path(tempfile.gettempdir()) / "sacr_bn_integration"


def expect_failure(overrides: dict, log: Path, last_section: int, needle: str) -> str:
    try:
        T.run_notebook(overrides, log, last_section=last_section)
    except Exception as exc:  # noqa: BLE001 - we assert on the message below
        if needle not in str(exc):
            raise AssertionError(f"expected an error containing {needle!r}, got {type(exc).__name__}: {exc}") from exc
        return f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    raise AssertionError(f"expected failure containing {needle!r}, but the notebook succeeded")


def main() -> None:
    started = time.perf_counter()
    shutil.rmtree(WORK / "outputs", ignore_errors=True)
    models = T.build_tiny_models(WORK / "tiny_models")
    report = {"scope": "software integration test with tiny RANDOM local encoders (ELECTRA/BERT/DistilBERT families); "
                       "no pretrained weights, no research results", "scenarios": {}}

    # 1. smoke mode
    smoke_root = WORK / "outputs" / "smoke" / "SACR_BN"
    ns = T.run_notebook(T.test_overrides(smoke_root, models, RUN_MODE="smoke"), WORK / "log_1_smoke.txt")
    results = ns["RESULTS_DIR"]
    assert results.name == "SACR_BN_SMOKE_DIAGNOSTICS", results
    summary = ns["FINAL_SUMMARY"]
    assert summary["completed_entries"] == summary["planned_entries"] == 14, summary
    assert "FAIL" not in summary["checklist"], summary
    statuses = {m["run"]: m["status"] for m in ns["RUN_MANIFESTS"].values()}
    assert len(statuses) == 12 and set(statuses.values()) == {"completed"}, statuses
    selections = ns["load_selections"]()
    assert sorted(selections) == ["E1", "E2", "E3", "E4", "E5", "E6"], sorted(selections)
    assert all(len(v["candidates"]) == 2 and not v["test_partition_used"] for v in selections.values())
    for entry in selections.values():
        for cand in entry["candidates"]:
            search_metrics = json.loads((results / "metrics" / f"{cand['run']}_metrics.json").read_text())
            assert search_metrics["test_evaluated"] is False and "test" not in search_metrics, cand["run"]
            assert not (results / "predictions" / f"{cand['run']}_test.csv").exists(), cand["run"]
    e6_hp = selections["E6"]["hyperparameters"]
    s1_manifest = json.loads((results / "logs/runs/S1_seed42/run_manifest.json").read_text())
    a3_manifest = json.loads((results / "logs/runs/A3_seed42/run_manifest.json").read_text())
    assert a3_manifest["hyperparameters"] == e6_hp and s1_manifest["hyperparameters"]["loss_type"] != e6_hp["loss_type"]
    assert all(json.loads((results / f"logs/runs/{r}/run_manifest.json").read_text())["started_at_utc"] >= selections[ns["hyperparameter_root"](r.split("_")[0])]["frozen_at_utc"]
               for r in statuses), "a final run started before its hyperparameters were frozen"
    expected = ["experiment_summary.csv", "experiment_summary.json", "README_results.md", "NOT_RESEARCH_RESULTS.txt",
                "splits/dataset_split_manifest.csv", "splits/train_indices.csv", "splits/val_indices.csv", "splits/test_indices.csv",
                "splits/split_statistics.csv", "splits/split_integrity_report.json", "data_audit/data_quality_report.csv",
                "data_audit/class_imbalance_report.csv", "configs/category_mapping.json", "configs/global_config.json",
                "configs/E6_seed42_thresholds.json", "metrics/E6_seed42_metrics.json", "predictions/E6_seed42_test.csv",
                "logs/runs/E6_seed42/run_manifest.json", "logs/runs/E6_seed42/history.csv", "logs/integrity_checklist.csv",
                "checkpoints/E6_seed42/model_state.pt", "checkpoints/E3_seed42/model_state.pt",
                "configs/selected_hyperparameters.json", "configs/hyperparameter_search_results.csv",
                "metrics/hyperparameter_search_validation_results.csv",
                "explainability/integrated_gradients_examples.html", "explainability/integrated_gradients_token_attributions.csv",
                "explainability/sarcasm_gate_activation_summary.csv", "ablations/ablation_results.csv",
                "statistics/paired_cluster_bootstrap_macro_f1.csv", "environment/environment.json"]
    expected += [f"paper_tables/{t}.{ext}" for t in ["table_I_dataset_statistics", "table_II_model_comparison", "table_III_per_label",
                                                      "table_IV_ablations", "table_V_sarcasm_conditioned_hate_speech",
                                                      "table_VI_computational_cost", "table_VII_hyperparameter_search"] for ext in ("csv", "tex")]
    figures = ["fig00_architecture_diagram", "fig01_label_distribution", "fig02_category_distribution", "fig03_label_cooccurrence",
               "fig04_label_correlation", "fig05_text_length_distribution", "fig06_label_cardinality", "fig07_token_length_distribution",
               "fig08_training_loss_curves", "fig09_validation_loss_curves", "fig10_validation_macro_f1_curves", "fig11_model_comparison",
               "fig12_per_label_f1", "fig13_confusion_matrices_E6", "fig14_roc_curves_E6", "fig15_pr_curves_E6", "fig16_ablation_study",
               "fig17_sarcasm_subgroups", "fig18_violence_pr_curves", "fig19_category_confusion_matrix", "fig20_category_conditioned_f1",
               "fig22_label_relation_attention", "fig23_sarcasm_gate_activation"]
    expected += [f"figures/{f}.{ext}" for f in figures for ext in ("png", "pdf")]
    missing = [p for p in expected if not (results / p).is_file()]
    assert not missing, missing
    assert list((results / "figures").glob("fig21_integrated_gradients_*.png")), "IG figures missing"
    assert ns["EXPLANATIONS"] and all(abs(e["completeness_gap"]) < 0.25 for e in ns["EXPLANATIONS"]), [e["completeness_gap"] for e in ns["EXPLANATIONS"]]
    assert ns["ARCHIVE_PATH"].is_file()
    import zipfile
    with zipfile.ZipFile(ns["ARCHIVE_PATH"]) as archive:
        names = archive.namelist()
    assert names and not any("/checkpoints/" in n for n in names), "checkpoints must be excluded from the default ZIP"
    import pandas as pd
    stamped = pd.read_csv(results / "metrics" / "table1_standard_baselines.csv")
    assert (stamped["result_type"] == "SOFTWARE_TEST_ONLY__TINY_RANDOM_MODELS__NOT_RESEARCH_RESULTS").all()
    tex = (results / "paper_tables" / "table_II_model_comparison.tex").read_text()
    assert r"\toprule" in tex and "SOFTWARE" in tex
    first_manifest = json.loads((results / "logs/runs/E6_seed42/run_manifest.json").read_text())
    report["scenarios"]["1_smoke"] = {"status": "passed", "seconds": round(ns["_elapsed_seconds"], 1), "runs": len(statuses),
                                      "search_runs": sum(len(v["candidates"]) for v in selections.values()),
                                      "figures": summary["figures"], "paper_tables": summary["paper_tables"],
                                      "checklist": summary["checklist"], "zip_entries": len(names)}

    # 2. resume: identical configuration -> nothing retrained
    ns2 = T.run_notebook(T.test_overrides(smoke_root, models, RUN_MODE="smoke"), WORK / "log_2_resume.txt")
    log_text = (WORK / "log_2_resume.txt").read_text()
    import re
    skipped = set(re.findall(r"\[skip\] (\S+?):", log_text))
    assert len(skipped) == 12 and "[train]" not in log_text and "[search]" not in log_text, \
        f"resume should skip all 12 completed runs without searching again, skipped {sorted(skipped)}"
    second_manifest = json.loads((results / "logs/runs/E6_seed42/run_manifest.json").read_text())
    assert first_manifest["started_at_utc"] == second_manifest["started_at_utc"], "completed run must not be retrained"
    report["scenarios"]["2_resume"] = {"status": "passed", "skipped_runs": 12, "seconds": round(ns2["_elapsed_seconds"], 1)}

    # 3. full mode, two seeds, two epochs
    full_root = WORK / "outputs" / "full" / "SACR_BN"
    full = dict(RUN_MODE="full", SEEDS=[42, 52], EPOCHS=2, EARLY_STOPPING_PATIENCE=1, BATCH_SIZE=16, BOOTSTRAP_ITERATIONS=300,
                IG_N_STEPS=16, IG_EXAMPLES_PER_LABEL=2, SEARCH_SPACE={"encoder_learning_rate": [3e-5], "loss_type": ["weighted_bce", "bce"]})
    ns3 = T.run_notebook(T.test_overrides(full_root, models, **full), WORK / "log_3_full.txt")
    summary3 = ns3["FINAL_SUMMARY"]
    assert ns3["RESULTS_DIR"] == full_root.resolve()
    assert summary3["completed_entries"] == summary3["planned_entries"] == 28 and "FAIL" not in summary3["checklist"], summary3
    table = ns3["TABLE1"]
    assert table["Macro-F1"].str.contains("±").all(), table
    boot = ns3["BOOTSTRAP_RESULTS"].set_index("comparison")
    assert (boot["status"] == "ok").all()
    same = float(boot.loc["A6 - A0"]["observed_mean_difference"])
    identical = ns3["paired_cluster_bootstrap"]("E6", "A6")
    assert identical["observed_mean_difference"] == 0 and identical["ci_low"] == 0 and identical["ci_high"] == 0, identical
    assert all(boot["ci_low"] <= boot["observed_mean_difference"] + 1e-12) and all(boot["observed_mean_difference"] <= boot["ci_high"] + 1e-12)
    histories = [pd.read_csv(p) for p in (full_root / "logs" / "runs").glob("*/history.csv")]
    assert all(1 <= len(h) <= 2 for h in histories)
    assert len(ns3["SEED_SUMMARY"]) and (ns3["SEED_SUMMARY"]["seeds_completed"] == 2).all()
    report["scenarios"]["3_full_two_seeds"] = {"status": "passed", "seconds": round(ns3["_elapsed_seconds"], 1),
                                               "entries": summary3["completed_entries"], "checklist": summary3["checklist"],
                                               "bootstrap_comparisons": int(len(boot)), "a6_minus_a0_observed": same,
                                               "identical_run_ci": [identical["ci_low"], identical["ci_high"]]}

    # 4. changed hyperparameter -> refuse to overwrite completed results
    message = expect_failure(T.test_overrides(full_root, models, **{**full, "DROPOUT": 0.2, "EXPERIMENTS_TO_RUN": ["E1"]}),
                             WORK / "log_4_mismatch.txt", 18, "different configuration")
    report["scenarios"]["4_config_mismatch_protection"] = {"status": "passed", "error": message}

    # 5. unknown annotation value -> explicit rejection
    corrupted = WORK / "corrupted" / "bengali_meme_dataset.csv"
    corrupted.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(T.DATASET, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    frame.loc[10, "violent"] = "Maybe"
    frame.to_csv(corrupted, index=False, encoding="utf-8")
    message = expect_failure(T.test_overrides(WORK / "outputs" / "corrupted" / "SACR_BN", models, RUN_MODE="smoke", DATASET_PATH=str(corrupted)),
                             WORK / "log_5_corrupted.txt", 5, "Unknown annotation values")
    report["scenarios"]["5_unknown_label_rejected"] = {"status": "passed", "error": message}

    # 6. partial schedule: only E1 completed -> every analysis section still runs and reports "incomplete"
    ns6 = T.run_notebook(T.test_overrides(WORK / "outputs" / "partial" / "SACR_BN", models, RUN_MODE="smoke", EXPERIMENTS_TO_RUN=["E1"]),
                         WORK / "log_6_partial.txt")
    summary6 = ns6["FINAL_SUMMARY"]
    assert summary6["completed_entries"] == 1 and "FAIL" not in summary6["checklist"] and summary6["checklist"].get("INCOMPLETE", 0) >= 2, summary6
    assert (ns6["TABLE3"]["Macro-F1"] == "incomplete").all() and ns6["TABLE1"].set_index("ID").loc["E1", "Macro-F1"] != "incomplete"
    assert not ns6["EXPLANATIONS"], "explainability must be skipped without an E6 checkpoint"
    report["scenarios"]["6_partial_schedule"] = {"status": "passed", "checklist": summary6["checklist"], "seconds": round(ns6["_elapsed_seconds"], 1)}

    # 7. search switched off: defaults are used, S1 still takes the other BCE variant
    ns7 = T.run_notebook(T.test_overrides(WORK / "outputs" / "nosearch" / "SACR_BN", models, RUN_MODE="smoke", RUN_HYPERPARAMETER_SEARCH=False,
                                          EXPERIMENTS_TO_RUN=["E6", "S1"]), WORK / "log_7_nosearch.txt")
    summary7 = ns7["FINAL_SUMMARY"]
    assert summary7["completed_entries"] >= 2 and "FAIL" not in summary7["checklist"], summary7
    assert not ns7["load_selections"]() and "[search]" not in (WORK / "log_7_nosearch.txt").read_text()
    hp7 = {m["experiment"]: m["hyperparameters"] for m in ns7["RUN_MANIFESTS"].values()}
    assert hp7["E6"]["loss_type"] == ns7["LOSS_TYPE"] and hp7["S1"]["loss_type"] == ns7["alternative_loss"](ns7["LOSS_TYPE"])
    report["scenarios"]["7_search_disabled"] = {"status": "passed", "seconds": round(ns7["_elapsed_seconds"], 1)}

    report.update({"status": "passed", "total_seconds": round(time.perf_counter() - started, 1),
                   "environment": {k: ns["ENVIRONMENT_INFO"]["packages"].get(k) for k in
                                   ("torch", "transformers", "pandas", "numpy", "scikit-learn", "matplotlib", "captum")}
                   | {"python": ns["ENVIRONMENT_INFO"]["python"].split()[0], "device": ns["ENVIRONMENT_INFO"]["device"]}})
    tag = f"py{sys.version_info.major}{sys.version_info.minor}_transformers{report['environment']['transformers']}"
    (BUILD / "sacr_bn" / "test_reports").mkdir(exist_ok=True)
    (BUILD / "sacr_bn" / "test_reports" / f"integration_test_report__{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
