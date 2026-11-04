# %% [markdown]
# ## 18. Standard baseline experiments E1–E3
#
# Masked-mean-pooling multi-label classifiers on mBERT (E1), multilingual DistilBERT (E2) and BanglaBERT (E3), each fine-tuned independently on the identical split. For each experiment the validation-only hyperparameter search runs first (same candidates for every baseline and SACR-BN model; the test partition is never used), the winner is frozen, and then the final runs for all seeds use it. This cell prints **validation** numbers only. Completed search and final runs from earlier sessions are verified and skipped. If the Kaggle session ends, re-attach the saved output (`RESUME_FROM`) and run all cells again: finished runs are reused and unfinished ones restart.

# %%
BASELINE_STATUS = run_experiments(["E1", "E2", "E3"])

# %% [markdown]
# ## 19. Full SACR-BN experiments E4–E6
#
# The same `SACRBNModel` definition (task-specific attention + sarcasm-aware gate + conditional label-relation attention + five heads + auxiliary category head) on each backbone; only the encoder, its tokenizer and (for BanglaBERT) the official normalizer change. Each SACR-BN model receives exactly the same validation-only search as its baseline. **E6 (BanglaBERT) is the primary proposed model**, but nothing in the code favours it: the ranking is whatever the held-out results show.

# %%
SACR_STATUS = run_experiments(["E4", "E5", "E6"])

# %% [markdown]
# ## 20. BanglaBERT architecture ablations A0–A6 and the loss-weighting study
#
# | ID | Task attention | Sarcasm gate | Label relations | Category task | What changes relative to the previous rung |
# |---|---|---|---|---|---|
# | A0 (= E3) | – (pooled) | – | – | – | standard multi-label head |
# | A1 | – (shared pooled vector) | – | – | ✓ | **objective**: + auxiliary category loss; five task heads on one shared representation |
# | A2 | ✓ | – | – | ✓ | **architecture**: + task-specific attention |
# | A3 | ✓ | ✓ | – | ✓ | **architecture**: + sarcasm gate (and its training-only preliminary-sarcasm supervision) |
# | A4 | ✓ | – | ✓ | ✓ | **architecture**: + label-relation attention, no gate |
# | A5 | ✓ | ✓ | ✓ | – | **objective**: complete model without the category loss |
# | A6 (= E6) | ✓ | ✓ | ✓ | ✓ | complete SACR-BN |
#
# A0 vs A1 and A5 vs A6 isolate the training objective; A1→A2→A3/A4→A6 isolate architecture components. A0 and A6 reuse the E3/E6 runs (identical fingerprints). A1–A5 use **E6's frozen validation-selected hyperparameters** (they are not re-tuned), so each ablation differs from the complete model only in the removed component. All ablations share the split, seeds, budget and selection rule; parameter counts are reported with the results. **S1** retrains the complete model with E6's settings but the *other* BCE variant (unweighted if E6 selected weighted BCE, and vice versa) to measure the effect of class weighting. Removing a component may *improve* results; the tables report whatever is observed.

# %%
ABLATION_STATUS = run_experiments(["A0", "A1", "A2", "A3", "A4", "A5", "A6"])
SUPPLEMENTARY_STATUS = run_experiments(["S1"])
