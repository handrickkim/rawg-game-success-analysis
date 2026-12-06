# Leakage audit and follow-up experiment
The historical script contains two direct target leakage cases:
1. The composite success label is defined by rating, playtime and added thresholds, then those same variables are used as inputs.
2. The added-based label is defined by mean added, and avg_added is included in the classifier. The historical threshold also uses the full dataset.

The new compare_models.R uses one row per genre combination with count >= 5. It fixes the split seed, computes the success threshold from training only, and compares a deliberately leaky positive control with novelty-only and genre-structure Random Forest models on identical test rows. The historical composite label is a separate task and is not benchmarked by this script.

Run: Rscript compare_models.R genre_combinations.csv
Required R package: randomForest.
Required CSV columns: genre_combo,count,n_genres,avg_added.
The source aggregation in analysis_original.R can produce this table if the original snapshot is available. Do not export API credentials or raw restricted data.

No actual dataset or results are currently available for this follow-up. It has not been run. Snapshot frequencies are retrospective and may encode market maturity. A prospective prediction study requires release-time features, historical snapshot cutoffs, and temporal validation.

## Update: re-run tooling and code verification
`pipeline/` adds a Python collection script, aggregation and a port of `compare_models.R`. Tests (`tests/test_pipeline.py`, mocked HTTP, synthetic data) confirm: threshold from training rows only; identical test rows and deterministic output; on synthetic data where `avg_added` is independent of the other features, the leaky control reaches ROC-AUC > 0.95 while novelty-only and genre-structure stay < 0.75 — demonstrating the leakage mechanism, not any property of RAWG data. Real-data results remain unavailable (API unreachable here, no key supplied).

## Update: baseline and fold-wise thresholds
`pipeline/compare_models.py` now adds a majority-class baseline and a K-fold CV whose success threshold is recomputed from each fold's training rows only (the single-split script already used train-only thresholds). On synthetic data with no signal, the leaky control reaches ROC-AUC ≈ 1 while honest models stay near the baseline's 0.5 — this demonstrates the leakage mechanism only. Real-data performance is not measured.
