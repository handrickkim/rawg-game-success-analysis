# RAWG Game Genre Success Analysis

Undergraduate team exploratory data analysis project.

## Objective
Explore relationships between game genre combinations, novelty and popularity using RAWG API data.

## Methods (original coursework, R)
- API collection configured for 500 pages of 40 records (approximately 20,000 requested records).
- Clean missing and extreme values; aggregate user ratings, playtime and added counts by genre combination.
- Define novelty as log(1 + number of genres) / combination frequency, retaining combinations with at least five records.
- Explore associations, K-means clustering and Random Forest classification.

## My contributions and follow-up improvements
- Original coursework: API data collection, preprocessing and correlation analysis.
- AI-assisted portfolio follow-up: Identified target leakage in the original Random Forest classifier and redesigned the evaluation pipeline using training-only thresholds, leakage-controlled feature sets, majority baselines, and five-fold cross-validation. Verified the revised pipeline using synthetic-data and mocked API tests.
- The reconstructed Python workflow includes collection, aggregation, model comparison and visualization. Fourteen automated tests (synthetic data and mocked HTTP) pass; real-data predictive performance remains unmeasured.

## Limitations
The original exploratory classifier includes variables used to define its target, which creates target leakage. Its performance must not be presented as independent predictive accuracy. Example association-rule transactions are illustrative, not evidence from the full dataset. No independently validated forecast is claimed.

## Stack
- **Original study (`analysis_original.R`, `compare_models.R`):** R with httr, jsonlite, dplyr, tidyr, purrr, stringr, forcats, ggplot2, corrplot, randomForest, caret, e1071, arules, arulesViz and text2vec, as loaded by `library()` across the two scripts. The original data preparation is implemented in R.
- **Reconstruction (`pipeline/`, `tests/`):** Python with NumPy, pandas and scikit-learn (`requirements.txt`), standard-library `urllib` for API calls and `unittest` for tests. These scripts were written after the original study.

## Target-leakage audit and data availability
- [Leakage audit and evaluation design](docs/leakage-audit.md) · [Comparison script](compare_models.R). The original script is preserved unchanged.
- The original RAWG data snapshot is not available, so the original results cannot be reproduced and none are reported.
- `compare_models.R` has not been executed: there is no data, and R was not available in the build environment.
- The Python reconstruction has not been run on real data either, because `api.rawg.io` was unreachable from the build environment.

## Re-run pipeline (new, reconstructed — not part of the original study)
Python scripts in `pipeline/` implement collection → aggregation → leaky-vs-leak-free comparison with the same protocol as `compare_models.R`:

```bash
RAWG_API_KEY=<your key> python3 pipeline/collect_rawg.py raw_games.jsonl 500   # key via env only
python3 pipeline/preprocess.py raw_games.jsonl genre_combinations.csv
python3 pipeline/compare_models.py genre_combinations.csv results/   # single split + 5-fold CV + baseline + plots
python3 -m unittest tests/test_pipeline.py                                      # mocked HTTP + synthetic data
```

**Comparison design:** models = `majority_baseline` (most-frequent class), `leaky_control` (includes `avg_added`, the label's source), `novelty_only`, `genre_structure`. Besides the single 80/20 split, `cv_run` does 5-fold CV in which the success threshold (mean `avg_added`) is computed from **each fold's training rows only**. Outputs: `comparison_results.csv`, `cv_results.csv`, `cv_summary.csv`, `confusion_matrices.csv` (pooled over folds), `comparison_plot.png`, `confusion_matrices.png`.

**Status:** no real comparison results exist (see data availability above). The 14 tests (all pass) use mocked HTTP and synthetic tables only; they verify code behaviour (fold-train-only thresholds, majority baseline = AUC 0.5, confusion matrices cover each row once, output files,  identical test rows, leaky control detects leakage on noise, key never written, bad inputs rejected). Synthetic outcomes are not game-success prediction performance. Original R scripts are unchanged and were not executed (R unavailable).

**Real-data model performance: not measured.** No RAWG data were available, so no result, graph or metric from real data is included; synthetic runs were only used to check that the code and plots work and are not committed.
