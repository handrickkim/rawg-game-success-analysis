# RAWG Game Genre Success Analysis

Undergraduate team exploratory data analysis project.

## Objective
Explore relationships between game genre combinations, novelty and popularity using RAWG API data.

## Methods
- API collection configured for 500 pages of 40 records (approximately 20,000 requested records).
- Clean missing and extreme values; aggregate user ratings, playtime and added counts by genre combination.
- Define novelty as log(1 + number of genres) / combination frequency, retaining combinations with at least five records.
- Explore associations, K-means clustering and Random Forest classification.

## My contributions
API data collection, preprocessing and correlation analysis.

## Limitations
The original exploratory classifier includes variables used to define its target, which creates target leakage. Its performance must not be presented as independent predictive accuracy. Example association-rule transactions are illustrative, not evidence from the full dataset. No independently validated forecast is claimed.

## Stack
R, httr, jsonlite, dplyr, ggplot2, randomForest, arules; Python/pandas for preprocessing as documented in the CV.

## Follow-up: target leakage audit
[Leakage audit and evaluation design](docs/leakage-audit.md) · [Comparison script](compare_models.R). The original script is preserved. The new experiment is not yet executed because the original data snapshot is unavailable.

## Re-run pipeline (new, reconstructed — not part of the original study)
Python scripts in `pipeline/` implement collection → aggregation → leaky-vs-leak-free comparison with the same protocol as `compare_models.R`:

```bash
RAWG_API_KEY=<your key> python3 pipeline/collect_rawg.py raw_games.jsonl 500   # key via env only
python3 pipeline/preprocess.py raw_games.jsonl genre_combinations.csv
python3 pipeline/compare_models.py genre_combinations.csv comparison_results.csv
python3 -m unittest tests/test_pipeline.py                                      # mocked HTTP + synthetic data
```

**Status:** `api.rawg.io` was unreachable from the build environment, so no real data were collected and **no real comparison results exist**. The 8 tests use mocked HTTP and synthetic tables only; they verify code behaviour (train-only threshold, identical test rows, leaky control detects leakage on noise, key never written, bad inputs rejected). Synthetic outcomes are not game-success prediction performance. Original R scripts are unchanged and were not executed (R unavailable).
