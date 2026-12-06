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
