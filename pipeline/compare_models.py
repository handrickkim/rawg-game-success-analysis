"""Leaky vs leak-free comparison (NEW; Python port of compare_models.R).

Usage: python3 pipeline/compare_models.py genre_combinations.csv [results.csv]
Same protocol as the R script: one row per combination (count>=5), 80/20 split with fixed
seed, success threshold = mean(avg_added) of the TRAIN rows only, identical test rows for
every model. 'leaky_control' includes avg_added (the target's own source) as a positive control.
Results from the synthetic test data are NOT game-success performance.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

REQUIRED = ["genre_combo", "count", "n_genres", "avg_added"]
FEATURES = {
    "leaky_control": ["novelty_score", "avg_added"],
    "novelty_only": ["novelty_score"],
    "genre_structure": ["novelty_score", "n_genres", "count"],
}


def prepare(d):
    if not set(REQUIRED) <= set(d.columns) or d["genre_combo"].duplicated().any():
        raise ValueError("bad input table")
    d = d.dropna(subset=REQUIRED)
    d = d[d["count"] >= 5].copy()
    if len(d) < 20 or (d["n_genres"] < 1).any() or (d["avg_added"] < 0).any():
        raise ValueError("need >=20 valid rows")
    d["novelty_score"] = np.log1p(d["n_genres"]) / d["count"]
    return d


def split_and_label(d, seed=42):
    train, test = train_test_split(d, train_size=0.8, random_state=seed)
    thr = train["avg_added"].mean()  # train only
    train = train.assign(success=(train["avg_added"] >= thr).astype(int))
    test = test.assign(success=(test["avg_added"] >= thr).astype(int))
    if train["success"].nunique() < 2 or test["success"].nunique() < 2:
        raise ValueError("a split has a single class")
    return train, test, thr


def run(d, seed=42):
    train, test, thr = split_and_label(prepare(d), seed)
    rows = []
    for name, cols in FEATURES.items():
        m = RandomForestClassifier(n_estimators=500, random_state=seed).fit(train[cols], train["success"])
        p = m.predict_proba(test[cols])[:, 1]
        pred = (p >= 0.5).astype(int)
        y = test["success"]
        rows.append(dict(model=name, accuracy=accuracy_score(y, pred),
                         precision=precision_score(y, pred, zero_division=0),
                         recall=recall_score(y, pred), f1=f1_score(y, pred),
                         roc_auc=roc_auc_score(y, p)))
    return pd.DataFrame(rows), thr


if __name__ == "__main__":
    res, _ = run(pd.read_csv(sys.argv[1]))
    print(res.to_string(index=False))
    res.to_csv(sys.argv[2] if len(sys.argv) > 2 else "comparison_results.csv", index=False)
