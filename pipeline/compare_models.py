"""Leaky vs leak-free comparison (NEW; Python port of compare_models.R).

Usage: python3 pipeline/compare_models.py genre_combinations.csv [out_dir]
  writes comparison_results.csv (single split), cv_results.csv / cv_summary.csv (K-fold), confusion_matrices.csv,
  and comparison_plot.png / confusion_matrices.png
Same protocol as the R script: one row per combination (count>=5), 80/20 split with fixed
seed, success threshold = mean(avg_added) of the TRAIN rows only, identical test rows for
every model. 'leaky_control' includes avg_added (the target's own source) as a positive control.
Results from the synthetic test data are NOT game-success performance.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split

REQUIRED = ["genre_combo", "count", "n_genres", "avg_added"]
FEATURES = {
    "majority_baseline": [],  # DummyClassifier(most_frequent); ignores features
    "leaky_control": ["novelty_score", "avg_added"],
    "novelty_only": ["novelty_score"],
    "genre_structure": ["novelty_score", "n_genres", "count"],
}


def make_model(name, seed=42):
    if name == "majority_baseline":
        return DummyClassifier(strategy="most_frequent")
    return RandomForestClassifier(n_estimators=500, random_state=seed)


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


def fit_predict(name, train, test, seed=42):
    cols = FEATURES[name] or ["novelty_score"]  # baseline ignores features; any column works
    m = make_model(name, seed).fit(train[cols], train["success"])
    proba = m.predict_proba(test[cols])
    p = proba[:, list(m.classes_).index(1)] if 1 in m.classes_ else np.zeros(len(test))
    return p, (p >= 0.5).astype(int)


def score(y, pred, p):
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p))


def run(d, seed=42):
    """Single 80/20 split (same protocol as compare_models.R) + majority baseline."""
    train, test, thr = split_and_label(prepare(d), seed)
    rows = []
    for name in FEATURES:
        p, pred = fit_predict(name, train, test, seed)
        rows.append(dict(model=name, **score(test["success"], pred, p)))
    return pd.DataFrame(rows), thr


def cv_run(d, folds=5, seed=42):
    """K-fold CV in which the success threshold is computed from each fold's TRAINING rows only.

    Returns (per_fold table, summary mean/sd per model, pooled confusion matrices {model: 2x2}).
    Labels are therefore defined per fold; they are never derived from held-out rows.
    """
    d = prepare(d)
    per, cms = [], {m: np.zeros((2, 2), dtype=int) for m in FEATURES}
    for k, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(d)):
        train, test = d.iloc[tr].copy(), d.iloc[te].copy()
        thr = train["avg_added"].mean()
        train["success"] = (train["avg_added"] >= thr).astype(int)
        test["success"] = (test["avg_added"] >= thr).astype(int)
        if train["success"].nunique() < 2 or test["success"].nunique() < 2:
            raise ValueError(f"fold {k} has a single class; use more rows")
        for name in FEATURES:
            p, pred = fit_predict(name, train, test, seed)
            per.append(dict(fold=k, model=name, threshold=thr, **score(test["success"], pred, p)))
            cms[name] += confusion_matrix(test["success"], pred, labels=[0, 1])
    per = pd.DataFrame(per)
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    summ = per.groupby("model", sort=False)[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return per, summ.reset_index(), cms


def plots(summ, cms, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path
    out = Path(out_dir)
    names = list(summ["model"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for a, m in zip(ax, ("f1", "roc_auc")):
        a.bar(names, summ[f"{m}_mean"], yerr=summ[f"{m}_std"].fillna(0), color="#4c78a8", capsize=3)
        a.set(title=f"{m} (K-fold mean ± sd)", ylim=(0, 1.05))
        a.tick_params(axis="x", rotation=25)
    fig.text(0.5, 0.01, "NOTE: figure shows whatever data were supplied; with synthetic data it is NOT game-success performance",
             ha="center", fontsize=7, color="firebrick")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "comparison_plot.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.4))
    for a, m in zip(np.atleast_1d(ax), names):
        a.imshow(cms[m], cmap="Blues")
        for (i, j), v in np.ndenumerate(cms[m]):
            a.text(j, i, str(v), ha="center", va="center", color="white" if v > cms[m].max() / 2 else "black")
        a.set(title=m, xticks=[0, 1], yticks=[0, 1], xticklabels=["pred fail", "pred succ"], yticklabels=["fail", "succ"])
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=130); plt.close(fig)


def main(csv, out_dir="."):
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(csv)
    res, _ = run(d)
    per, summ, cms = cv_run(d)
    res.to_csv(out / "comparison_results.csv", index=False)
    per.to_csv(out / "cv_results.csv", index=False)
    summ.to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame([dict(model=m, tn=c[0, 0], fp=c[0, 1], fn=c[1, 0], tp=c[1, 1]) for m, c in cms.items()]).to_csv(out / "confusion_matrices.csv", index=False)
    plots(summ, cms, out)
    print(res.to_string(index=False)); print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ".")
