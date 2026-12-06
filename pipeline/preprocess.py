"""Raw RAWG JSONL -> genre_combinations.csv (NEW; mirrors the aggregation in analysis_original.R).

Columns: genre_combo,count,n_genres,avg_added,avg_rating,avg_playtime,avg_ratings_count
Rows with count < 5 are dropped; novelty_score is computed downstream.
"""
import json
import sys

import pandas as pd


def combos(path, min_count=5):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            names = sorted(x["name"] for x in (g.get("genres") or []) if x.get("name"))
            if names:
                rows.append({**{k: g.get(k) for k in ("rating", "added", "playtime", "ratings_count")},
                             "genre_combo": "+".join(names), "n_genres": len(names)})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no records with genres")
    out = (df.groupby("genre_combo")
             .agg(count=("genre_combo", "size"), n_genres=("n_genres", "first"),
                  avg_added=("added", "mean"), avg_rating=("rating", "mean"),
                  avg_playtime=("playtime", "mean"), avg_ratings_count=("ratings_count", "mean"))
             .reset_index())
    return out[out["count"] >= min_count].reset_index(drop=True)


if __name__ == "__main__":
    combos(sys.argv[1]).to_csv(sys.argv[2], index=False)
