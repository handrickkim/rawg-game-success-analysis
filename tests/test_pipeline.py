"""Tests with MOCKED HTTP and SYNTHETIC data. Nothing here is a real RAWG result or a
game-success prediction performance; it only verifies that the code behaves as designed."""
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import collect_rawg as C  # noqa: E402
import compare_models as M  # noqa: E402
import preprocess as P  # noqa: E402


class FakeResp(io.BytesIO):
    status = 200
    def __enter__(self): return self
    def __exit__(self, *a): return False


def synth(n=200, seed=0, signal=False):
    rng = np.random.default_rng(seed)
    n_genres = rng.integers(1, 5, n)
    count = rng.integers(5, 60, n)
    added = rng.gamma(2, 400, n)  # independent of novelty/structure unless signal=True
    if signal:
        added = added + 3000 * (np.log1p(n_genres) / count)
    return pd.DataFrame({"genre_combo": [f"g{i}" for i in range(n)], "count": count,
                         "n_genres": n_genres, "avg_added": added})


class TestCollect(unittest.TestCase):
    def test_collect_with_mock_and_dedup_and_no_key_leak(self):
        calls = []
        def opener(url, timeout=0):
            calls.append(url)
            page = int(url.split("page=")[1].split("&")[0])
            res = [{"id": 1, "name": "a", "genres": [{"name": "Action"}]},
                   {"id": 10 + page, "name": "b", "genres": []}]
            return FakeResp(json.dumps({"results": res}).encode())
        with tempfile.TemporaryDirectory() as t:
            out = os.path.join(t, "r.jsonl")
            n = C.collect(out, pages=3, key="TESTKEY", opener=opener, delay=0)
            self.assertEqual(n, 4)  # id 1 once + 3 distinct
            with open(out) as fh:
                self.assertNotIn("TESTKEY", fh.read())
        self.assertEqual(len(calls), 3)

    def test_failed_page_skipped(self):
        def opener(url, timeout=0): raise OSError("boom")
        self.assertIsNone(C.fetch_page(1, "K", opener))

    def test_requires_env_key(self):
        os.environ.pop("RAWG_API_KEY", None)
        with self.assertRaises(SystemExit):
            C.collect("/tmp/x.jsonl", pages=1)


class TestPreprocess(unittest.TestCase):
    def test_aggregation_and_min_count(self):
        recs = []
        for i in range(6):
            recs.append({"genres": [{"name": "RPG"}, {"name": "Action"}], "added": 100 * i, "rating": 4,
                         "playtime": 5, "ratings_count": 10})
        for i in range(4):
            recs.append({"genres": [{"name": "Puzzle"}], "added": 1, "rating": 3, "playtime": 1, "ratings_count": 1})
        recs.append({"genres": [], "added": 1})
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "r.jsonl")
            with open(p, "w") as fh:
                fh.write("\n".join(json.dumps(r) for r in recs))
            df = P.combos(p)
        self.assertEqual(list(df["genre_combo"]), ["Action+RPG"])  # sorted names, Puzzle (4) dropped
        self.assertEqual(int(df.loc[0, "count"]), 6)
        self.assertEqual(int(df.loc[0, "n_genres"]), 2)
        self.assertAlmostEqual(df.loc[0, "avg_added"], 250)


class TestLeakageDesign(unittest.TestCase):
    def test_threshold_uses_train_only(self):
        d = M.prepare(synth())
        train, test, thr = M.split_and_label(d)
        self.assertAlmostEqual(thr, train["avg_added"].mean())
        self.assertNotAlmostEqual(thr, d["avg_added"].mean())

    def test_same_test_rows_for_all_models_and_deterministic(self):
        r1, _ = M.run(synth()); r2, _ = M.run(synth())
        pd.testing.assert_frame_equal(r1, r2)
        self.assertEqual(list(r1["model"]), list(M.FEATURES))
        self.assertEqual(r1["model"].iloc[0], "majority_baseline")

    def test_leaky_control_detects_leakage_on_pure_noise(self):
        # added is independent of novelty/structure here: only the leaky model can score high
        r, _ = M.run(synth(n=400, signal=False))
        auc = dict(zip(r["model"], r["roc_auc"]))
        self.assertGreater(auc["leaky_control"], 0.95)
        self.assertLess(auc["novelty_only"], 0.75)
        self.assertLess(auc["genre_structure"], 0.75)

    def test_majority_baseline_has_chance_auc_and_matches_prevalence(self):
        r, _ = M.run(synth(n=400))
        b = r[r.model == "majority_baseline"].iloc[0]
        self.assertAlmostEqual(b.roc_auc, 0.5)
        train, test, _ = M.split_and_label(M.prepare(synth(n=400)))
        maj = int(train["success"].mean() >= 0.5)
        self.assertAlmostEqual(b.accuracy, float((test["success"] == maj).mean()))
        if maj == 0:
            self.assertEqual((b.precision, b.recall, b.f1), (0, 0, 0))

    def test_bad_inputs_rejected(self):
        with self.assertRaises(ValueError):
            M.prepare(synth().drop(columns=["avg_added"]))
        with self.assertRaises(ValueError):
            M.prepare(synth(n=10))
        dup = synth(); dup.loc[1, "genre_combo"] = dup.loc[0, "genre_combo"]
        with self.assertRaises(ValueError):
            M.prepare(dup)


class TestCrossValidation(unittest.TestCase):
    def test_thresholds_use_fold_training_rows_only(self):
        d = M.prepare(synth(n=200))
        per, summ, cms = M.cv_run(d, folds=5)
        from sklearn.model_selection import KFold
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=42).split(d)):
            expect = d.iloc[tr]["avg_added"].mean()
            got = per[(per.fold == k)]["threshold"].unique()
            self.assertEqual(len(got), 1)
            self.assertAlmostEqual(got[0], expect)
            self.assertNotAlmostEqual(got[0], d["avg_added"].mean())

    def test_confusion_matrices_cover_every_row_once(self):
        d = M.prepare(synth(n=200))
        _, _, cms = M.cv_run(d)
        for m, c in cms.items():
            self.assertEqual(int(c.sum()), len(d), m)

    def test_cv_ranks_leaky_control_above_baseline_on_noise_and_honest_models_near_baseline(self):
        _, summ, _ = M.cv_run(synth(n=400))
        auc = dict(zip(summ["model"], summ["roc_auc_mean"]))
        self.assertGreater(auc["leaky_control"], 0.95)
        self.assertAlmostEqual(auc["majority_baseline"], 0.5)
        self.assertLess(auc["novelty_only"], 0.75)

    def test_outputs_written(self):
        with tempfile.TemporaryDirectory() as t:
            csv = os.path.join(t, "g.csv"); synth(n=120).to_csv(csv, index=False)
            M.main(csv, os.path.join(t, "out"))
            for f in ("comparison_results.csv", "cv_results.csv", "cv_summary.csv", "confusion_matrices.csv",
                      "comparison_plot.png", "confusion_matrices.png"):
                self.assertTrue(os.path.getsize(os.path.join(t, "out", f)) > 0, f)

    def test_single_class_fold_rejected(self):
        d = synth(n=40); d["avg_added"] = 100.0  # constant -> every label is 'success'
        with self.assertRaises(ValueError):
            M.cv_run(d)


if __name__ == "__main__":
    unittest.main()
