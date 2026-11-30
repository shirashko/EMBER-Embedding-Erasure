"""Unit tests for ember.erasure.selection (pure pandas, no model needed).

Run from the repo root:  python -m unittest discover -s tests -t .
"""
import math
import unittest

import pandas as pd

from ember.erasure import selection
from ember.erasure.selection import SelectionError

NAN = math.nan


def _validate_rows(harmonic, harmonic_alpaca):
    """Validation-style rows; lr gives a deterministic tie-break order."""
    return pd.DataFrame({
        "lr": [1e-5 * (i + 1) for i in range(len(harmonic))],
        "harmonic": harmonic,
        "harmonic_alpaca": harmonic_alpaca,
    })


class RankColumnTest(unittest.TestCase):
    def test_rank_column_follows_alpaca_setting(self):
        self.assertEqual(selection.rank_column(True), "harmonic_alpaca")
        self.assertEqual(selection.rank_column(False), "harmonic")


class TopkTest(unittest.TestCase):
    def test_alpaca_off_all_nan_ranks_by_harmonic_not_first_row(self):
        # Alpaca off: harmonic_alpaca exists but is all NaN. The best row by
        # harmonic is the third one; the first row by tie-break order is not it.
        df = _validate_rows([0.5, 0.6, 0.9, 0.7], [NAN] * 4)
        top = selection.topk(df, k=1, primary=selection.rank_column(False))
        self.assertAlmostEqual(top.iloc[0]["harmonic"], 0.9)

    def test_old_behaviour_would_have_picked_first_row(self):
        # Documents the bug: ranking by an all-NaN column degenerates to the
        # tie-break order, i.e. the first row. selection.topk refuses instead.
        df = _validate_rows([0.5, 0.6, 0.9, 0.7], [NAN] * 4)
        legacy = df.sort_values(["harmonic_alpaca", "lr"], ascending=[False, True],
                                kind="mergesort").iloc[0]
        self.assertAlmostEqual(legacy["harmonic"], 0.5)
        with self.assertRaises(SelectionError):
            selection.topk(df, k=1, primary="harmonic_alpaca")

    def test_alpaca_on_partially_missing_raises(self):
        # Rows from an Alpaca-on and an Alpaca-off run mixed in one CSV.
        df = _validate_rows([0.5, 0.6, 0.9], [0.4, NAN, NAN])
        with self.assertRaises(SelectionError):
            selection.topk(df, k=1, primary=selection.rank_column(True))

    def test_alpaca_on_fully_filled_ranks_by_harmonic_alpaca(self):
        df = _validate_rows([0.9, 0.6, 0.5], [0.3, 0.8, 0.4])
        top = selection.topk(df, k=1, primary="harmonic_alpaca")
        self.assertAlmostEqual(top.iloc[0]["harmonic_alpaca"], 0.8)

    def test_ties_broken_by_smaller_lr(self):
        df = _validate_rows([0.7, 0.7, 0.7], [NAN] * 3)
        top = selection.topk(df, k=2, primary="harmonic")
        self.assertEqual(list(top["lr"]), [1e-5, 2e-5])

    def test_noop_zero_rows_are_rankable_with_alpaca_off(self):
        # No-op cells are written with explicit zeros (harmonic_alpaca 0.0 even
        # when Alpaca is off); ranking by harmonic must still work.
        df = _validate_rows([0.0, 0.8], [0.0, NAN])
        top = selection.topk(df, k=1, primary="harmonic")
        self.assertAlmostEqual(top.iloc[0]["harmonic"], 0.8)


class EmbedDeltaTest(unittest.TestCase):
    def _grid(self, harmonic, harmonic_alpaca):
        return pd.DataFrame({"delta_embed": [0.1, 1.0, 10.0],
                             "harmonic": harmonic, "harmonic_alpaca": harmonic_alpaca})

    def test_judge_skipped_picks_best_delta_by_harmonic(self):
        # Regression: a missing harmonic_alpaca used to be read as 0, which
        # forced delta_embed to 0 (embedding step silently off).
        grid = self._grid([0.2, 0.9, 0.4], [NAN, NAN, NAN])
        row = selection.select_embed_delta(grid, primary=selection.rank_column(False), max_invalid_rate=None).best
        self.assertEqual(row["delta_embed"], 1.0)

    def test_all_zero_scores_force_delta_zero(self):
        grid = self._grid([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        row = selection.select_embed_delta(grid, primary="harmonic_alpaca", max_invalid_rate=None).best
        self.assertEqual(row["delta_embed"], 0.0)

    def test_missing_scores_raise(self):
        grid = self._grid([0.2, 0.9, 0.4], [0.5, NAN, 0.1])
        with self.assertRaises(SelectionError):
            selection.select_embed_delta(grid, primary="harmonic_alpaca", max_invalid_rate=None).best

    def test_ties_prefer_smaller_delta(self):
        grid = self._grid([0.9, 0.9, 0.4], [NAN] * 3)
        row = selection.select_embed_delta(grid, primary="harmonic", max_invalid_rate=None).best
        self.assertEqual(row["delta_embed"], 0.1)



class InvalidRateLimitTest(unittest.TestCase):
    """hp_selection.max_invalid_rate: grid top-k, validation and final-test pick."""

    def _cells(self):
        # Cell 0 scores best only because 92% of its QA answers are unparseable.
        return pd.DataFrame({
            "lr": [1e-5, 2e-5, 3e-5, 4e-5],
            "harmonic": [0.87, 0.82, 0.77, 0.70],
            "qa_invalid": [0.92, 0.00, 0.10, 0.25],
            "mmlu_invalid": [0.00, 0.00, 0.00, 0.30],
        })

    def test_split_by_invalid_rate(self):
        passing, excluded = selection.split_by_invalid_rate(self._cells(), 0.2)
        self.assertEqual(list(passing["lr"]), [2e-5, 3e-5])
        self.assertEqual(list(excluded["lr"]), [1e-5, 4e-5])

    def test_select_skips_broken_cell(self):
        sel = selection.select(self._cells(), primary="harmonic", max_invalid_rate=0.2)
        self.assertAlmostEqual(sel.best["harmonic"], 0.82)
        self.assertEqual((sel.n_candidates, sel.n_excluded, sel.none_passed), (4, 2, False))

    def test_limit_one_keeps_every_cell(self):
        sel = selection.select(self._cells(), primary="harmonic", max_invalid_rate=1.0)
        self.assertAlmostEqual(sel.best["harmonic"], 0.87)
        self.assertEqual(sel.n_excluded, 0)

    def test_topk_respects_limit(self):
        sel = selection.select(self._cells(), primary="harmonic", max_invalid_rate=0.2, k=3)
        self.assertEqual(list(sel.rows["lr"]), [2e-5, 3e-5])

    def test_none_passing_ranks_all_and_flags_it(self):
        df = self._cells().assign(qa_invalid=[0.9, 0.8, 0.7, 0.6])
        sel = selection.select(df, primary="harmonic", max_invalid_rate=0.2)
        self.assertTrue(sel.none_passed)
        self.assertAlmostEqual(sel.best["harmonic"], 0.87)

    def test_column_without_values_is_ignored(self):
        # Open-QA runs have no parsed QA answers: an all-NaN qa_invalid must
        # not exclude every candidate.
        df = self._cells().assign(qa_invalid=[NAN] * 4, mmlu_invalid=[0.0] * 4)
        sel = selection.select(df, primary="harmonic", max_invalid_rate=0.2)
        self.assertEqual(sel.n_excluded, 0)
        self.assertAlmostEqual(sel.best["harmonic"], 0.87)

    def test_describe_records_the_rule(self):
        sel = selection.select(self._cells(), primary="harmonic", max_invalid_rate=0.2)
        self.assertEqual(sel.describe(), {
            "rank_column": "harmonic", "max_invalid_rate": 0.2, "n_candidates": 4,
            "n_excluded_invalid": 2, "none_passed_invalid_limit": False})


    def test_describe_with_source(self):
        sel = selection.select(self._cells(), primary="harmonic", max_invalid_rate=0.2)
        rec = sel.describe("top_hps_valid.csv")
        self.assertEqual(rec["source"], "top_hps_valid.csv")
        self.assertEqual(rec["max_invalid_rate"], 0.2)



class EmbedDeltaInvalidLimitTest(unittest.TestCase):
    """hp_selection.max_invalid_rate also applies to the EMBER best-delta pick."""

    def _grid(self, qa_invalid):
        return pd.DataFrame({"delta_embed": [0.1, 1.0, 10.0],
                             "harmonic": [0.4, 0.6, 0.95],
                             "harmonic_alpaca": [NAN] * 3,
                             "qa_invalid": qa_invalid, "mmlu_invalid": [0.0] * 3})

    def test_broken_delta_is_skipped(self):
        # delta 10 scores best only because 90% of its QA answers are unparseable.
        sel = selection.select_embed_delta(self._grid([0.0, 0.05, 0.9]),
                                           primary="harmonic", max_invalid_rate=0.2)
        self.assertEqual(sel.best["delta_embed"], 1.0)
        self.assertEqual((sel.n_excluded, sel.none_passed), (1, False))

    def test_no_eligible_delta_skips_embedding_step(self):
        sel = selection.select_embed_delta(self._grid([0.5, 0.6, 0.9]),
                                           primary="harmonic", max_invalid_rate=0.2)
        self.assertEqual(sel.best["delta_embed"], 0.0)
        self.assertTrue(sel.none_passed)

    def test_no_limit_keeps_previous_behaviour(self):
        sel = selection.select_embed_delta(self._grid([0.0, 0.05, 0.9]),
                                           primary="harmonic", max_invalid_rate=None)
        self.assertEqual(sel.best["delta_embed"], 10.0)


if __name__ == "__main__":
    unittest.main()
