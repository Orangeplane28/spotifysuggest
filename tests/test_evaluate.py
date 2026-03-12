"""
test_evaluate.py
----------------
Unit tests for ``src.evaluate``.

Metric functions (recall_at_k, reciprocal_rank, ndcg_at_k) are pure
functions and can be tested exhaustively with known examples.

TODO: Add fuzz/property-based tests for metric functions using Hypothesis.
TODO: Add integration test for the full evaluate() pipeline with a tiny
      synthetic dataset.
"""

from __future__ import annotations

import math

import pytest

from src.evaluate import (
    recall_at_k,
    reciprocal_rank,
    ndcg_at_k,
    aggregate_metrics,
    chronological_train_test_split,
)


# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------

class TestRecallAtK:
    """Tests for recall_at_k()."""

    def test_returns_one_when_ground_truth_at_position_one(self) -> None:
        ranked = ["a", "b", "c", "d"]
        assert recall_at_k(ranked, "a", k=1) == 1.0

    def test_returns_one_when_ground_truth_within_k(self) -> None:
        ranked = ["a", "b", "c", "d"]
        assert recall_at_k(ranked, "c", k=3) == 1.0

    def test_returns_zero_when_ground_truth_outside_k(self) -> None:
        ranked = ["a", "b", "c", "d"]
        assert recall_at_k(ranked, "d", k=3) == 0.0

    def test_returns_zero_when_ground_truth_not_in_list(self) -> None:
        ranked = ["a", "b", "c"]
        assert recall_at_k(ranked, "z", k=5) == 0.0

    def test_k_larger_than_list_length(self) -> None:
        """k > len(list) should behave as if k == len(list)."""
        ranked = ["a", "b"]
        assert recall_at_k(ranked, "b", k=100) == 1.0


# ---------------------------------------------------------------------------
# reciprocal_rank
# ---------------------------------------------------------------------------

class TestReciprocalRank:
    """Tests for reciprocal_rank()."""

    def test_rank_one(self) -> None:
        assert reciprocal_rank(["a", "b", "c"], "a") == pytest.approx(1.0)

    def test_rank_two(self) -> None:
        assert reciprocal_rank(["a", "b", "c"], "b") == pytest.approx(0.5)

    def test_rank_five(self) -> None:
        ranked = ["a", "b", "c", "d", "e"]
        assert reciprocal_rank(ranked, "e") == pytest.approx(0.2)

    def test_not_found_returns_zero(self) -> None:
        assert reciprocal_rank(["a", "b", "c"], "z") == pytest.approx(0.0)

    def test_empty_list_returns_zero(self) -> None:
        assert reciprocal_rank([], "a") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# ndcg_at_k
# ---------------------------------------------------------------------------

class TestNdcgAtK:
    """Tests for ndcg_at_k()."""

    def test_rank_one_returns_one(self) -> None:
        """Ground truth at rank 1 → NDCG = 1 / log2(2) = 1.0."""
        assert ndcg_at_k(["a", "b", "c"], "a", k=5) == pytest.approx(1.0)

    def test_rank_two_correct_value(self) -> None:
        """Ground truth at rank 2 → NDCG = 1 / log2(3) ≈ 0.631."""
        expected = 1.0 / math.log2(3)
        assert ndcg_at_k(["a", "b", "c"], "b", k=5) == pytest.approx(expected)

    def test_beyond_k_returns_zero(self) -> None:
        """Ground truth outside top-K should give NDCG = 0.0."""
        ranked = ["a", "b", "c", "d", "e"]
        assert ndcg_at_k(ranked, "e", k=3) == pytest.approx(0.0)

    def test_not_found_returns_zero(self) -> None:
        assert ndcg_at_k(["a", "b"], "z", k=10) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# aggregate_metrics
# ---------------------------------------------------------------------------

class TestAggregateMetrics:
    """Tests for aggregate_metrics()."""

    def test_empty_input_returns_empty_dict(self) -> None:
        result = aggregate_metrics([], k_values=[1, 5, 10])
        assert result == {}

    def test_mrr_correct_for_single_query(self) -> None:
        per_query = [{"rr": 0.5}]
        result = aggregate_metrics(per_query, k_values=[])
        assert result["mrr"] == pytest.approx(0.5)

    def test_recall_keys_present(self) -> None:
        per_query = [{"recall_at_10": 1.0, "ndcg_at_10": 0.5, "rr": 1.0}]
        result = aggregate_metrics(per_query, k_values=[10])
        assert "mean_recall_at_10" in result
        assert "mean_ndcg_at_10" in result

    def test_n_queries_field(self) -> None:
        per_query = [{"rr": 1.0}, {"rr": 0.5}]
        result = aggregate_metrics(per_query, k_values=[])
        assert result["n_queries"] == 2


# ---------------------------------------------------------------------------
# chronological_train_test_split
# ---------------------------------------------------------------------------

class TestChronologicalTrainTestSplit:
    """Tests for chronological_train_test_split()."""

    def test_returns_two_dataframes(self, sample_listening_events) -> None:
        """Should return a tuple of two DataFrames."""
        train, test = chronological_train_test_split(sample_listening_events)
        import pandas as pd
        assert isinstance(train, pd.DataFrame)
        assert isinstance(test, pd.DataFrame)

    def test_no_temporal_leakage(self, sample_listening_events) -> None:
        """All train events should occur before all test events."""
        # TODO: Implement once split is real (currently returns empty test).
        pytest.skip("TODO: implement when split is real.")

    def test_split_ratio_respected(self, sample_listening_events) -> None:
        """Row count ratio should approximate the configured split ratio."""
        # TODO: Implement once split is real.
        pytest.skip("TODO: implement when split is real.")
