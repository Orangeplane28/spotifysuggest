"""
test_recommender.py
-------------------
Unit tests for ``src.recommender``.

TODO: Add property-based tests (Hypothesis) for score normalisation.
TODO: Add integration test that runs the full Recommender.recommend() pipeline
      with real-shaped Parquet fixtures once the scoring is implemented.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.recommender import (
    Recommender,
    QueryContext,
    RecommendationResult,
    cosine_similarity_matrix,
    build_session_vector,
    lookup_temporal_vector,
)


class TestCosineSimilarityMatrix:
    """Tests for cosine_similarity_matrix()."""

    def test_identical_vectors_give_score_one(self) -> None:
        """Cosine similarity of a normalised vector with itself should be ~1.0."""
        vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        matrix = vec.reshape(1, -1)
        scores = cosine_similarity_matrix(vec, matrix)
        assert np.isclose(scores[0], 1.0)

    def test_orthogonal_vectors_give_score_zero(self) -> None:
        """Orthogonal normalised vectors should have cosine similarity ~0.0."""
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        candidate = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        scores = cosine_similarity_matrix(query, candidate.reshape(1, -1))
        assert np.isclose(scores[0], 0.0)

    def test_output_shape(self) -> None:
        """Output length should equal the number of candidate rows."""
        rng = np.random.default_rng(0)
        query = rng.standard_normal(16).astype(np.float32)
        matrix = rng.standard_normal((50, 16)).astype(np.float32)
        scores = cosine_similarity_matrix(query, matrix)
        assert scores.shape == (50,)


class TestBuildSessionVector:
    """Tests for build_session_vector()."""

    def test_returns_none_when_no_overlap(
        self, sample_embeddings: pd.DataFrame
    ) -> None:
        """Should return None when none of the session URIs have vectors."""
        vec_cols = [c for c in sample_embeddings.columns if c.startswith("emb_")]
        result = build_session_vector(
            ["spotify:track:zzz"],  # not in embeddings
            sample_embeddings,
            vec_cols,
        )
        assert result is None

    def test_returns_array_when_overlap_exists(
        self, sample_embeddings: pd.DataFrame
    ) -> None:
        """Should return a 1-D array when at least one session track has a vector."""
        vec_cols = [c for c in sample_embeddings.columns if c.startswith("emb_")]
        result = build_session_vector(
            ["spotify:track:aaa", "spotify:track:bbb"],
            sample_embeddings,
            vec_cols,
        )
        assert result is not None
        assert result.ndim == 1

    def test_result_is_l2_normalised(
        self, sample_embeddings: pd.DataFrame
    ) -> None:
        """Returned session vector should have unit L2 norm."""
        vec_cols = [c for c in sample_embeddings.columns if c.startswith("emb_")]
        result = build_session_vector(
            ["spotify:track:aaa"],
            sample_embeddings,
            vec_cols,
        )
        if result is not None:
            assert np.isclose(np.linalg.norm(result), 1.0, atol=1e-5)

    def test_respects_window_limit(
        self, sample_embeddings: pd.DataFrame
    ) -> None:
        """Only the last *window* tracks should be used."""
        # TODO: Verify that earlier tracks beyond the window are excluded.
        pytest.skip("TODO: implement once build_session_vector is real.")


class TestRecommenderInit:
    """Tests for Recommender construction."""

    def test_builds_candidate_index(
        self,
        sample_embeddings: pd.DataFrame,
    ) -> None:
        """Recommender should build a non-empty candidate matrix on init."""
        temporal_df = pd.DataFrame(columns=["hour_bin"])
        rec = Recommender(sample_embeddings, temporal_df)
        assert len(rec._candidate_uris) == len(sample_embeddings)

    def test_empty_song_vectors_does_not_crash(self) -> None:
        """Recommender should not crash when song_vectors_df is empty."""
        empty = pd.DataFrame(columns=["track_uri"])
        temporal_df = pd.DataFrame(columns=["hour_bin"])
        rec = Recommender(empty, temporal_df)
        assert rec._candidate_matrix.size == 0


class TestRecommenderRecommend:
    """Tests for Recommender.recommend()."""

    def test_returns_list(self, sample_embeddings: pd.DataFrame) -> None:
        """recommend() should always return a list."""
        temporal_df = pd.DataFrame(columns=["hour_bin"])
        rec = Recommender(sample_embeddings, temporal_df)
        result = rec.recommend(
            current_track_uri="spotify:track:aaa",
            top_k=3,
        )
        assert isinstance(result, list)

    def test_respects_top_k(self, sample_embeddings: pd.DataFrame) -> None:
        """recommend() should return at most top_k results."""
        # TODO: Activate once recommend() returns real results.
        pytest.skip("TODO: implement when recommend() is real.")

    def test_excludes_current_track(self, sample_embeddings: pd.DataFrame) -> None:
        """Current track should not appear in recommendations."""
        # TODO: Activate once recommend() is implemented.
        pytest.skip("TODO: implement when recommend() is real.")

    def test_scores_are_in_valid_range(self, sample_embeddings: pd.DataFrame) -> None:
        """All composite scores should be in [-1.0, 1.0]."""
        # TODO: Activate once scoring is implemented.
        pytest.skip("TODO: implement when scoring is real.")
