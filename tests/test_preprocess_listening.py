"""
test_preprocess_listening.py
----------------------------
Unit tests for ``src.preprocess_listening``.

TODO: Add tests for session boundary edge cases (single-event session,
      session spanning midnight, etc.).
TODO: Add tests for time-feature correctness (hour, day-of-week).
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.preprocess_listening import (
    remove_incomplete_rows,
    sort_by_time,
    assign_session_ids,
    assign_session_position,
    add_time_features,
    build_tracks_table,
)


class TestRemoveIncompleteRows:
    """Tests for remove_incomplete_rows()."""

    def test_drops_rows_with_missing_track_uri(self, sample_listening_events: pd.DataFrame) -> None:
        """Rows missing track_uri should be dropped."""
        df = sample_listening_events.copy()
        df.loc[0, "track_uri"] = None
        result = remove_incomplete_rows(df)
        assert len(result) == len(df) - 1

    def test_drops_rows_with_missing_played_at(self, sample_listening_events: pd.DataFrame) -> None:
        """Rows with NaT played_at should be dropped."""
        df = sample_listening_events.copy()
        df.loc[0, "played_at"] = pd.NaT
        result = remove_incomplete_rows(df)
        assert len(result) == len(df) - 1

    def test_retains_all_complete_rows(self, sample_listening_events: pd.DataFrame) -> None:
        """No rows should be dropped when the DataFrame is fully clean."""
        result = remove_incomplete_rows(sample_listening_events)
        assert len(result) == len(sample_listening_events)


class TestSortByTime:
    """Tests for sort_by_time()."""

    def test_output_is_sorted_ascending(self, sample_listening_events: pd.DataFrame) -> None:
        """Events should be sorted in ascending time order."""
        shuffled = sample_listening_events.sample(frac=1, random_state=0)
        result = sort_by_time(shuffled)
        timestamps = result["played_at"].tolist()
        assert timestamps == sorted(timestamps)

    def test_index_is_reset(self, sample_listening_events: pd.DataFrame) -> None:
        """Index should be a clean RangeIndex after sorting."""
        result = sort_by_time(sample_listening_events)
        assert list(result.index) == list(range(len(result)))


class TestAssignSessionIds:
    """Tests for assign_session_ids()."""

    def test_returns_session_id_column(self, sample_listening_events: pd.DataFrame) -> None:
        """Output DataFrame should contain a 'session_id' column."""
        result = assign_session_ids(sample_listening_events)
        assert "session_id" in result.columns

    def test_session_ids_are_non_negative(self, sample_listening_events: pd.DataFrame) -> None:
        """All session IDs should be non-negative integers."""
        result = assign_session_ids(sample_listening_events)
        assert (result["session_id"] >= 0).all()

    def test_large_gap_creates_new_session(self) -> None:
        """A gap larger than SESSION_GAP_MINUTES should produce a new session."""
        # TODO: Implement once assign_session_ids is no longer a placeholder.
        pytest.skip("TODO: implement when session assignment is real.")


class TestAddTimeFeatures:
    """Tests for add_time_features()."""

    def test_adds_hour_of_day_column(self, sample_listening_events: pd.DataFrame) -> None:
        """Output should contain an 'hour_of_day' column."""
        result = add_time_features(sample_listening_events)
        assert "hour_of_day" in result.columns

    def test_adds_day_of_week_column(self, sample_listening_events: pd.DataFrame) -> None:
        """Output should contain a 'day_of_week' column."""
        result = add_time_features(sample_listening_events)
        assert "day_of_week" in result.columns

    def test_hour_values_are_in_range(self, sample_listening_events: pd.DataFrame) -> None:
        """hour_of_day values should be in [0, 23] once implemented."""
        # TODO: Re-enable once add_time_features populates real values.
        pytest.skip("TODO: implement when add_time_features is real.")


class TestBuildTracksTable:
    """Tests for build_tracks_table()."""

    def test_returns_dataframe(self, sample_listening_events: pd.DataFrame) -> None:
        """build_tracks_table should always return a DataFrame."""
        result = build_tracks_table(sample_listening_events)
        assert isinstance(result, pd.DataFrame)

    def test_track_uri_column_present(self, sample_listening_events: pd.DataFrame) -> None:
        """Output DataFrame should have a 'track_uri' column."""
        result = build_tracks_table(sample_listening_events)
        assert "track_uri" in result.columns

    def test_unique_uris_only(self, sample_listening_events: pd.DataFrame) -> None:
        """Each track_uri should appear at most once in the tracks table."""
        # TODO: Implement once build_tracks_table is real.
        pytest.skip("TODO: implement when build_tracks_table is real.")
