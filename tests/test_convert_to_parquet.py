"""
test_convert_to_parquet.py
--------------------------
Unit tests for ``src.convert_to_parquet``.

Tests are written as stubs with clear TODO markers so that they can be
filled in once the corresponding implementation functions are complete.

TODO: Add integration test that writes a real CSV and reads back the Parquet.
TODO: Test edge cases: empty CSV, single-row CSV, malformed timestamps.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.convert_to_parquet import (
    load_raw_csvs,
    validate_raw_schema,
    normalise_columns,
    parse_timestamps,
    filter_min_played,
    COLUMN_RENAME_MAP,
)


class TestLoadRawCsvs:
    """Tests for load_raw_csvs()."""

    def test_raises_when_directory_is_empty(self, tmp_path: Path) -> None:
        """load_raw_csvs should raise FileNotFoundError if no CSVs match."""
        with pytest.raises(FileNotFoundError):
            load_raw_csvs(tmp_path, pattern="*.csv")

    def test_raises_when_directory_does_not_exist(self, tmp_path: Path) -> None:
        """load_raw_csvs should raise FileNotFoundError for missing directory."""
        missing = tmp_path / "nonexistent"
        with pytest.raises(FileNotFoundError):
            load_raw_csvs(missing)

    def test_loads_single_csv(self, tmp_path: Path) -> None:
        """load_raw_csvs should return a DataFrame when one CSV is present."""
        # TODO: Implement once EXPECTED_COLUMNS schema is confirmed.
        pytest.skip("TODO: implement when CSV schema is confirmed.")

    def test_concatenates_multiple_csvs(self, tmp_path: Path) -> None:
        """load_raw_csvs should concatenate multiple CSV files into one DataFrame."""
        # TODO: Create two small CSVs and assert row count equals sum.
        pytest.skip("TODO: implement when CSV schema is confirmed.")


class TestValidateRawSchema:
    """Tests for validate_raw_schema()."""

    def test_no_warning_on_valid_schema(self, caplog) -> None:
        """validate_raw_schema should not warn when all expected columns present."""
        # TODO: Build a DataFrame with all EXPECTED_COLUMNS and assert no warning.
        pytest.skip("TODO: implement.")

    def test_warns_on_missing_column(self, caplog) -> None:
        """validate_raw_schema should log a warning for missing columns."""
        # TODO: Build a DataFrame missing one expected column and assert warning logged.
        pytest.skip("TODO: implement.")


class TestNormaliseColumns:
    """Tests for normalise_columns()."""

    def test_renames_known_columns(self) -> None:
        """Columns in COLUMN_RENAME_MAP should be renamed correctly."""
        # TODO: Create a DataFrame with original column names and verify renames.
        pytest.skip("TODO: implement.")

    def test_unknown_columns_are_retained(self) -> None:
        """Columns not in the rename map should be retained unchanged."""
        # TODO: Verify that extra columns pass through unmodified.
        pytest.skip("TODO: implement.")


class TestParseTimestamps:
    """Tests for parse_timestamps()."""

    def test_parses_iso_format(self) -> None:
        """parse_timestamps should convert ISO-8601 strings to UTC Timestamps."""
        # TODO: Create a DataFrame with a string ts column and verify dtype conversion.
        pytest.skip("TODO: implement once timestamp format is confirmed.")

    def test_coerces_invalid_timestamps_to_nat(self) -> None:
        """parse_timestamps should set malformed timestamps to NaT."""
        # TODO: Include a row with an unparseable string and assert NaT.
        pytest.skip("TODO: implement.")


class TestFilterMinPlayed:
    """Tests for filter_min_played()."""

    def test_removes_short_plays(self, sample_listening_events: pd.DataFrame) -> None:
        """Rows with ms_played below threshold should be removed."""
        # TODO: Implement once filter_min_played is no longer a no-op.
        pytest.skip("TODO: implement when filter_min_played is implemented.")

    def test_retains_plays_at_threshold(self) -> None:
        """Rows with ms_played exactly equal to min_ms should be retained."""
        pytest.skip("TODO: implement.")
