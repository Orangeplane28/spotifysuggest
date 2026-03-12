"""
convert_to_parquet.py
---------------------
Stage 1 of the spotifysuggest pipeline.

Reads raw Spotify listening-history CSV file(s) from ``data/raw/`` and
writes them out as Parquet files into ``data/processed/`` using PyArrow.

Rationale for Parquet
~~~~~~~~~~~~~~~~~~~~~
- Column-oriented format → fast analytical reads on large history exports.
- Strongly typed schema → catches data-quality issues early.
- Smaller on-disk footprint than CSV, especially for repeated string columns
  (artist names, track IDs) once dictionary encoding is applied.
- First-class support in pandas, PyArrow, DuckDB, and Spark if the project
  ever needs to scale.

NOTE: The exact column names produced by Spotify's CSV export may vary
      depending on the export type ("Account data" vs "Extended streaming
      history").  Review the raw CSV header and update ``EXPECTED_COLUMNS``
      and the rename map below before running this script on real data.

Usage (CLI)
~~~~~~~~~~~
::

    python -m src.convert_to_parquet \\
        --input-dir data/raw \\
        --output-path data/processed/listening_events.parquet \\
        --pattern "*.csv"

TODO: Add schema enforcement / strict dtype casting.
TODO: Handle JSON-format Spotify exports in addition to CSV.
TODO: Support incremental appends to an existing Parquet dataset.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from src.config import (
    RAW_DIR,
    LISTENING_EVENTS_PARQUET,
    SPOTIFY_RAW_GLOB,
    SPOTIFY_RAW_ENCODING,
)
from src.utils import get_logger, write_parquet, list_files, timeit

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Schema expectations
# NOTE: Update these to match the actual column names in your Spotify export.
#       Spotify's "Account data" CSV uses different headers from the
#       "Extended streaming history" JSON.  These are placeholder names.
# ---------------------------------------------------------------------------

EXPECTED_COLUMNS: list[str] = [
    # TODO: Replace with the exact header row from your Spotify CSV export.
    "ts",               # timestamp of play event  (e.g. "2023-11-15 14:32:00")
    "username",         # Spotify username
    "platform",         # device platform
    "ms_played",        # milliseconds played
    "conn_country",     # country code
    "master_metadata_track_name",   # track name
    "master_metadata_album_artist_name",  # artist name
    "master_metadata_album_album_name",   # album name
    "spotify_track_uri",  # unique Spotify URI  (spotify:track:<id>)
    "reason_start",
    "reason_end",
    "shuffle",
    "skipped",
]

# Canonical column names used throughout the rest of the pipeline.
COLUMN_RENAME_MAP: dict[str, str] = {
    # TODO: Populate once the real CSV column names are confirmed.
    "ts": "played_at",
    "master_metadata_track_name": "track_name",
    "master_metadata_album_artist_name": "artist_name",
    "master_metadata_album_album_name": "album_name",
    "spotify_track_uri": "track_uri",
}


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

def load_raw_csvs(input_dir: Path, pattern: str = SPOTIFY_RAW_GLOB) -> pd.DataFrame:
    """
    Read all CSV files matching *pattern* in *input_dir* into one DataFrame.

    Parameters
    ----------
    input_dir:
        Directory containing raw Spotify CSV exports.
    pattern:
        Glob pattern used to find files (default: ``"*.csv"``).

    Returns
    -------
    pd.DataFrame
        Concatenated raw data; columns are not yet normalised.

    Raises
    ------
    FileNotFoundError
        If *input_dir* does not exist or contains no matching files.

    TODO: Add per-file progress logging.
    TODO: Detect and report duplicate rows across files.
    TODO: Support gzip-compressed CSV inputs.
    """
    files = list_files(input_dir, pattern)
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' found in {input_dir}")

    frames: list[pd.DataFrame] = []
    for f in files:
        logger.info("Reading %s", f)
        # TODO: Adjust read_csv kwargs to match actual delimiter, quoting, etc.
        df = pd.read_csv(f, encoding=SPOTIFY_RAW_ENCODING)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    logger.info("Loaded %d total rows from %d file(s)", len(combined), len(files))
    return combined


def validate_raw_schema(df: pd.DataFrame) -> None:
    """
    Warn (or raise) when expected columns are absent from the raw DataFrame.

    Parameters
    ----------
    df:
        Raw DataFrame to inspect.

    TODO: Switch from warnings to hard errors once the schema is finalised.
    TODO: Add dtype validation for key columns (e.g. ``ts`` should parse as
          datetime, ``ms_played`` as int).
    """
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        # NOTE: Downgraded to a warning at the scaffold stage because the
        #       exact Spotify CSV schema is not yet confirmed.
        logger.warning(
            "Raw CSV is missing expected columns %s.  "
            "Update EXPECTED_COLUMNS in convert_to_parquet.py.",
            missing,
        )


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename raw Spotify CSV columns to the canonical pipeline names.

    Parameters
    ----------
    df:
        Raw DataFrame with original Spotify column headers.

    Returns
    -------
    pd.DataFrame
        DataFrame with renamed columns; original columns not in the rename
        map are retained unchanged.

    TODO: Drop columns that are not needed downstream.
    TODO: Cast ``played_at`` to ``pd.Timestamp`` / UTC here.
    """
    df = df.rename(columns=COLUMN_RENAME_MAP)
    return df


def parse_timestamps(df: pd.DataFrame, col: str = "played_at") -> pd.DataFrame:
    """
    Parse the ``played_at`` column to pandas Timestamps (UTC-aware).

    Parameters
    ----------
    df:
        DataFrame containing a string-formatted timestamp column.
    col:
        Name of the timestamp column to parse.

    Returns
    -------
    pd.DataFrame
        DataFrame with *col* converted to ``datetime64[ns, UTC]``.

    TODO: Handle multiple timestamp formats that may appear in the export.
    TODO: Log and drop (or flag) rows with unparseable timestamps.
    """
    # TODO: Replace with actual parsing logic once format is confirmed.
    df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    n_bad = df[col].isna().sum()
    if n_bad:
        logger.warning("%d rows have unparseable '%s' values.", n_bad, col)
    return df


def filter_min_played(df: pd.DataFrame, min_ms: int = 30_000) -> pd.DataFrame:
    """
    Remove rows where the track was played for less than *min_ms* milliseconds.

    Skips and very short plays are unlikely to reflect genuine listening
    intent and can distort session boundaries and preference profiles.

    Parameters
    ----------
    df:
        Listening events DataFrame with a ``ms_played`` column.
    min_ms:
        Minimum play duration threshold in milliseconds (default 30 s).

    Returns
    -------
    pd.DataFrame

    TODO: Make *min_ms* configurable via CLI argument.
    TODO: Log per-user skip rates for data-quality monitoring.
    """
    before = len(df)
    # TODO: Implement filter once column names are confirmed.
    # df = df[df["ms_played"] >= min_ms]
    logger.info(
        "filter_min_played placeholder: would remove short plays < %d ms (currently a no-op).",
        min_ms,
    )
    return df


@timeit
def convert(
    input_dir: Path = RAW_DIR,
    output_path: Path = LISTENING_EVENTS_PARQUET,
    pattern: str = SPOTIFY_RAW_GLOB,
) -> None:
    """
    Full CSV → Parquet conversion pipeline for raw Spotify listening history.

    Steps
    -----
    1. Load all matching CSV files from *input_dir*.
    2. Validate raw schema.
    3. Normalise column names.
    4. Parse timestamps.
    5. Apply minimum-play-duration filter.
    6. Write result to *output_path* as Parquet.

    Parameters
    ----------
    input_dir:
        Directory containing raw Spotify CSV exports.
    output_path:
        Destination Parquet file path.
    pattern:
        Glob pattern for CSV discovery.

    TODO: Return summary statistics (row count, date range, unique tracks).
    TODO: Add checksum / manifest file alongside the Parquet output.
    """
    df = load_raw_csvs(input_dir, pattern)
    validate_raw_schema(df)
    df = normalise_columns(df)
    df = parse_timestamps(df)
    df = filter_min_played(df)
    write_parquet(df, output_path)
    logger.info("Conversion complete. %d rows written to %s.", len(df), output_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert raw Spotify CSV export(s) to Parquet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing raw Spotify CSV file(s).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=LISTENING_EVENTS_PARQUET,
        help="Destination Parquet file path.",
    )
    parser.add_argument(
        "--pattern",
        default=SPOTIFY_RAW_GLOB,
        help="Glob pattern for locating CSV files within --input-dir.",
    )
    # TODO: Add --min-ms-played argument.
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    convert(
        input_dir=args.input_dir,
        output_path=args.output_path,
        pattern=args.pattern,
    )
