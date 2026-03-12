"""
build_temporal_profiles.py
--------------------------
Stage 5 of the spotifysuggest pipeline.

Builds per-user (or global) temporal listening profiles that capture which
songs or song-types are preferred at different times of day (and optionally
different days of the week).

Why temporal profiles?
~~~~~~~~~~~~~~~~~~~~~~
Listening context matters: a user's gym playlist at 7 AM differs from their
late-night wind-down playlist.  By building hour-of-day preference vectors
we can bias next-song recommendations toward tracks that fit the current
listening context.

Approach (planned)
~~~~~~~~~~~~~~~~~~
For each (user, hour_bin) pair, compute:
  - a weighted average of the song vectors for all tracks played in that
    hour bin, weighted by normalized play counts.

The resulting profile vector has the same dimensionality as the song vectors
and can be compared with candidate song vectors using cosine similarity.

Output
~~~~~~
``temporal_profiles.parquet`` with columns:
  ``[user_id, hour_bin, vec_0, vec_1, …, vec_{D-1}]``

where ``hour_bin`` is an integer in [0, 23] when using hourly granularity.

Usage (CLI)
~~~~~~~~~~~
::

    python -m src.build_temporal_profiles \\
        --events-parquet data/processed/listening_events.parquet \\
        --song-vectors-parquet data/features/song_vectors.parquet \\
        --output-path data/features/temporal_profiles.parquet

TODO: Support week-day profiles in addition to hour-of-day.
TODO: Apply exponential time-decay so recent plays count more than old ones.
TODO: Handle cold-start users with fewer than N listening events.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    LISTENING_EVENTS_PARQUET,
    SONG_VECTORS_PARQUET,
    TEMPORAL_PROFILES_PARQUET,
    HOUR_BINS,
)
from src.utils import get_logger, read_parquet, write_parquet, timeit, assert_columns_present

logger = get_logger(__name__)

# Prefix used for vector dimension columns in song_vectors.parquet.
VEC_PREFIX: str = "emb_"


# ---------------------------------------------------------------------------
# Profile computation helpers
# ---------------------------------------------------------------------------

def get_vector_columns(df: pd.DataFrame, prefix: str = VEC_PREFIX) -> list[str]:
    """
    Return sorted list of vector-dimension column names with *prefix*.

    Parameters
    ----------
    df:
        DataFrame to inspect.
    prefix:
        Column name prefix.

    Returns
    -------
    list[str]
    """
    return sorted([c for c in df.columns if c.startswith(prefix)])


def bin_hour(hour_series: pd.Series, n_bins: int = HOUR_BINS) -> pd.Series:
    """
    Map a series of hour-of-day integers (0–23) to discrete time bins.

    When ``n_bins == 24`` each hour is its own bin.
    Fewer bins (e.g. 4 = morning/afternoon/evening/night) smooth the
    profile at the cost of resolution.

    Parameters
    ----------
    hour_series:
        Integer hour-of-day values.
    n_bins:
        Number of bins to map into.

    Returns
    -------
    pd.Series
        Integer bin labels in [0, n_bins).

    TODO: Support custom bin boundaries (e.g. 6, 12, 18, 24) rather than
          uniform cuts.
    """
    # TODO: Implement binning.
    # return pd.cut(hour_series, bins=n_bins, labels=False, include_lowest=True)
    return hour_series  # placeholder — pass through when n_bins == 24


def compute_hour_profile(
    events_df: pd.DataFrame,
    song_vectors_df: pd.DataFrame,
    vec_cols: list[str],
) -> pd.DataFrame:
    """
    For each (user, hour_bin) pair, compute the weighted average song vector
    across all tracks played in that bin.

    Parameters
    ----------
    events_df:
        Cleaned listening events with ``track_uri``, ``hour_of_day``,
        and optionally ``user_id`` columns.
    song_vectors_df:
        Song vectors keyed on ``track_uri``.
    vec_cols:
        Names of the vector dimension columns in *song_vectors_df*.

    Returns
    -------
    pd.DataFrame
        Columns: ``[user_id, hour_bin, vec_0, …]``
        (one row per unique (user, hour_bin) pair).

    TODO: Implement weighted aggregation.
    TODO: Add play-count weighting so frequently played tracks dominate.
    TODO: Add recency decay weighting.
    """
    logger.info("compute_hour_profile: returning empty placeholder DataFrame.")
    # TODO: Sketch of intended logic:
    #
    #   # 1. Join song vectors onto events.
    #   merged = events_df.merge(song_vectors_df[["track_uri"] + vec_cols],
    #                            on="track_uri", how="left")
    #
    #   # 2. Bin hours.
    #   merged["hour_bin"] = bin_hour(merged["hour_of_day"])
    #
    #   # 3. Group and average vectors.
    #   group_cols = ["user_id", "hour_bin"]   # drop "user_id" if single-user
    #   profile = merged.groupby(group_cols)[vec_cols].mean().reset_index()
    #
    #   # 4. L2-normalise.
    #   from sklearn.preprocessing import normalize
    #   profile[vec_cols] = normalize(profile[vec_cols].to_numpy(), norm="l2")
    #
    #   return profile

    out_cols = ["user_id", "hour_bin"] + vec_cols
    return pd.DataFrame(columns=out_cols)


def compute_global_profile(
    events_df: pd.DataFrame,
    song_vectors_df: pd.DataFrame,
    vec_cols: list[str],
) -> pd.DataFrame:
    """
    Compute a single global listening profile (ignoring user identity).

    Useful as a cold-start fallback or for single-user datasets where
    the Spotify export does not include a user identifier.

    Parameters
    ----------
    events_df:
        Listening events DataFrame.
    song_vectors_df:
        Song vectors keyed on ``track_uri``.
    vec_cols:
        Vector dimension column names.

    Returns
    -------
    pd.DataFrame
        Columns: ``[hour_bin, vec_0, …]``

    TODO: Implement — mirrors compute_hour_profile without the user grouping.
    """
    logger.info("compute_global_profile: placeholder not yet implemented.")
    out_cols = ["hour_bin"] + vec_cols
    return pd.DataFrame(columns=out_cols)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

@timeit
def build_temporal_profiles(
    events_parquet: Path = LISTENING_EVENTS_PARQUET,
    song_vectors_parquet: Path = SONG_VECTORS_PARQUET,
    output_path: Path = TEMPORAL_PROFILES_PARQUET,
    per_user: bool = False,
) -> None:
    """
    Build and persist temporal listening profiles.

    Parameters
    ----------
    events_parquet:
        Path to cleaned listening events (stage 2 output).
    song_vectors_parquet:
        Path to song vectors (stage 4 output).
    output_path:
        Destination Parquet for temporal profiles.
    per_user:
        If ``True``, compute separate profiles per user.  Requires a
        ``user_id`` column in the events table.  If ``False``, compute
        a single global profile.

    TODO: Log profile coverage — fraction of (user, hour) pairs with
          at least one observation.
    """
    events_df = read_parquet(events_parquet)
    song_vectors_df = read_parquet(song_vectors_parquet)

    vec_cols = get_vector_columns(song_vectors_df)
    if not vec_cols:
        logger.warning("No vector columns found in song vectors Parquet — profiles will be empty.")

    if per_user:
        assert_columns_present(events_df, ["user_id"], context="temporal profile (per_user=True)")
        profiles_df = compute_hour_profile(events_df, song_vectors_df, vec_cols)
    else:
        profiles_df = compute_global_profile(events_df, song_vectors_df, vec_cols)

    write_parquet(profiles_df, output_path)
    logger.info("Temporal profiles written: %d rows → %s", len(profiles_df), output_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build temporal listening profiles from song vectors.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--events-parquet", type=Path, default=LISTENING_EVENTS_PARQUET)
    parser.add_argument("--song-vectors-parquet", type=Path, default=SONG_VECTORS_PARQUET)
    parser.add_argument("--output-path", type=Path, default=TEMPORAL_PROFILES_PARQUET)
    parser.add_argument(
        "--per-user",
        action="store_true",
        default=False,
        help="Compute separate profile per user (requires user_id column).",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    build_temporal_profiles(
        events_parquet=args.events_parquet,
        song_vectors_parquet=args.song_vectors_parquet,
        output_path=args.output_path,
        per_user=args.per_user,
    )
