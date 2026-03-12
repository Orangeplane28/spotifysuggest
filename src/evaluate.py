"""
evaluate.py
-----------
Offline evaluation module for the spotifysuggest recommender.

Evaluation strategy: chronological next-song ranking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
For each user, events are split chronologically:
- **Train set**: the first ``CHRONOLOGICAL_SPLIT_RATIO`` fraction of events
  (used to build profiles and session context at query time).
- **Test set**: the remaining events, evaluated one by one.

For each test event ``e_t``:
1. The *query context* is formed from:
   - the song played at ``e_{t-1}`` (current song)
   - the last N songs before ``e_t`` (session context)
   - the hour of day at ``e_t``
2. The recommender ranks all candidate songs.
3. The ground-truth song (``e_t``) is looked up in the ranked list.
4. Ranking metrics are computed.

Metrics implemented (planned)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- **Recall@K** — fraction of test queries where the ground-truth song appears
  in the top-K recommendations.
- **MRR** (Mean Reciprocal Rank) — mean of 1/rank across test queries.
- **NDCG@K** (Normalised Discounted Cumulative Gain) — position-sensitive
  relevance metric; rewards finding the ground truth earlier in the list.

Usage (CLI)
~~~~~~~~~~~
::

    python -m src.evaluate \\
        --events-parquet data/processed/listening_events.parquet \\
        --song-vectors-parquet data/features/song_vectors.parquet \\
        --temporal-profiles-parquet data/features/temporal_profiles.parquet \\
        --output-dir outputs/metrics

TODO: Add statistical significance testing (bootstrap CI on MRR/NDCG).
TODO: Stratify results by time-of-day, session length, and listening history
      depth to surface where the model works / fails.
TODO: Write per-query result CSV for error analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    LISTENING_EVENTS_PARQUET,
    SONG_VECTORS_PARQUET,
    TEMPORAL_PROFILES_PARQUET,
    METRICS_DIR,
    TOP_K_VALUES,
    CHRONOLOGICAL_SPLIT_RATIO,
    EVAL_MIN_HISTORY_LENGTH,
    RECENT_SESSION_WINDOW,
)
from src.recommender import Recommender, QueryContext
from src.utils import get_logger, read_parquet, ensure_dir, timeit

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def recall_at_k(ranked_list: list[str], ground_truth: str, k: int) -> float:
    """
    Compute Recall@K for a single query.

    Returns 1.0 if *ground_truth* appears in the first *k* elements of
    *ranked_list*, else 0.0.

    Parameters
    ----------
    ranked_list:
        Ordered list of recommended track URIs (best first).
    ground_truth:
        The target track URI that should have been recommended.
    k:
        Cutoff rank.

    Returns
    -------
    float
        1.0 or 0.0.

    TODO: Extend to multi-relevant-item variant when multi-label ground truth
          becomes available.
    """
    # TODO: Implement.
    return 1.0 if ground_truth in ranked_list[:k] else 0.0


def reciprocal_rank(ranked_list: list[str], ground_truth: str) -> float:
    """
    Compute the reciprocal rank for a single query.

    Parameters
    ----------
    ranked_list:
        Ordered list of recommended track URIs.
    ground_truth:
        Target track URI.

    Returns
    -------
    float
        1 / rank if *ground_truth* is found, else 0.0.
        Rank is 1-indexed.

    TODO: Handle ties (multiple items at the same score) consistently.
    """
    # TODO: Implement.
    try:
        rank = ranked_list.index(ground_truth) + 1  # 1-indexed
        return 1.0 / rank
    except ValueError:
        return 0.0


def ndcg_at_k(ranked_list: list[str], ground_truth: str, k: int) -> float:
    """
    Compute NDCG@K for a single query with binary relevance.

    The ideal DCG (IDCG) for a single relevant item at rank 1 is 1.0.

    Parameters
    ----------
    ranked_list:
        Ordered list of recommended track URIs.
    ground_truth:
        Target track URI.
    k:
        Cutoff rank.

    Returns
    -------
    float
        NDCG@K in [0, 1].

    TODO: Extend to graded relevance once a relevance signal (e.g. play
          count, rating) is available.
    """
    # TODO: Implement.
    try:
        rank = ranked_list.index(ground_truth) + 1  # 1-indexed
        if rank <= k:
            return 1.0 / np.log2(rank + 1)  # IDCG = 1 / log2(2) = 1.0 when rank=1
        return 0.0
    except ValueError:
        return 0.0


def aggregate_metrics(
    per_query_results: list[dict],
    k_values: list[int] = TOP_K_VALUES,
) -> dict:
    """
    Aggregate per-query metric dicts into mean values.

    Parameters
    ----------
    per_query_results:
        List of dicts, each containing keys like ``recall_at_1``,
        ``recall_at_10``, ``rr``, ``ndcg_at_10``, etc.
    k_values:
        K values to aggregate.

    Returns
    -------
    dict
        Aggregated metric dict with ``mean_`` prefix on keys.

    TODO: Add standard deviation and 95% bootstrap CI for each metric.
    """
    if not per_query_results:
        return {}

    result: dict = {}
    for k in k_values:
        key = f"recall_at_{k}"
        vals = [r.get(key, 0.0) for r in per_query_results]
        result[f"mean_recall_at_{k}"] = float(np.mean(vals))

        ndcg_key = f"ndcg_at_{k}"
        ndcg_vals = [r.get(ndcg_key, 0.0) for r in per_query_results]
        result[f"mean_ndcg_at_{k}"] = float(np.mean(ndcg_vals))

    rr_vals = [r.get("rr", 0.0) for r in per_query_results]
    result["mrr"] = float(np.mean(rr_vals))
    result["n_queries"] = len(per_query_results)
    return result


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------

def chronological_train_test_split(
    events_df: pd.DataFrame,
    split_ratio: float = CHRONOLOGICAL_SPLIT_RATIO,
    min_history: int = EVAL_MIN_HISTORY_LENGTH,
    user_col: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split listening events chronologically into train and test sets.

    If *user_col* is provided, the split is performed per-user.  Otherwise,
    a global chronological split is applied.

    Parameters
    ----------
    events_df:
        Listening events sorted by ``played_at``.
    split_ratio:
        Fraction of events per user to use for training.
    min_history:
        Minimum number of events a user must have to be included in the
        evaluation.  Users with fewer events are excluded entirely.
    user_col:
        Column name for user identifiers, or ``None`` for global split.

    Returns
    -------
    (train_df, test_df)

    TODO: Implement per-user split logic.
    TODO: Log how many users / events were excluded by min_history filter.
    """
    logger.info(
        "chronological_train_test_split: placeholder — returning empty train/test DataFrames."
    )
    # TODO: Implement split logic.
    # Sketch:
    #   if user_col:
    #       train_parts, test_parts = [], []
    #       for uid, grp in events_df.groupby(user_col):
    #           if len(grp) < min_history:
    #               continue
    #           cut = int(len(grp) * split_ratio)
    #           train_parts.append(grp.iloc[:cut])
    #           test_parts.append(grp.iloc[cut:])
    #       return pd.concat(train_parts), pd.concat(test_parts)
    #   else:
    #       cut = int(len(events_df) * split_ratio)
    #       return events_df.iloc[:cut], events_df.iloc[cut:]
    return events_df.copy(), pd.DataFrame(columns=events_df.columns)


# ---------------------------------------------------------------------------
# Query builder
# ---------------------------------------------------------------------------

def build_query_context(
    test_event: pd.Series,
    history_df: pd.DataFrame,
    session_window: int = RECENT_SESSION_WINDOW,
) -> QueryContext:
    """
    Build a :class:`QueryContext` for a single test event.

    Parameters
    ----------
    test_event:
        A single row from the test events DataFrame.
    history_df:
        All events that occurred *before* this test event (training set +
        any already-evaluated test events).
    session_window:
        Number of most-recent prior events to include as session context.

    Returns
    -------
    QueryContext

    TODO: Implement.
    TODO: Ensure history_df is sorted by time before slicing.
    """
    # TODO: Extract current_track_uri (the song just before this one),
    #       session_track_uris, and hour_of_day from the history + test_event.
    return QueryContext(
        current_track_uri=test_event.get("track_uri", ""),
        session_track_uris=[],
        hour_of_day=int(test_event.get("hour_of_day", 0) or 0),
    )


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

@timeit
def evaluate(
    events_parquet: Path = LISTENING_EVENTS_PARQUET,
    song_vectors_parquet: Path = SONG_VECTORS_PARQUET,
    temporal_profiles_parquet: Path = TEMPORAL_PROFILES_PARQUET,
    output_dir: Path = METRICS_DIR,
    k_values: list[int] = TOP_K_VALUES,
) -> dict:
    """
    Run the full chronological next-song evaluation and write metrics.

    Parameters
    ----------
    events_parquet:
        Cleaned listening events.
    song_vectors_parquet:
        Song vectors.
    temporal_profiles_parquet:
        Temporal profiles.
    output_dir:
        Directory where JSON metrics and CSV per-query results are written.
    k_values:
        K cutoffs for Recall@K and NDCG@K.

    Returns
    -------
    dict
        Aggregated evaluation metrics.

    TODO: Implement the query loop.
    TODO: Save per-query results to CSV for error analysis.
    TODO: Generate a summary plot (metric vs. K) and save to outputs/figures/.
    """
    ensure_dir(output_dir)

    events_df = read_parquet(events_parquet)
    recommender = Recommender.from_parquet(
        song_vectors_path=song_vectors_parquet,
        temporal_profiles_path=temporal_profiles_parquet,
    )

    train_df, test_df = chronological_train_test_split(events_df)
    logger.info("Train: %d events | Test: %d events", len(train_df), len(test_df))

    per_query_results: list[dict] = []

    for idx, test_event in test_df.iterrows():
        # Build context from all events before this test event.
        history_df = train_df  # TODO: Include already-seen test events too.
        context = build_query_context(test_event, history_df)
        ground_truth = test_event.get("track_uri", "")

        # Get recommendations.
        recs = recommender.recommend(
            current_track_uri=context.current_track_uri,
            session_track_uris=context.session_track_uris,
            hour_of_day=context.hour_of_day,
            top_k=max(k_values),
        )
        ranked_uris = [r.track_uri for r in recs]

        # Compute per-query metrics.
        query_result: dict = {"ground_truth": ground_truth}
        for k in k_values:
            query_result[f"recall_at_{k}"] = recall_at_k(ranked_uris, ground_truth, k)
            query_result[f"ndcg_at_{k}"] = ndcg_at_k(ranked_uris, ground_truth, k)
        query_result["rr"] = reciprocal_rank(ranked_uris, ground_truth)
        per_query_results.append(query_result)

    metrics = aggregate_metrics(per_query_results, k_values)
    logger.info("Evaluation results: %s", metrics)

    # Persist metrics.
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics written to %s", metrics_path)

    return metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate next-song recommendation quality.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--events-parquet", type=Path, default=LISTENING_EVENTS_PARQUET)
    parser.add_argument("--song-vectors-parquet", type=Path, default=SONG_VECTORS_PARQUET)
    parser.add_argument(
        "--temporal-profiles-parquet", type=Path, default=TEMPORAL_PROFILES_PARQUET
    )
    parser.add_argument("--output-dir", type=Path, default=METRICS_DIR)
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=TOP_K_VALUES,
        help="K cutoff values for Recall@K and NDCG@K.",
    )
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    evaluate(
        events_parquet=args.events_parquet,
        song_vectors_parquet=args.song_vectors_parquet,
        temporal_profiles_parquet=args.temporal_profiles_parquet,
        output_dir=args.output_dir,
        k_values=args.k_values,
    )
