"""
build_song_vectors.py
---------------------
Stage 4 of the spotifysuggest pipeline.

Constructs the final per-song vector representation by combining:

1. **OpenL3 audio embeddings** (primary signal — sonic character of the track)
2. **Spotify audio features** (optional — danceability, energy, tempo, …)
3. **Popularity / play-count statistics** derived from listening history

The resulting ``song_vectors.parquet`` is the main lookup table used by the
recommender at query time.

Design notes
~~~~~~~~~~~~
- All vectors are L2-normalised before storage so that cosine similarity
  reduces to a dot product at recommendation time.
- Optionally, dimensionality reduction (PCA / UMAP) can be applied before
  normalisation to compress 512-d OpenL3 embeddings to a smaller latent
  space.  This trades some fidelity for faster nearest-neighbour search.

Usage (CLI)
~~~~~~~~~~~
::

    python -m src.build_song_vectors \\
        --tracks-parquet data/processed/tracks.parquet \\
        --embeddings-parquet data/features/openl3_embeddings.parquet \\
        --output-path data/features/song_vectors.parquet

TODO: Integrate optional Spotify audio-features join.
TODO: Evaluate PCA vs. UMAP dimensionality reduction quality.
TODO: Expose a ``--n-components`` flag for the reduction step.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.config import (
    TRACKS_PARQUET,
    EMBEDDINGS_PARQUET,
    SONG_VECTORS_PARQUET,
    OPENL3_EMBEDDING_SIZE,
)
from src.utils import get_logger, read_parquet, write_parquet, timeit, assert_columns_present

logger = get_logger(__name__)

# Prefix used for embedding dimension columns in the embeddings Parquet.
EMB_PREFIX: str = "emb_"


# ---------------------------------------------------------------------------
# Feature assembly helpers
# ---------------------------------------------------------------------------

def get_embedding_columns(df: pd.DataFrame, prefix: str = EMB_PREFIX) -> list[str]:
    """
    Return the list of embedding-dimension column names present in *df*.

    Parameters
    ----------
    df:
        DataFrame that may contain columns like ``emb_0``, ``emb_1``, …
    prefix:
        Column name prefix to filter on.

    Returns
    -------
    list[str]
        Sorted list of embedding column names.
    """
    return sorted([c for c in df.columns if c.startswith(prefix)])


def join_embeddings_to_tracks(
    tracks_df: pd.DataFrame,
    embeddings_df: pd.DataFrame,
    how: str = "inner",
) -> pd.DataFrame:
    """
    Left-join embeddings onto the tracks catalogue on ``track_uri``.

    Parameters
    ----------
    tracks_df:
        Unique track catalogue (output of stage 2).
    embeddings_df:
        Per-track OpenL3 embeddings (output of stage 3).
    how:
        Join type — ``"inner"`` keeps only tracks with embeddings;
        ``"left"`` retains all tracks (embedding columns will be NaN for
        tracks with missing audio).

    Returns
    -------
    pd.DataFrame

    TODO: Log coverage ratio (tracks with embeddings / total tracks).
    """
    merged = tracks_df.merge(embeddings_df, on="track_uri", how=how)
    logger.info(
        "join_embeddings_to_tracks: %d tracks after %s join.", len(merged), how
    )
    return merged


def join_spotify_audio_features(
    df: pd.DataFrame,
    audio_features_df: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Optionally merge Spotify Web API audio features into the song table.

    Audio features include: danceability, energy, key, loudness, mode,
    speechiness, acousticness, instrumentalness, liveness, valence, tempo,
    duration_ms, time_signature.

    Parameters
    ----------
    df:
        Song DataFrame with at least ``track_uri``.
    audio_features_df:
        DataFrame of Spotify audio features keyed on ``track_uri``, or
        ``None`` to skip this enrichment step.

    Returns
    -------
    pd.DataFrame

    TODO: Implement Spotify Web API fetcher in a separate module.
    TODO: Normalise numerical audio features before joining.
    """
    if audio_features_df is None:
        logger.info("No audio features provided — skipping Spotify feature join.")
        return df
    # TODO: Implement merge.
    return df


def reduce_dimensionality(
    df: pd.DataFrame,
    emb_cols: list[str],
    n_components: int = 64,
    method: str = "pca",
) -> pd.DataFrame:
    """
    Reduce embedding dimensions using PCA or UMAP.

    Parameters
    ----------
    df:
        DataFrame containing embedding columns.
    emb_cols:
        Names of the embedding dimension columns.
    n_components:
        Target dimensionality.
    method:
        ``"pca"`` (fast, linear) or ``"umap"`` (slower, non-linear,
        often better for visualisation).

    Returns
    -------
    pd.DataFrame
        DataFrame with original embedding columns replaced by reduced ones
        named ``reduced_0``, ``reduced_1``, …

    TODO: Fit the reducer on the full corpus and persist the fitted object
          so it can be used for new tracks at inference time.
    TODO: Evaluate reconstruction error to choose *n_components*.
    """
    logger.info(
        "reduce_dimensionality: method=%s, n_components=%d (not yet implemented).",
        method,
        n_components,
    )
    # TODO: Implement PCA path using sklearn.decomposition.PCA.
    # TODO: Implement UMAP path (requires ``umap-learn`` package).
    return df


def l2_normalise_embeddings(df: pd.DataFrame, emb_cols: list[str]) -> pd.DataFrame:
    """
    L2-normalise the embedding vectors in-place.

    After normalisation, cosine similarity == dot product, which is faster
    to compute and equivalent in ranking quality.

    Parameters
    ----------
    df:
        DataFrame whose *emb_cols* rows represent dense vectors.
    emb_cols:
        Column names of the embedding dimensions.

    Returns
    -------
    pd.DataFrame

    TODO: Handle rows with all-zero vectors (after filtering corrupt audio).
    """
    matrix = df[emb_cols].to_numpy(dtype=np.float32)
    matrix = normalize(matrix, norm="l2", axis=1)
    df = df.copy()
    df[emb_cols] = matrix
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

@timeit
def build_song_vectors(
    tracks_parquet: Path = TRACKS_PARQUET,
    embeddings_parquet: Path = EMBEDDINGS_PARQUET,
    output_path: Path = SONG_VECTORS_PARQUET,
    audio_features_parquet: Optional[Path] = None,
    reduce: bool = False,
    n_components: int = 64,
) -> None:
    """
    Build and persist the final song-vector table.

    Parameters
    ----------
    tracks_parquet:
        Path to the unique tracks Parquet (stage 2 output).
    embeddings_parquet:
        Path to the OpenL3 embeddings Parquet (stage 3 output).
    output_path:
        Destination Parquet for the final song vectors.
    audio_features_parquet:
        Optional path to a Spotify audio-features Parquet for enrichment.
    reduce:
        Whether to apply dimensionality reduction before normalisation.
    n_components:
        Target dimension count if *reduce* is ``True``.

    TODO: Return the set of track URIs that ended up without an embedding.
    """
    tracks_df = read_parquet(tracks_parquet)
    embeddings_df = read_parquet(embeddings_parquet)

    df = join_embeddings_to_tracks(tracks_df, embeddings_df, how="inner")

    audio_features_df: Optional[pd.DataFrame] = None
    if audio_features_parquet is not None:
        audio_features_df = read_parquet(audio_features_parquet)
    df = join_spotify_audio_features(df, audio_features_df)

    emb_cols = get_embedding_columns(df)
    if not emb_cols:
        logger.warning("No embedding columns found — song vectors will be empty.")
    else:
        if reduce:
            df = reduce_dimensionality(df, emb_cols, n_components=n_components)
            emb_cols = get_embedding_columns(df, prefix="reduced_")
        df = l2_normalise_embeddings(df, emb_cols)

    write_parquet(df, output_path)
    logger.info("Song vectors written: %d rows → %s", len(df), output_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build song vector table from OpenL3 embeddings.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--tracks-parquet", type=Path, default=TRACKS_PARQUET)
    parser.add_argument("--embeddings-parquet", type=Path, default=EMBEDDINGS_PARQUET)
    parser.add_argument("--output-path", type=Path, default=SONG_VECTORS_PARQUET)
    parser.add_argument("--audio-features-parquet", type=Path, default=None)
    parser.add_argument("--reduce", action="store_true", default=False)
    parser.add_argument("--n-components", type=int, default=64)
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    build_song_vectors(
        tracks_parquet=args.tracks_parquet,
        embeddings_parquet=args.embeddings_parquet,
        output_path=args.output_path,
        audio_features_parquet=args.audio_features_parquet,
        reduce=args.reduce,
        n_components=args.n_components,
    )
