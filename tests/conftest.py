"""
conftest.py
-----------
Shared pytest fixtures for the spotifysuggest test suite.

Fixtures defined here are automatically available to all test modules
without explicit imports.

TODO: Add more realistic sample data once the CSV schema is confirmed.
TODO: Add a fixture that spins up an isolated temporary data directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Sample DataFrames
# ---------------------------------------------------------------------------

@pytest.fixture()
def sample_listening_events() -> pd.DataFrame:
    """
    Minimal synthetic listening-events DataFrame for unit tests.

    NOTE: Column names mirror the canonical rename map in
    ``convert_to_parquet.py``.  Update if that map changes.
    """
    return pd.DataFrame(
        {
            "played_at": pd.to_datetime(
                [
                    "2023-11-01 08:00:00",
                    "2023-11-01 08:03:30",
                    "2023-11-01 08:07:00",
                    "2023-11-01 20:15:00",
                    "2023-11-01 20:19:00",
                ],
                utc=True,
            ),
            "track_uri": [
                "spotify:track:aaa",
                "spotify:track:bbb",
                "spotify:track:ccc",
                "spotify:track:aaa",
                "spotify:track:ddd",
            ],
            "track_name": ["Song A", "Song B", "Song C", "Song A", "Song D"],
            "artist_name": ["Artist 1", "Artist 2", "Artist 1", "Artist 1", "Artist 3"],
            "album_name": ["Album X", "Album Y", "Album X", "Album X", "Album Z"],
            "ms_played": [210_000, 195_000, 180_000, 210_000, 240_000],
        }
    )


@pytest.fixture()
def sample_tracks() -> pd.DataFrame:
    """
    Minimal synthetic tracks catalogue DataFrame.
    """
    return pd.DataFrame(
        {
            "track_uri": [
                "spotify:track:aaa",
                "spotify:track:bbb",
                "spotify:track:ccc",
                "spotify:track:ddd",
            ],
            "track_name": ["Song A", "Song B", "Song C", "Song D"],
            "artist_name": ["Artist 1", "Artist 2", "Artist 1", "Artist 3"],
            "album_name": ["Album X", "Album Y", "Album X", "Album Z"],
        }
    )


@pytest.fixture()
def sample_embeddings(embedding_dim: int = 8) -> pd.DataFrame:
    """
    Synthetic L2-normalised embeddings for the sample track catalogue.

    Uses a tiny embedding dimension (8) to keep tests fast.
    """
    rng = np.random.default_rng(42)
    uris = [
        "spotify:track:aaa",
        "spotify:track:bbb",
        "spotify:track:ccc",
        "spotify:track:ddd",
    ]
    vecs = rng.standard_normal((len(uris), embedding_dim)).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / norms
    emb_cols = {f"emb_{i}": vecs[:, i] for i in range(embedding_dim)}
    return pd.DataFrame({"track_uri": uris, **emb_cols})


@pytest.fixture()
def tmp_data_dir(tmp_path: Path) -> Path:
    """
    Temporary directory tree mirroring the project data layout.

    Yields a ``tmp_path`` with ``raw/``, ``processed/``, and ``features/``
    sub-directories already created.
    """
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    (tmp_path / "features").mkdir()
    return tmp_path
