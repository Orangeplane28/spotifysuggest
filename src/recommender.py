"""
recommender.py
--------------
Core recommendation module for spotifysuggest.

Given a *query context* (current song + recent session + current hour),
ranks a pool of candidate songs by a composite similarity score and returns
the top-K recommendations.

Scoring model (planned)
~~~~~~~~~~~~~~~~~~~~~~~
The final score for each candidate song ``c`` is a weighted combination of
three similarity signals:

1. **Current-song similarity** (weight ``W_CUR``)
   Cosine similarity between the current song's vector and the candidate.
   Encourages recommendations that "sound like" what the user is listening
   to right now.

2. **Session-context similarity** (weight ``W_SES``)
   Cosine similarity between an aggregated session-context vector (mean of
   the last N songs played) and the candidate.
   Encourages recommendations that fit the mood of the broader session.

3. **Hour-of-day preference similarity** (weight ``W_TMP``)
   Cosine similarity between the user's temporal preference vector for the
   current hour bin and the candidate.
   Encourages recommendations that match what the user typically listens to
   at this time of day.

Final score formula (placeholder — to be tuned):
    score(c) = W_CUR * sim_current(c)
             + W_SES * sim_session(c)
             + W_TMP * sim_temporal(c)

All song vectors are L2-normalised so cosine similarity == dot product.

Usage (programmatic)
~~~~~~~~~~~~~~~~~~~~
::

    from src.recommender import Recommender

    rec = Recommender.from_parquet(
        song_vectors_path="data/features/song_vectors.parquet",
        temporal_profiles_path="data/features/temporal_profiles.parquet",
    )
    results = rec.recommend(
        current_track_uri="spotify:track:xxx",
        session_track_uris=["spotify:track:aaa", "spotify:track:bbb"],
        hour_of_day=21,
        top_k=10,
    )

TODO: Replace linear weighted sum with a learned ranker (e.g. LightGBM LTR).
TODO: Add diversity / novelty re-ranking to avoid recommending the same
      cluster of songs repeatedly.
TODO: Add an exclude-already-played filter.
TODO: Support approximate nearest-neighbour (FAISS / Annoy) for large corpora.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.config import (
    SONG_VECTORS_PARQUET,
    TEMPORAL_PROFILES_PARQUET,
    WEIGHT_CURRENT_SONG,
    WEIGHT_SESSION_CONTEXT,
    WEIGHT_TEMPORAL_PROFILE,
    RECENT_SESSION_WINDOW,
    CANDIDATE_POOL_SIZE,
)
from src.utils import get_logger, read_parquet

logger = get_logger(__name__)

# Prefix shared with build_song_vectors.py
VEC_PREFIX: str = "emb_"


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class QueryContext:
    """
    Encapsulates all information available at recommendation time.

    Attributes
    ----------
    current_track_uri:
        Spotify URI of the song currently playing.
    session_track_uris:
        Ordered list of recently played Spotify URIs (most recent last).
        Used to build the session-context vector.
    hour_of_day:
        Current hour in [0, 23] (local time preferred).
    user_id:
        Optional user identifier — required for per-user temporal profiles.
    exclude_uris:
        Set of track URIs to exclude from recommendations (e.g. already
        queued tracks or tracks played in the current session).
    """
    current_track_uri: str
    session_track_uris: list[str] = field(default_factory=list)
    hour_of_day: int = 0
    user_id: Optional[str] = None
    exclude_uris: set[str] = field(default_factory=set)


@dataclass
class RecommendationResult:
    """
    Represents a single recommended song with its component scores.

    Attributes
    ----------
    track_uri:
        Spotify URI of the recommended song.
    score:
        Final composite score (higher = more recommended).
    score_current:
        Contribution from the current-song similarity component.
    score_session:
        Contribution from the session-context component.
    score_temporal:
        Contribution from the temporal preference component.
    rank:
        1-indexed position in the ranked list.
    """
    track_uri: str
    score: float
    score_current: float
    score_session: float
    score_temporal: float
    rank: int


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def cosine_similarity_matrix(
    query_vec: np.ndarray,
    candidate_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute cosine similarities between *query_vec* and each row of
    *candidate_matrix*.

    Assumes both inputs are already L2-normalised, so this reduces to a
    simple dot product.

    Parameters
    ----------
    query_vec:
        1-D array of shape ``(D,)``.
    candidate_matrix:
        2-D array of shape ``(N, D)``.

    Returns
    -------
    np.ndarray
        1-D similarity scores of shape ``(N,)``, values in [-1, 1].

    TODO: Replace with FAISS inner product search for large candidate pools.
    """
    # TODO: Validate dimensionality match between query and candidates.
    return candidate_matrix @ query_vec


def build_session_vector(
    session_track_uris: list[str],
    song_vectors_df: pd.DataFrame,
    vec_cols: list[str],
    window: int = RECENT_SESSION_WINDOW,
) -> Optional[np.ndarray]:
    """
    Compute the session-context vector as the mean of the last *window*
    song vectors in the session.

    Parameters
    ----------
    session_track_uris:
        Ordered list of recently played URIs (most recent last).
    song_vectors_df:
        Song vectors table keyed on ``track_uri``.
    vec_cols:
        Vector dimension column names.
    window:
        Number of most-recent songs to include.

    Returns
    -------
    Optional[np.ndarray]
        Mean session vector of shape ``(D,)``, or ``None`` if no session
        tracks have vectors.

    TODO: Apply recency weighting (more recent tracks count more).
    TODO: Handle empty or all-missing session gracefully.
    """
    recent = session_track_uris[-window:]
    subset = song_vectors_df[song_vectors_df["track_uri"].isin(recent)]
    if subset.empty:
        return None
    vecs = subset[vec_cols].to_numpy(dtype=np.float32)
    # TODO: Replace uniform mean with recency-weighted mean.
    session_vec = vecs.mean(axis=0)
    norm = np.linalg.norm(session_vec)
    if norm > 0:
        session_vec = session_vec / norm
    return session_vec


def lookup_temporal_vector(
    temporal_profiles_df: pd.DataFrame,
    vec_cols: list[str],
    hour_bin: int,
    user_id: Optional[str] = None,
) -> Optional[np.ndarray]:
    """
    Retrieve the temporal preference vector for *hour_bin* (and optionally
    *user_id*) from the profiles table.

    Parameters
    ----------
    temporal_profiles_df:
        Temporal profiles table (output of stage 5).
    vec_cols:
        Vector dimension column names.
    hour_bin:
        Hour bin index in [0, 23].
    user_id:
        If provided, look up per-user profile; else fall back to global.

    Returns
    -------
    Optional[np.ndarray]
        Profile vector of shape ``(D,)``, or ``None`` if no profile exists.

    TODO: Implement per-user look-up with global fallback.
    """
    # TODO: Implement query logic.
    return None  # placeholder


# ---------------------------------------------------------------------------
# Recommender class
# ---------------------------------------------------------------------------

class Recommender:
    """
    Context-aware next-song recommender using OpenL3 song vectors.

    Parameters
    ----------
    song_vectors_df:
        Per-song vector table (output of build_song_vectors).
    temporal_profiles_df:
        Temporal preference profile table (output of build_temporal_profiles).
    weights:
        Tuple of (w_current, w_session, w_temporal).  Must sum to 1.0.
    """

    def __init__(
        self,
        song_vectors_df: pd.DataFrame,
        temporal_profiles_df: pd.DataFrame,
        weights: tuple[float, float, float] = (
            WEIGHT_CURRENT_SONG,
            WEIGHT_SESSION_CONTEXT,
            WEIGHT_TEMPORAL_PROFILE,
        ),
    ) -> None:
        self.song_vectors_df = song_vectors_df
        self.temporal_profiles_df = temporal_profiles_df
        self.weights = weights

        self._vec_cols = sorted(
            [c for c in song_vectors_df.columns if c.startswith(VEC_PREFIX)]
        )
        # Pre-build candidate matrix for fast dot-product search.
        # TODO: Replace with FAISS index for corpora > 100k tracks.
        self._candidate_matrix: np.ndarray = np.array([])
        self._candidate_uris: list[str] = []
        self._build_candidate_index()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_parquet(
        cls,
        song_vectors_path: Path = SONG_VECTORS_PARQUET,
        temporal_profiles_path: Path = TEMPORAL_PROFILES_PARQUET,
        **kwargs,
    ) -> "Recommender":
        """
        Convenience constructor that loads data from Parquet files.

        Parameters
        ----------
        song_vectors_path:
            Path to the song vectors Parquet.
        temporal_profiles_path:
            Path to the temporal profiles Parquet.
        **kwargs:
            Forwarded to ``__init__``.

        Returns
        -------
        Recommender

        TODO: Validate that both files are present and non-empty.
        """
        song_vectors_df = read_parquet(song_vectors_path)
        temporal_profiles_df = read_parquet(temporal_profiles_path)
        return cls(song_vectors_df, temporal_profiles_df, **kwargs)

    def _build_candidate_index(self) -> None:
        """
        Pre-build the dense candidate matrix and URI list for fast lookup.

        Called once at construction time.  If the index needs to be rebuilt
        (e.g. after adding new tracks) call this method again.

        TODO: Add incremental update support without full rebuild.
        TODO: Replace with FAISS IndexFlatIP when corpus > 100k tracks.
        """
        if self._vec_cols and not self.song_vectors_df.empty:
            self._candidate_matrix = self.song_vectors_df[self._vec_cols].to_numpy(
                dtype=np.float32
            )
            self._candidate_uris = self.song_vectors_df["track_uri"].tolist()
        else:
            logger.warning("Song vectors table is empty — candidate index not built.")

    # ------------------------------------------------------------------
    # Scoring components
    # ------------------------------------------------------------------

    def _score_current_song(
        self, current_vec: np.ndarray
    ) -> np.ndarray:
        """
        Compute similarity of every candidate to the current song vector.

        Parameters
        ----------
        current_vec:
            L2-normalised embedding of the currently playing song.

        Returns
        -------
        np.ndarray
            Similarity scores of shape ``(N_candidates,)``.

        TODO: Implement — currently returns zeros.
        """
        if self._candidate_matrix.size == 0:
            return np.zeros(0)
        # return cosine_similarity_matrix(current_vec, self._candidate_matrix)
        return np.zeros(len(self._candidate_uris))  # placeholder

    def _score_session_context(
        self, session_vec: Optional[np.ndarray]
    ) -> np.ndarray:
        """
        Compute similarity of every candidate to the session-context vector.

        Parameters
        ----------
        session_vec:
            Aggregated session vector, or ``None`` if unavailable.

        Returns
        -------
        np.ndarray
            Similarity scores of shape ``(N_candidates,)``.

        TODO: Implement — currently returns zeros.
        """
        if session_vec is None or self._candidate_matrix.size == 0:
            return np.zeros(len(self._candidate_uris))
        # return cosine_similarity_matrix(session_vec, self._candidate_matrix)
        return np.zeros(len(self._candidate_uris))  # placeholder

    def _score_temporal_preference(
        self, temporal_vec: Optional[np.ndarray]
    ) -> np.ndarray:
        """
        Compute similarity of every candidate to the temporal preference vector.

        Parameters
        ----------
        temporal_vec:
            Hour-of-day preference vector for the current context,
            or ``None`` if unavailable.

        Returns
        -------
        np.ndarray
            Similarity scores of shape ``(N_candidates,)``.

        TODO: Implement — currently returns zeros.
        """
        if temporal_vec is None or self._candidate_matrix.size == 0:
            return np.zeros(len(self._candidate_uris))
        # return cosine_similarity_matrix(temporal_vec, self._candidate_matrix)
        return np.zeros(len(self._candidate_uris))  # placeholder

    # ------------------------------------------------------------------
    # Public recommendation API
    # ------------------------------------------------------------------

    def recommend(
        self,
        current_track_uri: str,
        session_track_uris: Optional[list[str]] = None,
        hour_of_day: int = 0,
        top_k: int = 10,
        user_id: Optional[str] = None,
        exclude_uris: Optional[set[str]] = None,
    ) -> list[RecommendationResult]:
        """
        Generate a ranked list of next-song recommendations.

        Parameters
        ----------
        current_track_uri:
            Spotify URI of the currently playing track.
        session_track_uris:
            Ordered list of recently played URIs (most recent last).
        hour_of_day:
            Current hour in [0, 23].
        top_k:
            Number of recommendations to return.
        user_id:
            Optional user identifier for per-user temporal profiles.
        exclude_uris:
            Track URIs to exclude from recommendations.

        Returns
        -------
        list[RecommendationResult]
            Top-K recommendations sorted by descending score.

        TODO: Implement the full scoring pipeline below.
        TODO: Add post-ranking diversity filter.
        TODO: Add logging of which scoring component drove each result.
        """
        session_track_uris = session_track_uris or []
        exclude_uris = exclude_uris or set()

        # Step 1: Look up current song vector.
        # TODO: Retrieve current_vec from self.song_vectors_df by track_uri.
        current_vec: Optional[np.ndarray] = None

        # Step 2: Build session-context vector.
        # session_vec = build_session_vector(
        #     session_track_uris, self.song_vectors_df, self._vec_cols
        # )
        session_vec: Optional[np.ndarray] = None

        # Step 3: Look up temporal preference vector.
        # temporal_vec = lookup_temporal_vector(
        #     self.temporal_profiles_df, self._vec_cols, hour_of_day, user_id
        # )
        temporal_vec: Optional[np.ndarray] = None

        # Step 4: Score all candidates on each component.
        w_cur, w_ses, w_tmp = self.weights
        s_current = self._score_current_song(current_vec) if current_vec is not None else np.zeros(len(self._candidate_uris))
        s_session = self._score_session_context(session_vec)
        s_temporal = self._score_temporal_preference(temporal_vec)

        # Step 5: Combine scores.
        # TODO: Implement composite score computation.
        # composite = w_cur * s_current + w_ses * s_session + w_tmp * s_temporal

        # Step 6: Exclude already-played / explicitly excluded tracks.
        # TODO: Apply exclusion mask.

        # Step 7: Sort and return top-K.
        # TODO: Build list[RecommendationResult] from sorted indices.

        logger.warning("recommend() is not yet implemented — returning empty list.")
        return []
