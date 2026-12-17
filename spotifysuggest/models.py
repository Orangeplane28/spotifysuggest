"""Next-song scorers. Each one is fit on the training listens and then, for a
query context, returns one score per catalog track (higher means more likely next).

Three of them use only listening behaviour and serve as baselines for the audio
model, which ranks by how similar tracks sound.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from spotifysuggest.config import Config


@dataclass(frozen=True)
class Context:
    """Everything known just before the listen we want to predict.

    Track entries are catalog positions; -1 marks a track outside the catalog
    (first heard in the test period), which every model ignores.
    """

    current: int  # the listen right before the target, in the same session
    session: tuple[int, ...]  # earlier listens in this session, oldest first, ending with current
    recent: tuple[int, ...]  # last listens across all history, oldest first
    hour: int  # local hour of the target listen


def _popularity(train: pd.DataFrame, n_items: int) -> np.ndarray:
    return np.bincount(train["item"].to_numpy(), minlength=n_items).astype(np.float64)


def _backoff(pop: np.ndarray, below: float) -> np.ndarray:
    """Popularity scaled to stay strictly under ``below``.

    Added to a model's own scores it only breaks ties, so tracks the model has no
    opinion about are still ordered sensibly instead of all sharing one rank.
    """
    return 0.5 * below * pop / max(pop.max(), 1.0)


class Popularity:
    """Most-played tracks in the training period, the same list for every query."""

    def fit(self, train: pd.DataFrame, n_items: int) -> Popularity:
        self.pop = _popularity(train, n_items)
        return self

    def scores(self, ctx: Context) -> np.ndarray:
        return self.pop


class RecentRepeat:
    """Replay what was played lately: score = sum of decay**age over recent plays.

    Personal listening is repetitive, so this is the baseline to beat.
    """

    def __init__(self, window: int, decay: float):
        self.window = window
        self.decay = decay

    def fit(self, train: pd.DataFrame, n_items: int) -> RecentRepeat:
        smallest_step = self.decay ** (self.window - 1)
        self.base = _backoff(_popularity(train, n_items), smallest_step)
        return self

    def scores(self, ctx: Context) -> np.ndarray:
        s = self.base.copy()
        recent = np.asarray(ctx.recent[-self.window:], dtype=np.int64)
        ages = np.arange(len(recent))[::-1]
        keep = recent >= 0
        np.add.at(s, recent[keep], self.decay ** ages[keep])
        return s


class CoOccurrence:
    """First-order transitions: how often track b followed track a in a training session."""

    def fit(self, train: pd.DataFrame, n_items: int) -> CoOccurrence:
        items = train["item"].to_numpy()
        same_session = train["session"].to_numpy()[1:] == train["session"].to_numpy()[:-1]
        src, dst = items[:-1][same_session], items[1:][same_session]
        ones = np.ones(len(src), dtype=np.float64)
        self.transitions = sparse.csr_matrix((ones, (src, dst)), shape=(n_items, n_items))
        self.base = _backoff(_popularity(train, n_items), 1.0)  # counts step by 1
        return self

    def scores(self, ctx: Context) -> np.ndarray:
        if ctx.current < 0:
            return self.base
        return self.base + self.transitions.getrow(ctx.current).toarray().ravel()


class AudioSimilarity:
    """Content-based: cosine similarity of track embeddings to three query vectors.

    score = w_current * cos(current song)
          + w_session * cos(mean of the last session_window songs)
          + w_hour    * cos(mean training song at this local hour)

    Tracks without an embedding rank last.
    """

    def __init__(self, vectors: np.ndarray, has_vector: np.ndarray, config: Config):
        self.vectors = _unit_rows(vectors.astype(np.float64))
        self.has_vector = has_vector
        self.session_window = config.session_window
        self.weights = (config.w_current, config.w_session, config.w_hour)

    def fit(self, train: pd.DataFrame, n_items: int) -> AudioSimilarity:
        if len(self.vectors) != n_items:
            raise ValueError("embedding matrix does not match the catalog")
        items = train["item"].to_numpy()
        hours = train["hour"].to_numpy()
        keep = self.has_vector[items]
        self.hour_profiles = np.zeros((24, self.vectors.shape[1]))
        np.add.at(self.hour_profiles, hours[keep], self.vectors[items[keep]])
        self.hour_profiles = _unit_rows(self.hour_profiles)
        return self

    def _query(self, items: tuple[int, ...]) -> np.ndarray | None:
        idx = np.asarray([i for i in items if i >= 0 and self.has_vector[i]], dtype=np.int64)
        if len(idx) == 0:
            return None
        return _unit_rows(self.vectors[idx].mean(axis=0, keepdims=True))[0]

    def scores(self, ctx: Context) -> np.ndarray:
        queries = (
            self._query((ctx.current,)),
            self._query(ctx.session[-self.session_window:]),
            self.hour_profiles[ctx.hour] if self.hour_profiles[ctx.hour].any() else None,
        )
        s = np.zeros(len(self.vectors))
        for w, q in zip(self.weights, queries):
            if q is not None:
                s += w * (self.vectors @ q)
        s[~self.has_vector] = -np.inf
        return s


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms > 0)


def load_embeddings(path: str, catalog: pd.Index) -> tuple[np.ndarray, np.ndarray]:
    """Align an ``.npz`` of ``track_ids`` and ``vectors`` to the catalog.

    Returns the (n_items, dim) matrix, zero rows for missing tracks, and a mask of
    which tracks have a vector.
    """
    data = np.load(path, allow_pickle=False)
    pos = catalog.get_indexer(data["track_ids"].astype(str))
    found = pos >= 0
    vectors = np.zeros((len(catalog), data["vectors"].shape[1]), dtype=np.float32)
    vectors[pos[found]] = data["vectors"][found]
    has_vector = np.zeros(len(catalog), dtype=bool)
    has_vector[pos[found]] = True
    return vectors, has_vector


def build_model(name: str, config: Config, catalog: pd.Index):
    if name == "popularity":
        return Popularity()
    if name == "recent":
        return RecentRepeat(config.recent_window, config.recent_decay)
    if name == "cooccurrence":
        return CoOccurrence()
    if name == "audio":
        vectors, has_vector = load_embeddings(config.embeddings, catalog)
        return AudioSimilarity(vectors, has_vector, config)
    raise ValueError(f"unknown model {name!r}")
