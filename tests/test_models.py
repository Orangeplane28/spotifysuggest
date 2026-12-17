import numpy as np
import pandas as pd
import pytest

from spotifysuggest.config import Config
from spotifysuggest.models import (
    AudioSimilarity,
    Context,
    CoOccurrence,
    Popularity,
    RecentRepeat,
    load_embeddings,
)


def train_frame(items, sessions, hours=None):
    return pd.DataFrame({
        "item": items,
        "session": sessions,
        "hour": hours if hours is not None else [0] * len(items),
    })


def ctx(current=-1, session=(), recent=(), hour=0):
    return Context(current=current, session=tuple(session), recent=tuple(recent), hour=hour)


def test_popularity_counts():
    m = Popularity().fit(train_frame([0, 1, 1, 2, 1], [0] * 5), n_items=4)
    assert m.scores(ctx()).tolist() == [1, 3, 1, 0]


def test_recent_repeat_by_hand():
    m = RecentRepeat(window=3, decay=0.5).fit(train_frame([3, 3, 3], [0, 0, 0]), n_items=4)
    s = m.scores(ctx(recent=(0, 1, 2, 1)))  # window keeps (1, 2, 1): ages 2, 1, 0
    # Backoff for the only played track (3) is 0.5 * smallest step 0.5**2 = 0.125.
    assert s.tolist() == pytest.approx([0.0, 1.0 + 0.25, 0.5, 0.125])
    assert s[1] > s[2] > s[3] > s[0]  # 3 was never recent but is popular, so it beats 0


def test_recent_repeat_ignores_out_of_catalog():
    m = RecentRepeat(window=5, decay=0.9).fit(train_frame([0], [0]), n_items=2)
    s = m.scores(ctx(recent=(-1, -1)))
    assert np.all(np.isfinite(s))


def test_cooccurrence_counts_within_sessions_only():
    # Session 0: 0 -> 1 -> 0 -> 1. Session 1: 2 -> 2. The 1 -> 2 boundary is not a transition.
    train = train_frame([0, 1, 0, 1, 2, 2], [0, 0, 0, 0, 1, 1])
    m = CoOccurrence().fit(train, n_items=3)
    assert m.transitions.toarray().tolist() == [[0, 2, 0], [1, 0, 0], [0, 0, 1]]
    s = m.scores(ctx(current=0))
    assert np.argmax(s) == 1
    # Unknown current: falls back to popularity order (1 and 2 tie on count, 0 too).
    assert np.allclose(m.scores(ctx(current=-1)), m.base)


def test_audio_ranks_similar_first_and_missing_last():
    vectors = np.array([[1, 0], [0.9, 0.1], [0, 1], [0, 0]], dtype=np.float32)
    has = np.array([True, True, True, False])
    config = Config(w_current=1.0, w_session=0.0, w_hour=0.0)
    m = AudioSimilarity(vectors, has, config).fit(train_frame([0, 2], [0, 0]), n_items=4)
    s = m.scores(ctx(current=0, session=(0,)))
    assert list(np.argsort(-s)) == [0, 1, 2, 3]
    assert s[3] == -np.inf


def test_audio_hour_profile_uses_train_hours():
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    config = Config(w_current=0.0, w_session=0.0, w_hour=1.0)
    train = train_frame([0, 0, 1], [0, 0, 1], hours=[8, 8, 22])
    m = AudioSimilarity(vectors, np.array([True, True]), config).fit(train, n_items=2)
    assert np.argmax(m.scores(ctx(hour=8))) == 0
    assert np.argmax(m.scores(ctx(hour=22))) == 1
    assert np.all(m.scores(ctx(hour=3)) == 0)  # no listens at 3am: no signal, all tied


def test_load_embeddings_aligns_to_catalog(tmp_path):
    path = tmp_path / "e.npz"
    np.savez(path, track_ids=np.array(["b", "zz"]), vectors=np.array([[1.0, 2.0], [3.0, 4.0]]))
    vectors, has = load_embeddings(str(path), pd.Index(["a", "b"]))
    assert has.tolist() == [False, True]
    assert vectors.tolist() == [[0, 0], [1, 2]]
