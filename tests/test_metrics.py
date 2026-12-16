import math

import numpy as np
import pytest

from spotifysuggest.evaluate import _harmonic, miss_metrics, session_bootstrap, tie_aware_metrics


def test_harmonic():
    assert _harmonic(0) == pytest.approx(0.0, abs=1e-12)
    assert _harmonic(4) == pytest.approx(1 + 1 / 2 + 1 / 3 + 1 / 4)


@pytest.mark.parametrize("rank", [1, 2, 7, 30])
def test_no_ties_matches_plain_rank(rank):
    m = tie_aware_metrics(greater=rank - 1, ties=0, k_values=(1, 5, 10))
    assert m["rr"] == pytest.approx(1 / rank)
    for k in (1, 5, 10):
        assert m[f"hit@{k}"] == (1.0 if rank <= k else 0.0)
        expected = 1 / math.log2(rank + 1) if rank <= k else 0.0
        assert m[f"ndcg@{k}"] == pytest.approx(expected)


def test_all_tied_is_random_guessing():
    n = 100  # target tied with 99 others, nothing above
    m = tie_aware_metrics(greater=0, ties=n - 1, k_values=(10,))
    assert m["hit@10"] == pytest.approx(10 / n)
    assert m["rr"] == pytest.approx(sum(1 / p for p in range(1, n + 1)) / n)


def test_partial_tie_by_hand():
    # Positions 3, 4 or 5 with equal chance.
    m = tie_aware_metrics(greater=2, ties=2, k_values=(4,))
    assert m["hit@4"] == pytest.approx(2 / 3)
    assert m["rr"] == pytest.approx((1 / 3 + 1 / 4 + 1 / 5) / 3)
    assert m["ndcg@4"] == pytest.approx((1 / math.log2(4) + 1 / math.log2(5)) / 3)


def test_miss_is_zero():
    assert set(miss_metrics((1, 10)).values()) == {0.0}


def test_bootstrap_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.random(500)
    sessions = np.repeat(np.arange(50), 10)
    lo, hi = session_bootstrap(values, sessions, 2000, np.random.default_rng(1))
    assert lo < values.mean() < hi
    assert hi - lo < 0.2
