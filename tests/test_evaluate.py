import json

import pandas as pd

from spotifysuggest.config import Config
from spotifysuggest.evaluate import iter_queries, run
from spotifysuggest.synthetic import write_history


def test_iter_queries_only_test_listens_with_a_predecessor():
    listens = pd.DataFrame({
        "item": [0, 1, 2, 3, -1, 4],
        "session": [0, 0, 1, 2, 2, 2],
        "hour": [1, 2, 3, 4, 5, 6],
    })
    out = list(iter_queries(listens, n_train=3, history=2))
    # Position 3 starts a session: not a query. Positions 4 and 5 are.
    assert [j for j, _ in out] == [4, 5]
    _, c = out[1]
    assert c.current == -1
    assert c.session == (3, -1)
    assert c.recent == (3, -1)
    assert c.hour == 6


def test_run_end_to_end(tmp_path):
    data = write_history(tmp_path / "data", n_sessions=120, seed=1)
    config = Config(
        history_dir=str(data),
        models=("popularity", "recent", "cooccurrence", "audio"),
        embeddings=str(data / "embeddings.npz"),
        bootstrap=200,
    )
    summary = run(config, tmp_path / "run")
    report = json.loads((tmp_path / "run" / "metrics.json").read_text())
    queries = pd.read_csv(tmp_path / "run" / "queries.csv")

    assert report["data"]["test_queries"] > 0
    assert len(queries) == report["data"]["test_queries"] * len(config.models)
    assert (queries.loc[queries["cold"], "rr"] == 0).all()
    for m in summary.values():
        lo, hi = m["rr_ci95"]
        assert 0 <= lo <= m["rr"] <= hi <= 1
        assert m["hit@1"] <= m["hit@5"] <= m["hit@10"] <= m["hit@20"]

    again = run(config, tmp_path / "run2")
    assert again == summary  # deterministic, bootstrap included
