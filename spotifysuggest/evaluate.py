"""Offline next-song evaluation and command-line entry point.

Task: for every test listen that has an earlier listen in the same session,
rank the whole catalog given what came before and see where the true next song
lands. Models are fit on the training period only; the context of a test query
may use any earlier listen, since a live system would have seen those too.

Example:
    python -m spotifysuggest.evaluate --config configs/default.yaml --out runs/baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma

from spotifysuggest.config import Config, load_config, parse_override, save_config
from spotifysuggest.data import (
    build_catalog,
    chronological_split,
    encode,
    load_history,
    prepare_listens,
)
from spotifysuggest.models import Context, build_model

EULER_GAMMA = 0.5772156649015329


def _harmonic(n: np.ndarray | float) -> np.ndarray | float:
    """H(n) = 1 + 1/2 + ... + 1/n, valid for real n >= 0."""
    return digamma(np.asarray(n, dtype=np.float64) + 1.0) + EULER_GAMMA


def tie_aware_metrics(greater: int, ties: int, k_values: tuple[int, ...]) -> dict[str, float]:
    """Expected metrics when the target shares its score with ``ties`` other tracks.

    The target's position is uniform over greater+1 ... greater+ties+1, which is
    what random tie-breaking gives. Without this, a model that scores everything
    zero could look perfect or useless depending on sort order.
    """
    first, last = greater + 1, greater + ties + 1
    n = ties + 1
    out = {"rr": float((_harmonic(last) - _harmonic(first - 1)) / n)}
    for k in k_values:
        hit_positions = np.arange(first, min(last, k) + 1)
        out[f"hit@{k}"] = len(hit_positions) / n
        out[f"ndcg@{k}"] = float(np.sum(1.0 / np.log2(hit_positions + 1)) / n)
    return out


def miss_metrics(k_values: tuple[int, ...]) -> dict[str, float]:
    """A target outside the catalog cannot be recommended: every metric is zero."""
    out = {"rr": 0.0}
    for k in k_values:
        out[f"hit@{k}"] = 0.0
        out[f"ndcg@{k}"] = 0.0
    return out


def iter_queries(listens: pd.DataFrame, n_train: int, history: int):
    """Yield (position, Context) for each test listen preceded by one in its session.

    ``listens`` is train followed by test, in time order, with an ``item`` column.
    """
    items = listens["item"].to_numpy()
    sessions = listens["session"].to_numpy()
    hours = listens["hour"].to_numpy()
    session_start = 0
    for j in range(1, len(listens)):
        if sessions[j] != sessions[j - 1]:
            session_start = j
            continue
        if j < n_train:
            continue
        yield j, Context(
            current=int(items[j - 1]),
            session=tuple(items[session_start:j].tolist()),
            recent=tuple(items[max(0, j - history):j].tolist()),
            hour=int(hours[j]),
        )


def evaluate(config: Config, listens: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit every configured model and score every test query.

    Returns one row per (query, model) and a dict describing the data.
    """
    train, test = chronological_split(listens, config.test_fraction)
    catalog = build_catalog(train)
    train, test = encode(train, catalog), encode(test, catalog)
    models = {name: build_model(name, config, catalog).fit(train, len(catalog))
              for name in config.models}

    # How many times each song was followed by another in a training session:
    # how much the transition model knows about a given current song.
    items, sessions = train["item"].to_numpy(), train["session"].to_numpy()
    out_counts = np.bincount(items[:-1][sessions[1:] == sessions[:-1]], minlength=len(catalog))

    everything = pd.concat([train, test], ignore_index=True)
    history = max(config.recent_window, config.session_window)
    rows = []
    for j, ctx in iter_queries(everything, len(train), history):
        target = int(everything["item"].iat[j])
        base = {
            "query": j,
            "session": int(everything["session"].iat[j]),
            "track_id": everything["track_id"].iat[j],
            "cold": target < 0,
            "repeat": target >= 0 and target in ctx.recent[-config.recent_window:],
            "month": everything["ts"].iat[j].strftime("%Y-%m"),
            "current_out": int(out_counts[ctx.current]) if ctx.current >= 0 else 0,
        }
        for name, model in models.items():
            if target < 0:
                metrics = miss_metrics(config.k_values)
            else:
                s = model.scores(ctx)
                greater = int(np.sum(s > s[target]))
                ties = int(np.sum(s == s[target])) - 1
                metrics = tie_aware_metrics(greater, ties, config.k_values)
            rows.append({**base, "model": name, **metrics})

    if not rows:
        raise ValueError("no test queries: the test period has no session with two listens")
    queries = pd.DataFrame(rows)
    info = {
        "train_listens": len(train),
        "test_listens": len(test),
        "test_queries": int(queries["query"].nunique()),
        "test_sessions": int(queries["session"].nunique()),
        "catalog_size": len(catalog),
        "cold_target_share": float(queries.drop_duplicates("query")["cold"].mean()),
        "repeat_target_share": float(queries.drop_duplicates("query")["repeat"].mean()),
        "train_period": [str(train["ts"].min()), str(train["ts"].max())],
        "test_period": [str(test["ts"].min()), str(test["ts"].max())],
    }
    if "audio" in models:
        info["audio_coverage"] = float(models["audio"].has_vector.mean())
    return queries, info


def session_bootstrap(
    values: np.ndarray, sessions: np.ndarray, n_resamples: int, rng: np.random.Generator
) -> tuple[float, float]:
    """95% CI of a per-query mean, resampling whole sessions.

    Queries in one session are strongly correlated, so resampling them one by one
    would make the interval too narrow.
    """
    codes, uniq = pd.factorize(sessions)
    sums = np.bincount(codes, weights=values, minlength=len(uniq))
    counts = np.bincount(codes, minlength=len(uniq))
    picks = rng.integers(0, len(uniq), size=(n_resamples, len(uniq)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(queries: pd.DataFrame, config: Config) -> dict:
    metric_cols = [c for c in queries.columns if c == "rr" or "@" in c]
    k_main = 10 if 10 in config.k_values else config.k_values[-1]
    summary = {}
    for name in config.models:
        q = queries[queries["model"] == name]
        rng = np.random.default_rng(config.seed)
        entry = {c: float(q[c].mean()) for c in metric_cols}
        for c in ("rr", f"hit@{k_main}"):
            entry[f"{c}_ci95"] = session_bootstrap(
                q[c].to_numpy(), q["session"].to_numpy(), config.bootstrap, rng
            )
        # Repeats are where the recent baseline is strong; new songs (in the catalog
        # but not played in the last recent_window listens) are where audio could help.
        groups = {
            "warm": ~q["cold"],
            "repeat": q["repeat"],
            "new": ~q["cold"] & ~q["repeat"],
        }
        for group, mask in groups.items():
            n = int(mask.sum())
            entry[group] = {c: float(q.loc[mask, c].mean()) if n else None for c in metric_cols}
            entry[group]["queries"] = n
        summary[name] = entry
    return summary


def markdown_table(summary: dict, config: Config) -> str:
    k_main = 10 if 10 in config.k_values else config.k_values[-1]
    hits = [f"Hit@{k}" for k in config.k_values]
    header = ["Model", "MRR (95% CI)", *hits, f"NDCG@{k_main}"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, m in summary.items():
        lo, hi = m["rr_ci95"]
        cells = [name, f"{m['rr']:.3f} ({lo:.3f}-{hi:.3f})"]
        cells += [f"{m[f'hit@{k}']:.3f}" for k in config.k_values]
        cells.append(f"{m[f'ndcg@{k_main}']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run(config: Config, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, out_dir / "config.yaml")

    events = load_history(config.history_dir)
    listens = prepare_listens(
        events, config.timezone, config.session_gap_min, config.min_ms_played
    )
    queries, info = evaluate(config, listens)
    summary = summarize(queries, config)

    queries.to_csv(out_dir / "queries.csv", index=False)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"data": info, "models": summary}, f, indent=2)
    table = markdown_table(summary, config)
    (out_dir / "metrics.md").write_text(table)
    print(json.dumps(info, indent=2))
    print(table)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--history", default=None, help="folder with the Spotify JSON export")
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE",
        help="override any config field, e.g. --set test_fraction=0.1",
    )
    args = parser.parse_args()
    overrides = dict(parse_override(s) for s in args.set)
    if args.history is not None:
        overrides["history_dir"] = args.history
    run(load_config(args.config, overrides), args.out)


if __name__ == "__main__":
    main()
