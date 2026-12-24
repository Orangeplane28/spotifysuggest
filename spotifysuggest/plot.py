"""Figures from one evaluation run.

    python -m spotifysuggest.plot runs/baselines --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spotifysuggest.evaluate import session_bootstrap


def plot_hit_curve(report: dict, path: Path) -> None:
    """Hit@K for every model, against what random guessing over the catalog gets."""
    models = report["models"]
    first = next(iter(models.values()))
    ks = sorted(int(c[4:]) for c in first if c.startswith("hit@") and c[4:].isdigit())
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, m in models.items():
        ax.plot(ks, [m[f"hit@{k}"] for k in ks], marker="o", label=name)
    n = report["data"]["catalog_size"]
    ax.plot(ks, [k / n for k in ks], color="gray", ls="--", label="random")
    ax.set_xlabel("K")
    ax.set_ylabel("Hit@K")
    ax.set_xticks(ks)
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    ax.set_title(f"Next-song Hit@K ({report['data']['test_queries']} queries)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_by_target(queries: pd.DataFrame, path: Path, seed: int = 0) -> None:
    """MRR on repeat targets vs songs not played recently, with session-bootstrap CIs.

    This split is the point of the project: replaying recent songs is easy for
    behaviour-only models, so any value from audio should show on new songs.
    """
    groups = {
        "repeat": queries["repeat"],
        "new": ~queries["cold"] & ~queries["repeat"],
    }
    models = list(dict.fromkeys(queries["model"]))
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, name in enumerate(models):
        means, errs = [], [[], []]
        for mask in groups.values():
            q = queries[mask & (queries["model"] == name)]
            mean = q["rr"].mean() if len(q) else np.nan
            lo, hi = (
                session_bootstrap(
                    q["rr"].to_numpy(), q["session"].to_numpy(), 1000,
                    np.random.default_rng(seed),
                )
                if len(q) else (np.nan, np.nan)
            )
            means.append(mean)
            errs[0].append(mean - lo)
            errs[1].append(hi - mean)
        x = np.arange(len(groups)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, means, width, yerr=errs, capsize=3, label=name)
    counts = [int(m[queries["model"] == models[0]].sum()) for m in groups.values()]
    ax.set_xticks(np.arange(len(groups)), [f"{g}\n(n={c})" for g, c in zip(groups, counts)])
    ax.set_ylabel("MRR")
    ax.legend(frameon=False)
    ax.set_title("Repeats vs new songs (95% CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


HISTORY_BINS = [(0, 0, "0"), (1, 4, "1-4"), (5, 19, "5-19"), (20, None, "20+")]


def plot_by_history(queries: pd.DataFrame, path: Path, k: int = 10) -> None:
    """Hit@k against how often the current song was followed by something in training.

    The transition model can only be as good as its counts for the current song,
    so this shows where it has enough to work with.
    """
    models = list(dict.fromkeys(queries["model"]))
    labels, counts = [], []
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for lo, hi, label in HISTORY_BINS:
        upper = np.inf if hi is None else hi
        mask = queries["current_out"].between(lo, upper)
        labels.append(label)
        counts.append(int((mask & (queries["model"] == models[0])).sum()))
    x = np.arange(len(HISTORY_BINS))
    for name in models:
        q = queries[queries["model"] == name]
        rates = [
            q.loc[q["current_out"].between(lo, np.inf if hi is None else hi), f"hit@{k}"].mean()
            for lo, hi, _ in HISTORY_BINS
        ]
        ax.plot(x, rates, marker="o", label=name)
    ax.set_xticks(x, [f"{lab}\n(n={c})" for lab, c in zip(labels, counts)])
    ax.set_xlabel("training transitions out of the current song")
    ax.set_ylabel(f"Hit@{k}")
    ax.set_ylim(0, None)
    ax.legend(frameon=False)
    ax.set_title(f"Hit@{k} by how well the current song is known")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_over_time(queries: pd.DataFrame, path: Path, k: int = 10) -> None:
    """Per test month: share of plays outside the catalog, and Hit@k per model.

    Models are fit once on the training period, so this shows how fast that
    knowledge goes stale as new music comes in.
    """
    models = list(dict.fromkeys(queries["model"]))
    first = queries[queries["model"] == models[0]]
    months = sorted(first["month"].unique())
    cold = first.groupby("month")["cold"].mean().reindex(months)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6, 5), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 2]})
    x = np.arange(len(months))
    top.bar(x, cold.to_numpy(), color="gray")
    top.set_ylabel("never heard\nin training")
    top.set_ylim(0, 1)
    for name in models:
        q = queries[queries["model"] == name]
        bottom.plot(x, q.groupby("month")[f"hit@{k}"].mean().reindex(months), marker=".",
                    label=name)
    bottom.set_ylabel(f"Hit@{k}")
    bottom.set_ylim(0, None)
    bottom.legend(frameon=False)
    step = max(1, len(months) // 6)
    bottom.set_xticks(x[::step], months[::step])
    top.set_title("Test period, month by month")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot one evaluation run.")
    parser.add_argument("run", type=Path, help="folder written by spotifysuggest.evaluate")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.loads((args.run / "metrics.json").read_text())
    queries = pd.read_csv(args.run / "queries.csv")
    plot_hit_curve(report, args.out / "hit_at_k.png")
    plot_by_target(queries, args.out / "by_target.png")
    plot_by_history(queries, args.out / "by_history.png")
    plot_over_time(queries, args.out / "over_time.png")
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
