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
    print(f"wrote figures to {args.out}")


if __name__ == "__main__":
    main()
