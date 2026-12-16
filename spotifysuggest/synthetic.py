"""A small fake listening history in the extended-export format.

Used by the tests and for a dry run of the pipeline before real data is in place.
It has the structure the models look for: tracks belong to "styles", a session
mostly stays in one style, songs get replayed, and tracks of one style get
nearby embeddings. None of its numbers say anything about real listening.

    python -m spotifysuggest.synthetic data/synthetic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_history(
    n_tracks: int = 200,
    n_styles: int = 8,
    n_sessions: int = 300,
    seed: int = 0,
    start: str = "2024-01-01",
) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Return (play records, track ids, embeddings)."""
    rng = np.random.default_rng(seed)
    track_ids = np.array([f"t{i:05d}" for i in range(n_tracks)])
    style = rng.integers(0, n_styles, size=n_tracks)
    centers = rng.normal(size=(n_styles, 16))
    vectors = (centers[style] + 0.5 * rng.normal(size=(n_tracks, 16))).astype(np.float32)
    weight = rng.pareto(1.5, size=n_tracks) + 1.0  # a few favourites, a long tail

    records = []
    t = pd.Timestamp(start, tz="UTC")
    for _ in range(n_sessions):
        t += pd.Timedelta(hours=float(rng.uniform(2, 30)))
        mood = rng.integers(0, n_styles)
        pool = np.flatnonzero(style == mood)
        p = weight[pool] / weight[pool].sum()
        played: list[int] = []
        for _ in range(int(rng.integers(3, 15))):
            if played and rng.random() < 0.3:
                track = played[int(rng.integers(len(played)))]  # replay
            else:
                track = int(rng.choice(pool, p=p))
            skipped = bool(rng.random() < 0.1)
            ms = int(rng.integers(2_000, 20_000)) if skipped else int(rng.integers(90_000, 300_000))
            t += pd.Timedelta(milliseconds=ms)
            records.append({
                "ts": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ms_played": ms,
                "master_metadata_track_name": f"Song {track}",
                "master_metadata_album_artist_name": f"Artist {style[track]}",
                "spotify_track_uri": f"spotify:track:{track_ids[track]}",
                "skipped": skipped,
            })
            if not skipped:
                played.append(track)
    return records, track_ids, vectors


def write_history(folder: str | Path, **kwargs) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    records, track_ids, vectors = make_history(**kwargs)
    with open(folder / "Streaming_History_Audio_synthetic.json", "w") as f:
        json.dump(records, f)
    np.savez(folder / "embeddings.npz", track_ids=track_ids, vectors=vectors)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a synthetic history and embeddings.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"wrote {write_history(args.folder, seed=args.seed)}")
