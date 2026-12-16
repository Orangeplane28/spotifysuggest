"""Load a Spotify streaming-history export and turn it into sessions of listens.

Two export formats exist and both are JSON:

- Extended streaming history (``Streaming_History_Audio_*.json``): one record per
  play with ``ts``, ``ms_played``, ``spotify_track_uri``, ``skipped`` and more.
- Account data (``StreamingHistory_music_*.json``): only ``endTime``,
  ``artistName``, ``trackName`` and ``msPlayed``. There is no track URI, so a track
  is identified by artist and title.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["ts", "track_id", "artist", "track", "ms_played", "skipped"]


def _extended_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records)
    df = df[df["spotify_track_uri"].notna()]  # podcasts and audiobooks have no track URI
    skipped = df["skipped"] if "skipped" in df else pd.Series(False, index=df.index)
    return pd.DataFrame({
        "ts": pd.to_datetime(df["ts"], utc=True),
        "track_id": df["spotify_track_uri"].str.removeprefix("spotify:track:"),
        "artist": df["master_metadata_album_artist_name"],
        "track": df["master_metadata_track_name"],
        "ms_played": df["ms_played"].astype("int64"),
        "skipped": skipped.astype("boolean").fillna(False).astype(bool),
    })


def _account_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records)
    return pd.DataFrame({
        "ts": pd.to_datetime(df["endTime"], utc=True),
        "track_id": df["artistName"] + " - " + df["trackName"],
        "artist": df["artistName"],
        "track": df["trackName"],
        "ms_played": df["msPlayed"].astype("int64"),
        "skipped": False,
    })


def load_history(folder: str | Path) -> pd.DataFrame:
    """Read every play record under ``folder`` into one DataFrame sorted by time.

    JSON files that are not play histories (the export also has playlists,
    library and so on) are ignored.
    """
    frames = []
    for path in sorted(Path(folder).rglob("*.json")):
        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if not isinstance(records, list) or not records or not isinstance(records[0], dict):
            continue
        if "ts" in records[0] and "spotify_track_uri" in records[0]:
            frames.append(_extended_frame(records))
        elif "endTime" in records[0] and "trackName" in records[0]:
            frames.append(_account_frame(records))
    if not frames:
        raise FileNotFoundError(f"no Spotify play history JSON found under {folder}")
    events = pd.concat(frames, ignore_index=True)[COLUMNS]
    # Overlapping exports can contain the same play twice.
    events = events.drop_duplicates(["ts", "track_id"])
    return events.sort_values("ts", kind="stable").reset_index(drop=True)


def prepare_listens(
    events: pd.DataFrame, timezone: str, session_gap_min: int, min_ms_played: int
) -> pd.DataFrame:
    """Assign sessions, add the local hour, then drop skips.

    Sessions are cut on all plays, before skips are removed, so that a run of
    skipped songs does not look like a pause in listening.
    """
    events = events.sort_values("ts", kind="stable").reset_index(drop=True)
    gap = events["ts"].diff() > pd.Timedelta(minutes=session_gap_min)
    events = events.assign(
        session=gap.cumsum().astype("int64"),
        hour=events["ts"].dt.tz_convert(timezone).dt.hour.astype("int64"),
    )
    skip = events["skipped"] | (events["ms_played"] < min_ms_played)
    return events[~skip].reset_index(drop=True)


def chronological_split(
    listens: pd.DataFrame, test_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the last ``test_fraction`` of listens, keeping sessions whole.

    The cut is a point in time. A session belongs to the side its first listen
    falls on, so no session is split between train and test.
    """
    cut = listens["ts"].quantile(1.0 - test_fraction)
    session_start = listens.groupby("session")["ts"].transform("min")
    is_test = session_start >= cut
    return listens[~is_test].reset_index(drop=True), listens[is_test].reset_index(drop=True)


def build_catalog(train: pd.DataFrame) -> pd.Index:
    """Candidate tracks: everything listened to in the training period.

    Building it from train only matters. A catalog of the whole history would let
    every model rank only songs the user is going to play.
    """
    return pd.Index(np.sort(train["track_id"].unique()), name="track_id")


def encode(listens: pd.DataFrame, catalog: pd.Index) -> pd.DataFrame:
    """Add an ``item`` column: catalog position, or -1 for tracks outside it."""
    return listens.assign(item=catalog.get_indexer(listens["track_id"]).astype("int64"))
