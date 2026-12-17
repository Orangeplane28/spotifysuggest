import json

import pandas as pd
import pytest

from spotifysuggest.data import (
    build_catalog,
    chronological_split,
    encode,
    load_history,
    prepare_listens,
)


def play(ts, track, ms=200_000, skipped=False):
    return {
        "ts": ts,
        "ms_played": ms,
        "master_metadata_track_name": f"Song {track}",
        "master_metadata_album_artist_name": "Artist",
        "spotify_track_uri": f"spotify:track:{track}",
        "skipped": skipped,
    }


def events_frame(rows):
    """rows: (minute offset, track, ms_played, skipped)."""
    t0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")
    return pd.DataFrame({
        "ts": [t0 + pd.Timedelta(minutes=m) for m, *_ in rows],
        "track_id": [r[1] for r in rows],
        "artist": "A",
        "track": "T",
        "ms_played": [r[2] for r in rows],
        "skipped": [r[3] for r in rows],
    })


def test_load_extended_export(tmp_path):
    records = [
        play("2024-01-01T10:05:00Z", "b"),
        play("2024-01-01T10:00:00Z", "a", skipped=None),
        {k: v for k, v in play("2024-01-01T10:10:00Z", "c").items() if k != "skipped"},
        {**play("2024-01-01T11:00:00Z", "x"), "spotify_track_uri": None},  # podcast
    ]
    (tmp_path / "Streaming_History_Audio_2024.json").write_text(json.dumps(records))
    (tmp_path / "Playlist1.json").write_text(json.dumps({"playlists": []}))  # ignored
    events = load_history(tmp_path)
    assert events["track_id"].tolist() == ["a", "b", "c"]  # sorted by time, podcast gone
    assert events["skipped"].tolist() == [False] * 3  # null or missing skip -> False
    assert str(events["ts"].dt.tz) == "UTC"


def test_load_account_export_and_dedup(tmp_path):
    rec = {"endTime": "2024-01-01 10:00", "artistName": "A", "trackName": "T", "msPlayed": 1000}
    (tmp_path / "StreamingHistory_music_0.json").write_text(json.dumps([rec]))
    (tmp_path / "StreamingHistory_music_1.json").write_text(json.dumps([rec]))
    events = load_history(tmp_path)
    assert len(events) == 1
    assert events["track_id"].iat[0] == "A - T"


def test_load_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_history(tmp_path)


def test_sessions_cut_on_gap_before_dropping_skips():
    events = events_frame([
        (0, "a", 200_000, False),
        (20, "b", 5_000, False),   # short play: dropped, but it bridges the gap
        (40, "c", 200_000, False),
        (100, "d", 200_000, True),  # explicit skip: dropped
        (101, "e", 200_000, False),
    ])
    listens = prepare_listens(events, "UTC", session_gap_min=30, min_ms_played=30_000)
    assert listens["track_id"].tolist() == ["a", "c", "e"]
    s = listens["session"].tolist()
    assert s[0] == s[1] != s[2]


def test_local_hour():
    events = events_frame([(0, "a", 200_000, False)])  # 00:00 UTC
    listens = prepare_listens(events, "America/Sao_Paulo", 30, 30_000)
    assert listens["hour"].iat[0] == 21  # UTC-3


def test_split_keeps_sessions_whole_and_ordered():
    # Two sessions of 5 listens; a 50% cut by time falls inside neither boundary
    # cleanly, but each session must land on one side.
    rows = [(m, f"t{m}", 200_000, False) for m in range(5)]
    rows += [(m, f"t{m}", 200_000, False) for m in range(100, 103)]
    listens = prepare_listens(events_frame(rows), "UTC", 30, 30_000)
    train, test = chronological_split(listens, test_fraction=0.5)
    assert set(train["session"]).isdisjoint(test["session"])
    assert len(train) + len(test) == len(listens)
    assert train["ts"].max() < test["ts"].min()


def test_catalog_is_train_only():
    train = pd.DataFrame({"track_id": ["b", "a", "b"]})
    test = pd.DataFrame({"track_id": ["a", "z"]})
    catalog = build_catalog(train)
    assert catalog.tolist() == ["a", "b"]
    assert encode(test, catalog)["item"].tolist() == [0, -1]
