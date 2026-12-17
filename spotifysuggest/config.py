"""Experiment configuration: one frozen dataclass, loaded from YAML."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

MODEL_NAMES = ("popularity", "recent", "cooccurrence", "audio")


@dataclass(frozen=True)
class Config:
    # Data
    history_dir: str = "data/raw"  # folder with the Spotify JSON export
    timezone: str = "UTC"  # Spotify stores UTC; hour-of-day features use this zone
    session_gap_min: int = 30  # a longer pause between plays starts a new session
    min_ms_played: int = 30_000  # shorter plays count as skips and are dropped

    # Split
    test_fraction: float = 0.2  # last fraction of listens (by time) held out

    # Models
    models: tuple[str, ...] = ("popularity", "recent", "cooccurrence")
    recent_window: int = 50  # past listens the recent-repeat model looks at
    recent_decay: float = 0.9  # weight of a listen k plays ago is decay**k
    session_window: int = 10  # listens averaged into the audio session vector
    w_current: float = 0.5  # audio model: similarity to the current song
    w_session: float = 0.3  # audio model: similarity to the session mean
    w_hour: float = 0.2  # audio model: similarity to this hour's mean song
    embeddings: str | None = None  # .npz with track_ids and vectors, needed by "audio"

    # Evaluation
    k_values: tuple[int, ...] = (1, 5, 10, 20)
    bootstrap: int = 1000  # session-level bootstrap resamples for the CIs
    seed: int = 0

    def __post_init__(self) -> None:
        # YAML gives lists; keep the dataclass hashable and immutable.
        object.__setattr__(self, "models", tuple(self.models))
        object.__setattr__(self, "k_values", tuple(sorted(self.k_values)))
        unknown = set(self.models) - set(MODEL_NAMES)
        if unknown:
            raise ValueError(f"unknown models {sorted(unknown)}, choose from {MODEL_NAMES}")
        if "audio" in self.models and not self.embeddings:
            raise ValueError("the audio model needs an embeddings file")
        if not self.k_values or self.k_values[0] < 1:
            raise ValueError("k_values must be positive integers")
        if not 0.0 < self.test_fraction < 1.0:
            raise ValueError("test_fraction must be in (0, 1)")
        if not 0.0 < self.recent_decay <= 1.0:
            raise ValueError("recent_decay must be in (0, 1]")
        if min(self.w_current, self.w_session, self.w_hour) < 0:
            raise ValueError("audio weights must be non-negative")

    def replace(self, **changes) -> Config:
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["models"] = list(self.models)
        d["k_values"] = list(self.k_values)
        return d


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Build a Config from defaults, then a YAML file, then explicit overrides."""
    values: dict = {}
    if path is not None:
        with open(path) as f:
            values.update(yaml.safe_load(f) or {})
    values.update(overrides or {})

    known = {f.name for f in dataclasses.fields(Config)}
    unknown = set(values) - known
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    return Config(**values)


def parse_override(text: str) -> tuple[str, object]:
    """Parse a CLI override like 'test_fraction=0.1' or 'models=[popularity,recent]'.

    The value goes through YAML so numbers, booleans and lists get their natural types.
    """
    key, sep, raw = text.partition("=")
    if not sep or not key:
        raise ValueError(f"override must look like key=value, got {text!r}")
    value = yaml.safe_load(raw)
    if isinstance(value, str):
        # YAML 1.1 reads '1e-4' (no decimal point) as a string.
        try:
            value = float(value)
        except ValueError:
            pass
    return key.strip(), value


def save_config(config: Config, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(config.to_dict(), f, sort_keys=False)
