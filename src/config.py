"""
config.py
---------
Central configuration for the spotifysuggest project.

All file paths, hyperparameters, and runtime flags live here so that
every other module can import a single source of truth.  Edit this file
(or override values via environment variables) instead of scattering
magic strings throughout the codebase.

TODO: Replace hard-coded defaults with a proper config-file loader
      (e.g. TOML / YAML / dotenv) once the project matures.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------

# Project root is one level above this file (src/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
FEATURES_DIR: Path = DATA_DIR / "features"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"

# ---------------------------------------------------------------------------
# Raw input file naming conventions
# NOTE: Spotify's "Extended Streaming History" export uses files named
#       "Streaming_History_Audio_<year>_<n>.json" by default.
#       If you are using a different export format (e.g. a manually assembled
#       CSV), adjust SPOTIFY_RAW_GLOB to match your actual filenames.
# ---------------------------------------------------------------------------

SPOTIFY_RAW_GLOB: str = "*.csv"       # TODO: update once actual export format is confirmed
SPOTIFY_RAW_ENCODING: str = "utf-8"

# ---------------------------------------------------------------------------
# Processed / Parquet file names
# ---------------------------------------------------------------------------

LISTENING_EVENTS_PARQUET: Path = PROCESSED_DIR / "listening_events.parquet"
TRACKS_PARQUET: Path = PROCESSED_DIR / "tracks.parquet"
EMBEDDINGS_PARQUET: Path = FEATURES_DIR / "openl3_embeddings.parquet"
SONG_VECTORS_PARQUET: Path = FEATURES_DIR / "song_vectors.parquet"
TEMPORAL_PROFILES_PARQUET: Path = FEATURES_DIR / "temporal_profiles.parquet"

# ---------------------------------------------------------------------------
# OpenL3 embedding settings
# TODO: Tune content_type, embedding_size, and hop_size after initial
#       experiments to find the best trade-off between quality and speed.
# ---------------------------------------------------------------------------

OPENL3_CONTENT_TYPE: str = "music"          # "music" or "env"
OPENL3_EMBEDDING_SIZE: int = 512            # 512 or 6144
OPENL3_HOP_SIZE: float = 0.5               # seconds between embedding frames
OPENL3_SAMPLE_RATE: int = 22050            # Hz; OpenL3 resamples internally

# ---------------------------------------------------------------------------
# Audio preview / download settings
# NOTE: Spotify API provides 30-second preview URLs for most tracks.
#       Adjust PREVIEW_DURATION_S if using full-track audio.
# ---------------------------------------------------------------------------

PREVIEW_DURATION_S: float = 30.0
AUDIO_CACHE_DIR: Path = DATA_DIR / "audio_cache"   # local MP3 / WAV cache

# ---------------------------------------------------------------------------
# Recommendation / ranking settings
# ---------------------------------------------------------------------------

CANDIDATE_POOL_SIZE: int = 500   # number of songs to rank per query
TOP_K_VALUES: list[int] = [1, 5, 10, 20]  # K values for Recall@K

# Scoring weights (must sum to 1.0)
# TODO: Learn these weights from data instead of hard-coding them.
WEIGHT_CURRENT_SONG: float = 0.50
WEIGHT_SESSION_CONTEXT: float = 0.30
WEIGHT_TEMPORAL_PROFILE: float = 0.20

# ---------------------------------------------------------------------------
# Temporal / session settings
# ---------------------------------------------------------------------------

SESSION_GAP_MINUTES: int = 30   # gap that splits two listening sessions
RECENT_SESSION_WINDOW: int = 10  # number of recent tracks to include in session context
HOUR_BINS: int = 24              # granularity for time-of-day profiles (1 = hourly)

# ---------------------------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------------------------

EVAL_MIN_HISTORY_LENGTH: int = 5   # minimum events before a user is included in eval
CHRONOLOGICAL_SPLIT_RATIO: float = 0.8  # train / test split by time

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

RANDOM_SEED: int = 42
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
