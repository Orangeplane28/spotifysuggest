# spotifysuggest

**Context-Aware Next-Song Recommendation Using OpenL3 Audio Embeddings and Spotify Listening History**

---

## Goal

`spotifysuggest` is a personalized music recommendation system that predicts
the next best song after the current one by combining **what a song actually
sounds like** with **your personal listening context**.

Rather than relying on popularity signals or simple genre metadata, the system
represents each song as a dense audio embedding derived directly from the
audio waveform using OpenL3.  These embeddings are joined with three layers of
personal listening context:

1. **Current-song similarity** — recommend songs that sound like what you are
   playing right now.
2. **Recent-session context** — recommend songs that fit the mood of your
   current listening session.
3. **Time-of-day preference** — recommend songs that match what you tend to
   listen to at this hour.

---

## Why OpenL3?

[OpenL3](https://github.com/marl/openl3) (Open L3-Net) is a deep audio
embedding model trained on self-supervised audio-visual correspondence.  Given
a short audio segment it returns a dense vector that encodes the sonic
character of the track — timbre, texture, rhythm — without any labelled
training data.

Compared to alternatives:

| Approach | Limitation |
|---|---|
| Spotify audio features API | High-level scalars (energy, valence, tempo); captures less sonic nuance |
| MFCC / spectral features | Hand-crafted; miss high-level timbral patterns |
| Genre / tag metadata | Coarse; misses within-genre variation |
| **OpenL3 embeddings** | Learned from audio itself; rich, continuous representation |

OpenL3 is open-source, runs locally (no API quota), and works on any audio
file or preview clip.

---

## Why PyArrow + Parquet?

Raw Spotify exports are CSV files.  The pipeline converts them to
[Apache Parquet](https://parquet.apache.org/) at the first stage and keeps all
intermediate datasets in Parquet throughout.

Benefits:

- **Columnar storage** — analytical reads (filtering, aggregation) touch only
  the columns they need, which is significantly faster than CSV row scans.
- **Strong typing** — column schemas are encoded in the file, catching
  data-quality issues early.
- **Compression** — repeated string values (track URIs, artist names) are
  dictionary-encoded automatically, reducing on-disk size.
- **Ecosystem interoperability** — Parquet is natively supported by pandas,
  PyArrow, DuckDB, Apache Spark, and most data-warehouse tools.

[PyArrow](https://arrow.apache.org/docs/python/) is used as the read/write
backend for all Parquet I/O, providing a zero-copy bridge between Arrow
in-memory tables and pandas DataFrames.

---

## Why Docker?

The Docker setup ensures:

- **Reproducibility** — all system-level dependencies (libsndfile, ffmpeg) and
  Python packages are pinned and installed into a known-good container image.
- **Portability** — runs identically on a developer laptop, a Linux server,
  or a CI runner.
- **Isolation** — the pipeline cannot accidentally pick up conflicting system
  libraries.
- **Ease of onboarding** — a collaborator only needs Docker to run the full
  pipeline.

The `Dockerfile` and `docker-compose.yml` in this repository are
development-oriented starters.  Production hardening (multi-stage build,
non-root user, resource limits, GPU reservation) is noted as TODO items.

---

## Planned Data Flow

```
data/raw/*.csv
      │
      │  Stage 1 — convert_to_parquet.py
      │  Read raw Spotify CSV(s), normalise columns, parse timestamps
      ▼
data/processed/listening_events.parquet
      │
      │  Stage 2 — preprocess_listening.py
      │  Clean events, assign session IDs, add time features,
      │  extract unique track catalogue
      ├──────────────────────────────► data/processed/tracks.parquet
      ▼
data/processed/listening_events.parquet  (enriched)
      │
      │  Stage 3 — extract_openl3_embeddings.py
      │  Load audio files from data/audio_cache/,
      │  run OpenL3 inference, mean-pool frames → single vector per track
      ▼
data/features/openl3_embeddings.parquet
      │
      │  Stage 4 — build_song_vectors.py
      │  Join embeddings + optional Spotify audio features,
      │  (optionally) reduce dimensionality, L2-normalise
      ▼
data/features/song_vectors.parquet
      │
      │  Stage 5 — build_temporal_profiles.py
      │  For each (user, hour_bin): mean of song vectors for plays in that bin
      ▼
data/features/temporal_profiles.parquet
      │
      ├── recommender.py        (query-time: score & rank candidates)
      └── evaluate.py           (offline: chronological next-song ranking)
            │
            ▼
      outputs/metrics/metrics.json
      outputs/figures/*.png
```

---

## Planned Modeling Approach

### Representation

Each song is represented by an L2-normalised dense vector of dimension 512
(configurable) produced by averaging OpenL3 frame embeddings over the first
30 seconds of audio.

### Query context

At recommendation time the system builds three query vectors:

| Signal | How constructed |
|---|---|
| Current song | Look up the current song's vector in `song_vectors.parquet` |
| Session context | Mean of the last N (default 10) song vectors in the session |
| Temporal preference | Per-user mean of song vectors for plays in the current hour bin |

### Scoring

Each candidate song receives a composite score:

```
score(c) = W_CUR  * cos_sim(current_vec,  c)
         + W_SES  * cos_sim(session_vec,  c)
         + W_TMP  * cos_sim(temporal_vec, c)
```

Default weights: `W_CUR=0.50, W_SES=0.30, W_TMP=0.20` (tunable).

Because all vectors are L2-normalised, cosine similarity equals the dot
product, enabling fast matrix-vector multiplication.

### Evaluation

Chronological next-song ranking:
- Split each user's history at 80% by time.
- For each test event, build a query context from the preceding events and
  rank all candidates.
- Measure where the ground-truth next song appears in the ranked list using
  **Recall@K**, **MRR**, and **NDCG@K**.

---

## Repository Structure

```
spotifysuggest/
├── data/
│   ├── raw/                    Raw Spotify CSV export files (not committed)
│   ├── processed/              Cleaned Parquet datasets
│   └── features/               Derived feature Parquet files
│
├── outputs/
│   ├── figures/                Matplotlib / UMAP visualisations
│   └── metrics/                JSON evaluation metric files
│
├── src/
│   ├── __init__.py
│   ├── config.py               Central config — paths, hyperparameters, flags
│   ├── utils.py                Shared helpers — logging, Parquet I/O, decorators
│   ├── convert_to_parquet.py   Stage 1: CSV → Parquet conversion
│   ├── preprocess_listening.py Stage 2: clean events, sessions, time features
│   ├── extract_openl3_embeddings.py  Stage 3: OpenL3 audio embedding extraction
│   ├── build_song_vectors.py   Stage 4: assemble & normalise song vectors
│   ├── build_temporal_profiles.py    Stage 5: hour-of-day preference profiles
│   ├── recommender.py          Query-time scoring & ranking
│   └── evaluate.py             Offline evaluation — Recall@K, MRR, NDCG
│
├── notebooks/                  Jupyter notebooks for exploration & visualisation
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py             Shared pytest fixtures
│   ├── test_convert_to_parquet.py
│   ├── test_preprocess_listening.py
│   ├── test_recommender.py
│   └── test_evaluate.py
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Extending the Scaffold

This repository is an **intentional scaffold** — all pipeline stages are
present as clean module skeletons with docstrings, function signatures, and
`TODO` markers.  The intended extension path is:

1. **Drop in your Spotify export CSV** into `data/raw/`.
2. **Confirm the CSV schema** and update `EXPECTED_COLUMNS` / `COLUMN_RENAME_MAP`
   in `src/convert_to_parquet.py`.
3. **Download preview audio** (30-second MP3s via Spotify Web API) into
   `data/audio_cache/` using the `spotipy` client.
4. **Implement** `load_audio()` and `extract_embedding_for_track()` in
   `src/extract_openl3_embeddings.py`.
5. **Implement** session assignment, time features, and profile aggregation
   in `src/preprocess_listening.py` and `src/build_temporal_profiles.py`.
6. **Implement** the scoring components in `src/recommender.py` and wire up
   the full scoring loop.
7. **Run** `src/evaluate.py` to benchmark Recall@K / MRR / NDCG.
8. **Iterate** — tune weights, try dimensionality reduction, add Spotify audio
   features, replace the linear scorer with a learned ranker.

---

## Quick Start (Docker)

```bash
# Build the image
docker compose build

# Drop into a shell
docker compose run --rm pipeline bash

# Run a pipeline stage
docker compose run --rm pipeline python -m src.convert_to_parquet

# Run tests
docker compose run --rm test
```

## Quick Start (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run pipeline stages in order
python -m src.convert_to_parquet
python -m src.preprocess_listening
python -m src.extract_openl3_embeddings
python -m src.build_song_vectors
python -m src.build_temporal_profiles
python -m src.evaluate

# Run tests
pytest tests/ -v
```

---

## Environment Variables

| Variable | Description | Default |
|---|---|---|
| `LOG_LEVEL` | Python logging level | `INFO` |
| `SPOTIFY_CLIENT_ID` | Spotify Web API client ID | _(unset)_ |
| `SPOTIFY_CLIENT_SECRET` | Spotify Web API client secret | _(unset)_ |

Store secrets in a `.env` file (see `.gitignore` — it is never committed).

---

## Status

> **Scaffold stage** — all modules contain correct architecture, signatures,
> docstrings, and TODO markers.  No substantial pipeline logic is implemented
> yet.  This is the intended starting point for incremental development.
