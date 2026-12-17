# spotifysuggest

Next-song recommendation from my own Spotify listening history. Given the song
that just finished, the rest of the session and the time of day, rank every track
I know and see where the song I actually played next ends up.

The interesting question is whether knowing what songs *sound like* (audio
embeddings) helps beyond what listening behaviour alone already tells you. Personal
listening is repetitive, so simple baselines are hard to beat. The project is set
up to measure that honestly before claiming anything.

**Status:** the data pipeline, baselines, audio scorer and evaluation are done and
tested on synthetic data. Real results are pending on the streaming-history
export, and the step that fetches audio and computes embeddings is not written yet.

## Models

| Name | Scores a candidate by |
|---|---|
| `popularity` | how often it was played in the training period |
| `recent` | `sum(decay**age)` over the last 50 listens, so recent repeats rank first |
| `cooccurrence` | how often it followed the current song within a training session |
| `audio` | `0.5·cos(current) + 0.3·cos(session mean) + 0.2·cos(mean song at this hour)` over track embeddings |

Every baseline breaks ties by popularity, so tracks a model knows nothing about
still get a sensible order.

## Evaluation

The setup is designed to avoid the usual ways next-item numbers come out
optimistic:

- **Chronological split with whole sessions.** The last 20% of listens by time are
  held out, and a session belongs to the side where it starts.
- **Catalog from training only.** Candidates are the tracks heard in the training
  period. If the catalog came from the full history, every model would only pick
  among songs I am going to play anyway. Test songs never heard before count as
  misses, and their share is reported (`cold_target_share`).
- **Everything fitted on train.** Popularity, transition counts and the
  hour-of-day profiles all come from training listens only. A query's *context*
  can use any earlier listen, since a live system would have seen it.
- **Repeats are kept.** Replaying a song from earlier in the session is a correct
  prediction, not something to filter out. `repeat_target_share` shows how much of
  the test set is repeats.
- **Skips are not targets.** Plays under 30 s, or marked `skipped`, are dropped
  after sessions are cut. Cutting first means a run of skips doesn't look like a
  pause.
- **Ties count as random.** When the target shares its score with other tracks,
  metrics are averaged over every position it could take. A model that gives
  everything the same score gets chance-level numbers, whatever the sort order.
- **Session-level bootstrap.** Queries within a session are correlated, so 95%
  intervals for MRR and Hit@10 come from resampling whole sessions.

Metrics are MRR over the full ranking (not truncated), plus Hit@K and NDCG@K for
K in 1, 5, 10, 20. They are also broken down into **repeat** targets (played in the
last 50 listens) and **new** ones (in the catalog but not played recently). The
recent-repeat baseline can only win on repeats, so new songs are where audio
similarity has to prove itself.

## Usage

```bash
pip install -r requirements.txt

# Request "Extended streaming history" in Spotify's privacy settings, then unzip it into data/raw/
python -m spotifysuggest.evaluate --config configs/default.yaml --out runs/baselines

# Override any config field
python -m spotifysuggest.evaluate --config configs/default.yaml --set timezone=Europe/Berlin

# Dry run on a synthetic history (exercises the code, says nothing about real music)
python -m spotifysuggest.synthetic data/synthetic
python -m spotifysuggest.evaluate --history data/synthetic --out runs/synthetic \
    --set 'models=[popularity,recent,cooccurrence,audio]' --set embeddings=data/synthetic/embeddings.npz

# Hit@K curve and the repeat vs new breakdown
python -m spotifysuggest.plot runs/baselines --out results

pytest
```

Each run writes `config.yaml`, `metrics.json`, a `metrics.md` table and a
per-query `queries.csv` to the output folder. The older account-data export
(`StreamingHistory_music_*.json`) also loads, but it has no track URIs or skip
flags, so tracks are keyed by artist and title.

## Layout

```
spotifysuggest/
  config.py      frozen dataclass + YAML + --set overrides
  data.py        export loading, sessions, local hour, skip filter, split, catalog
  models.py      the four scorers and the embedding loader
  evaluate.py    query loop, tie-aware metrics, bootstrap, CLI
  plot.py        Hit@K curve, repeat vs new MRR with CIs
  synthetic.py   fake history for tests and dry runs
configs/default.yaml
tests/
```

## Limitations

- One listener, so results describe my habits, not music recommendation in general.
- Only tracks from the training period can be recommended. That is realistic for
  a history-based system, but it caps the achievable Hit@K, which is why the
  cold share is reported.
- Spotify no longer gives new apps preview clips or audio features (since
  November 2024), so audio has to come from another source, and some tracks will
  have none. The audio model ranks tracks without an embedding last, and reports
  coverage.
- Spotify stores timestamps in UTC. They are converted to one fixed `timezone`
  (America/Chicago in the default config), so hours from travel are off.
