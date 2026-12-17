# spotifysuggest

Next-song recommendation from my own Spotify listening history. Given the song
that just finished, the rest of the session and the time of day, every known
track gets ranked, and the metric is where the song I actually played next lands.

The question I want to answer is whether knowing what songs sound like (audio
embeddings) helps beyond what listening behaviour already tells you, especially
for songs I haven't played recently. Personal listening is repetitive, so "play
something from the last hour again" is a strong baseline, and any gain from audio
has to show up on the songs that baseline can't predict.

Status: the data pipeline, the three baselines, the audio scorer, evaluation and
plots are done and tested on synthetic data. Fetching audio and computing
embeddings is not written yet, and there are no real results until my export
arrives.

## How it works

`data.py` reads the JSON files from Spotify's export. Plays are split into
sessions wherever there is a pause longer than 30 minutes, timestamps are
converted from UTC to local time (America/Chicago by default) for the
hour-of-day feature, and then skips are dropped. A play counts as a skip if
Spotify marks it `skipped` or it lasted under 30 s. Sessions are cut before skips
are removed so that a run of skipped songs doesn't look like a pause.

Each model is fitted on the training listens and then scores every catalog track
for a query:

| Model | Scores a track by |
|---|---|
| `popularity` | how often it was played in the training period |
| `recent` | `sum(decay**age)` over the last 50 listens, so recently played songs come first |
| `cooccurrence` | how often it followed the current song within a training session |
| `audio` | `0.5·cos(current) + 0.3·cos(session mean) + 0.2·cos(mean song at this hour)` over track embeddings |

`recent` and `cooccurrence` break ties by popularity, so tracks they know nothing
about still get a sensible order. The audio model ranks tracks without an
embedding last.

## Evaluation

The aim is to avoid the usual ways next-item numbers come out too optimistic:

- **Chronological split.** The last 20% of listens by time are held out. A
  session belongs to the side where it starts, so none is split.
- **Catalog from training only.** Candidates are tracks heard in the training
  period. Building the catalog from the full history would mean every model only
  picks among songs I'm going to play anyway. Test songs never heard before count
  as misses, and their share is reported.
- **Everything fitted on train.** Popularity, transition counts and hour-of-day
  profiles come from training listens only. A query's context can use any earlier
  listen, since a live system would have seen it.
- **Repeats count.** Predicting a song played earlier is correct, not something to
  filter out.
- **Ties are random.** When the target shares its score with other tracks, the
  metrics are averaged over every position it could take. A model that scores
  everything equally gets chance-level numbers, whatever the sort order.
- **Session-level bootstrap.** Queries in one session are correlated, so the 95%
  intervals for MRR and Hit@10 resample whole sessions.

A query is any test listen with an earlier listen in the same session. The
reported metrics are MRR over the full ranking, plus Hit@K and NDCG@K for K = 1,
5, 10, 20. They are also broken down into repeat targets (played in the last 50
listens) and new ones (in the catalog but not played recently). On new songs
`recent` falls back to plain popularity, so that split is the one that matters
for the audio question.

## Getting the data

In Spotify's account privacy settings, request "Extended streaming history". It
takes a few days. Unzip it into `data/raw/` (ignored by git). The JSON files
there (`Streaming_History_Audio_*.json`) have track URIs, skip flags and
millisecond play times. The smaller "Account data" export
(`StreamingHistory_music_*.json`) loads too, but it has no URIs or skip flags, so
tracks are keyed by artist and title and only the 30 s rule detects skips.

## Usage

```bash
pip install -r requirements.txt

python -m spotifysuggest.evaluate --config configs/default.yaml --out runs/baselines
python -m spotifysuggest.plot runs/baselines --out results

# Any config field can be overridden
python -m spotifysuggest.evaluate --config configs/default.yaml --set test_fraction=0.1

# Dry run on a synthetic history: exercises the code, says nothing about real music
python -m spotifysuggest.synthetic data/synthetic
python -m spotifysuggest.evaluate --history data/synthetic --out runs/synthetic \
    --set 'models=[popularity,recent,cooccurrence,audio]' --set embeddings=data/synthetic/embeddings.npz
```

Each run writes `config.yaml`, `metrics.json`, a `metrics.md` table and a
per-query `queries.csv`. The audio model takes an `.npz` file with `track_ids`
and `vectors` arrays.

## Layout

```
spotifysuggest/
  config.py      frozen dataclass, YAML file, --set overrides
  data.py        export loading, sessions, local hour, skip filter, split, catalog
  models.py      the four scorers and the embedding loader
  evaluate.py    query loop, tie-aware metrics, bootstrap, CLI
  plot.py        Hit@K curve, repeat vs new MRR with CIs
  synthetic.py   fake history for tests and dry runs
configs/default.yaml
tests/
```

## Tests

`pytest` runs 38 tests. They check the metrics against hand-computed values (ties
included), each model's scores on tiny examples, sessions, skips, time zones and
the split on hand-built histories, both export formats, and a full run on
synthetic data, including that two runs give identical results.

## Results

Pending the export.

## Limitations

- One listener, so the results describe my habits, not music recommendation in
  general.
- Only tracks from the training period can be recommended. That's realistic for a
  history-based recommender, but it caps Hit@K, which is why the share of
  never-heard test songs is reported.
- Spotify stopped giving new apps preview clips and audio features in November
  2024. The plan is to embed 30 s previews from the iTunes Search API instead.
  Some tracks won't match, so coverage will be reported with the results.
- Timestamps are converted to one fixed time zone, so hours from listening while
  travelling are off.
