# spotifysuggest

Next-song prediction on my own Spotify history: about 125,000 plays from April
2021 to December 2026. Given everything played up to time *t*, a model scores
every song in a fixed catalog, and the evaluation records where the song I
actually played at *t* ranks. The project started as a question about audio
embeddings. The real data turned it into a study of how far listening behaviour
alone can go, and why it often can't.

The short version:

- The best behaviour model, a first-order transition count, puts the right song
  in the top 10 for 3.6% of plays. That's about 45x random guessing.
- That number depends almost entirely on how well the current song is known. It
  goes from 0.2% when the current song has no training transitions to 10.5% when
  it has 20 or more.
- The ceiling comes from the data, not the models. 46% of test plays are songs
  that never appear in the four training years, and by mid-2026 that share
  passes 70%.
- Replaying recent songs is a weak strategy here. Only 3.7% of test plays were a
  song from my previous 50 plays.

The audio model (cosine similarity over track embeddings) is implemented and
tested, but it hasn't been run on real audio yet. See the end of the README.

## Data and preprocessing

Spotify's "Extended streaming history" export is a set of JSON files with one
record per play: a UTC timestamp, milliseconds played, the track URI, and flags
such as `skipped` and `shuffle`. `data.py` loads all of them, drops podcasts and
duplicate records, and then does three things in this order:

1. Splits plays into sessions at any gap longer than 30 minutes.
2. Converts timestamps to local time (`America/Chicago` by default) for the
   hour-of-day feature.
3. Drops skips: plays marked `skipped` or shorter than 30 s.

Sessions are cut before skips are removed, so a burst of skipped songs doesn't
read as a break. After filtering, the history has 88,963 listens of 15,507
distinct songs in 4,175 sessions (median length 11). About 62% of listens were
on shuffle.

## Models

Each model is fitted on the training listens and returns one score per catalog
song for a query context (current song, the session so far, the last 50 plays,
local hour):

| Model | Score for song *s* |
|---|---|
| `popularity` | training play count of *s* |
| `recent` | `sum(0.9**age)` over occurrences of *s* in the last 50 plays |
| `cooccurrence` | number of times *s* directly followed the current song in a training session |
| `audio` | `0.5·cos(e_s, e_current) + 0.3·cos(e_s, mean session) + 0.2·cos(e_s, mean song at this hour)` |

The transition counts are a sparse 12k × 12k matrix (`scipy.sparse`). `recent`
and `cooccurrence` add a small popularity term, scaled to stay below their
smallest real increment, so it only breaks ties. Songs without an embedding get
`-inf` in the audio model.

## Evaluation protocol

- **Split.** The last 20% of listens by time are held out, and whole sessions
  go to the side where they start. Training covers April 2021 to June 2025
  (71,200 listens). Testing covers late June 2025 to December 2026.
- **Catalog.** The candidates are the 12,093 songs heard in training. Using the
  full history instead would leak, since every model would only rank songs I'm
  going to play. A test play of a song outside the catalog counts as a miss.
- **Queries.** Every test listen with an earlier listen in the same session is
  a query, 16,604 in total. The context may use any earlier play, train or test.
  Model parameters come from training only.
- **Ties.** If the target shares its score with *t* other songs and *g* songs
  score higher, its position is uniform over `g+1 … g+t+1`. The metrics are
  exact expectations under that distribution. For example, the expected
  reciprocal rank is `(H(g+t+1) − H(g)) / (t+1)`, where `H` is the harmonic
  number. A constant scorer therefore gets chance-level results, whatever the
  sort order.
- **Uncertainty.** Plays within a session are correlated, so 95% intervals come
  from a bootstrap over sessions (1,000 resamples).

The metrics are MRR over the full ranking and Hit@K for K = 1, 5, 10, 20.

## Results

| Model | MRR (95% CI) | Hit@1 | Hit@5 | Hit@10 | Hit@20 |
|---|---|---|---|---|---|
| popularity | 0.007 (0.005-0.008) | 0.002 | 0.006 | 0.008 | 0.022 |
| recent | 0.007 (0.006-0.009) | 0.003 | 0.006 | 0.012 | 0.024 |
| cooccurrence | 0.020 (0.015-0.026) | 0.010 | 0.026 | 0.036 | 0.053 |

Random guessing over 12,093 songs gives Hit@10 = 0.08%. All three models beat
that clearly, and `cooccurrence` beats the other two with non-overlapping
intervals (Hit@10 3.0-4.4%).

![Hit@K](results/hit_at_k.png)

**The transition model is only as good as its counts.** Split by how many
training transitions leave the current song, its Hit@10 is 0.2% at zero, 1.6% at
1-4, 6.2% at 5-19 and 10.5% at 20 or more. Almost half the queries (7,653) start
from a song with no outgoing transitions, almost always because the current
song is itself new. In those cases the model falls back to popularity.

![Hit@10 by how well the current song is known](results/by_history.png)

**Repeats and new songs need different models.** On the 3.7% of plays that
repeat something from the last 50, `recent` reaches 32% Hit@10, and on everything
else it's useless. `cooccurrence` is the only model that works on songs I hadn't
played recently (6.4% Hit@10 on those). This fits a shuffle-heavy listener whose
playlists and albums still keep songs next to each other across years.

![Repeats vs new songs](results/by_target.png)

**The training period goes stale.** The models are fitted once, and the test
period runs 18 months. In mid-2025 roughly a third of plays are songs never heard
in training. By mid-2026 it's over 70%, and the transition model's monthly
Hit@10 drops from 5-7% to about 1%. Single months are noisy, because a few long
sessions on one old playlist can dominate them (May 2026, for example).

![Month by month](results/over_time.png)

**A few times it got it exactly right.** About 1% of the time the transition
model's first guess is the song I played next. Three of those, from the test
period:

| When | Just played | Top 3 suggestions | Played next |
|---|---|---|---|
| Sunday 9:25, Jul 2025 | Dream On (Aerosmith) | Hotel California, Dust in the Wind, Everlong | Hotel California |
| Saturday 0:24, Jul 2025 | My Demons (STARSET) | War of Change, Rise, Hail to the King | War of Change |
| Sunday 22:41, Dec 2025 | Rain (Halo 3: ODST) | Subwoofer Lullaby, Fukashigi no Carte, Sweden | Subwoofer Lullaby |

The model never sees the clock. It only knows, for example, that Hotel
California followed Dream On 7 of the 117 times Dream On was followed by
anything in training. The time pattern still shows up in the examples: classic
rock on a Sunday morning, heavier rock after midnight, game and Minecraft
soundtracks late on a Sunday night. That's what the audio model's hour term is
meant to pick up.

Taken together, the score is capped by catalog coverage (at most 54% of plays
can be recommended at all), and within the catalog by transition sparsity. Both
problems point to models that can score a song from its content instead of its
history, which is what the audio model was built for.

## Running it

```bash
pip install -r requirements.txt
python -m spotifysuggest.evaluate --config configs/default.yaml --history data/raw --out runs/baselines
python -m spotifysuggest.plot runs/baselines --out results
pytest
```

Any field of `configs/default.yaml` can be overridden with `--set key=value`.
Each run writes its config, `metrics.json`, a markdown table and a per-query
`queries.csv`. For a dry run without real data, `python -m
spotifysuggest.synthetic data/synthetic` writes a fake history and fake
embeddings. The raw export stays in `data/`, which git ignores.

The code is in `spotifysuggest/`, one file per step:

```
config.py     frozen dataclass, YAML, --set overrides
data.py       export loading, sessions, local hour, skip filter, split, catalog
models.py     the four scorers and the embedding loader
evaluate.py   query loop, tie-aware metrics, session bootstrap, CLI
plot.py       the figures above
synthetic.py  fake history for tests and dry runs
```

There are 38 tests. They check the metrics against hand-computed values (ties
included), every model on tiny examples, sessions, skips, time zones and the
split, both export formats, and a full deterministic run on synthetic data.

## Limitations and next steps

- One listener, so these numbers describe my habits, not recommendation in
  general.
- The models are fitted once on the training period. Refitting monthly would be
  fairer to all of them and would show how much of the decay is staleness
  rather than taste drift.
- The same song released twice (single and album) has two URIs and counts as
  two songs, which slightly inflates the never-heard share.
- All plays use one time zone, although part of the history was recorded in
  another. This only affects the audio model's hour term.
- **The audio experiment is the next step.** Spotify no longer gives developers
  preview clips or audio features, so the plan is 30 s previews from the iTunes
  Search API, embedded with a pretrained audio model. It has to beat
  `cooccurrence` on songs where transition counts are thin. With the catalog
  widened to every song that has an embedding, it could also rank songs never
  played in training, which no model here can do.
