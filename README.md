# spotifysuggest

A next-song recommender built on my own Spotify listening history. Given what I'm
listening to right now, it ranks every song I know and checks how close to the top
the song I actually played next ends up.

My guess going in was that I mostly replay songs I played recently, and that the
open question would be whether knowing what songs sound like helps on top of that.
The real data turned out differently: I rarely play a song that was in my last
50 plays, and close to half of what I played in the test period was music I had
never played before.
The results section has the numbers.

The pipeline, the three behaviour baselines and the evaluation run on my full
history (about 125,000 plays from 2021 to 2026). The audio model is written and
tested on fake data, but I haven't run it on real songs yet, because that needs
the step that downloads audio clips and turns them into embeddings.

## Data

Spotify's "Extended streaming history" export (requested from the account privacy
settings, takes a few days) is a set of JSON files with one record per play. I put
them in `data/raw/`, which git ignores. The smaller basic export also loads, but
it has no song IDs or skip flags, so it gives rougher data.

Plays are grouped into sessions, with a new session starting after a 30-minute
break. Times are converted from UTC to Madison time for the time-of-day signal.
Skipped plays (marked as skipped, or shorter than 30 seconds) are then removed.
They're removed after the sessions are built, so a run of skips doesn't look like
a break.

## Models

There are three simple baselines and the audio model:

- `popularity`: my most-played songs.
- `recent`: songs from my last 50 plays, with recent and repeated ones first.
- `cooccurrence`: songs that usually came right after the current one.
- `audio`: songs that sound like the current one, like the session so far, and
  like what I usually play at this hour, weighted 0.5 / 0.3 / 0.2.

The audio model takes precomputed embeddings from an `.npz` file.

## How it's evaluated

The first 80% of my history is used to fit the models and the last 20% is used
for testing, split by time, so the models never see the future. Only songs heard
in the first 80% can be recommended. A test song I'd never heard before counts as
a miss, and the results say how often that happens. Every play that follows
another one in the same session is a test case, and replaying a song counts as a
correct answer.

For each test case I record where the right song ranked, and report the hit
rate in the top 1, 5, 10 and 20, plus MRR (the average of 1 / rank). When
several songs share the same score, the result is averaged over their possible
orderings, so a model can't get lucky on how ties happen to be sorted. Results are also split into songs from my last 50
plays and songs I hadn't played recently. The `recent` baseline can't do anything
with the second group, so that's where the audio model has to show it's useful.
Confidence intervals come from resampling whole sessions, because plays within a
session aren't independent.

## Running it

```bash
pip install -r requirements.txt
python -m spotifysuggest.evaluate --config configs/default.yaml --out runs/baselines
python -m spotifysuggest.plot runs/baselines --out results
pytest
```

Each run saves its settings, a results table and the outcome of every test case
to the output folder. The plot script draws the hit rate for each model against
random guessing, and the comparison between recent and not-recent songs. Any
setting in `configs/default.yaml` can be changed from the command line with
`--set`, for example `--set test_fraction=0.1`. Without real data, the commands
below run everything on a fake history:

```bash
python -m spotifysuggest.synthetic data/synthetic
python -m spotifysuggest.evaluate --history data/synthetic --out runs/synthetic \
    --set 'models=[popularity,recent,cooccurrence,audio]' --set embeddings=data/synthetic/embeddings.npz
```

The code lives in `spotifysuggest/`, one file per step: `config.py`, `data.py`,
`models.py`, `evaluate.py`, `plot.py`, plus `synthetic.py` for the fake history.
The tests check the metrics and models against small examples worked out by hand,
and run the whole pipeline on fake data.

## Results

After removing skips, the history has about 89,000 listens across 4,175
sessions. The split puts April 2021 to June 2025 in training (71,200 listens,
12,093 distinct songs) and late June 2025 to December 2026 in testing, which
gives 16,604 test cases.

| Model | MRR (95% CI) | Hit@1 | Hit@5 | Hit@10 | Hit@20 |
|---|---|---|---|---|---|
| popularity | 0.007 (0.005-0.008) | 0.002 | 0.006 | 0.008 | 0.022 |
| recent | 0.007 (0.006-0.009) | 0.003 | 0.006 | 0.012 | 0.024 |
| cooccurrence | 0.020 (0.015-0.026) | 0.010 | 0.026 | 0.036 | 0.053 |

Random guessing would put the right song in the top 10 about 0.08% of the time,
so every baseline learns something. The scores are still low, and the main
reason is the data itself: 46% of the songs I played in the test period never
appear in training, so no model here could recommend them. Only 3.7% of test
plays were a song from my previous 50 plays.

![Hit@K](results/hit_at_k.png)

![Repeats vs new songs](results/by_target.png)

The split between repeats and new songs shows what each baseline is good at.
`recent` gets the right song into the top 10 for 32% of repeats and for none of
the others, so it barely matters overall. `cooccurrence` is the only model that
works on songs I hadn't played recently (6.4% top-10 on those), which fits how I
listen: about 62% of plays are on shuffle, but playlists and albums still put
songs next to each other in a way that seems to carry over from year to year. On songs
that are in the catalog at all, it reaches 6.7% top-10.

So the bar for the audio model is clear. It has to beat `cooccurrence` on songs I
hadn't played recently, and a content-based model could also rank songs that are
missing from training, which none of these baselines can.

## Limitations

This is one person's listening, so the results say something about my habits,
not about music recommendation in general. Only songs from the training period
can be recommended, which caps every model at about 54% here. The same song
released twice (single and album) has two IDs and counts as two songs. Spotify
no longer gives developers audio previews, so the audio experiment needs clips
from somewhere else, like the iTunes Search API, and some songs won't be found
there. All times are converted to one time zone, but part of the history was
recorded in another one, so the hour of day is off for those plays. That only
affects the audio model.
