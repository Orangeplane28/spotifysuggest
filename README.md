# spotifysuggest

A next-song recommender built on my own Spotify listening history. Given what I'm
listening to right now, it ranks every song I know and checks how close to the top
the song I actually played next ends up.

Most of what I play is stuff I played recently, so just replaying recent songs is
already a good predictor. What I want to find out is whether knowing what songs
sound like helps on top of that, mainly for the songs I haven't played in a
while.

The pipeline and evaluation are done and tested on fake data. Real results are
waiting on my Spotify export, and the step that downloads audio and turns it into
embeddings isn't written yet.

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

Pending the export.

## Limitations

This is one person's listening, so the results say something about my habits,
not about music recommendation in general. Since only songs I already know can be
recommended, there's a ceiling on how well any model can do. Spotify no longer
gives developers audio previews, so I plan to get 30-second clips from iTunes
instead, and some songs won't be found there. All times are converted to Madison
time, so anything I played while travelling lands in the wrong hour.
