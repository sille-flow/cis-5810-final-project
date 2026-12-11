# Per-rep form classifier (iteration D)

Goal: label each counted squat as good or bad, and say which fault it has
(shallow, knee cave, forward lean). It builds on the pose caches and the
learned counter; nothing in the existing code was changed.

New files:

| File | Purpose |
| --- | --- |
| `src/form/features.py` | 14 per-rep features from 3D world landmarks, plus offline rep segmentation |
| `src/form/model.py` | D1 fixed-threshold rule, numpy-only inference for the trained model, feedback text |
| `scripts/form/extract_rep_features.py` | Videos -> pose caches -> one feature row per rep |
| `scripts/form/train_form.py` | D1 / D2 / D3 under grouped hold-outs, figures, exported models |
| `tests/test_form.py` | Synthetic-skeleton tests (no video needed) |

## 1. Record (about 1 hour, bodyweight only)

Each video is one set of about 8 reps with a single instruction. Put files here:

```text
data/form/videos/<view>/<label>/<any name>.mp4
    view:   side | front | oblique
    label:  good | shallow | knee_cave | forward_lean
```

Example: `data/form/videos/front/knee_cave/WIN_20261208_21_10_03_Pro.mp4`.
There is no per-person folder; recordings from different people go in the
same `<view>/<label>` folder.

- **good**: hip crease to knee height, knees track over toes, chest up.
- **shallow**: stop well above parallel.
- **knee_cave**: let the knees collapse inward at the bottom.
- **forward_lean**: let the chest drop and hips shoot back.

You can record any subset of the labels (for example only good, shallow and
forward_lean); the scripts use whichever label folders exist.

Keep the whole body, feet included, in frame. Stand still for about 1 second
before the first rep and after the last. Do not use any load for the faulty
sets. Aim for at least 2 views per label and 2 sets per view.

Trimming: not required. The rep finder usually ignores walking (it needs a 25+ degree knee bend), and the count check
flags any video where it found the wrong number of reps. Trim only flagged
videos, cutting the walk-in/out and reaching for the camera, and keep about
1 second of standing before the first rep and after the last.

## 2. Extract per-rep features

```powershell
python scripts/form/extract_rep_features.py
```

This prints the reps found per video. Anything other than the expected 8 is
flagged; open that video and check it, or pass `--expected 0` to silence the
check. Two segmenters are reported for every video: `offline` (default, used
for training) and `temporal` (the live counter). How often the live counter
misses shallow reps is itself a result worth one sentence in the report.

Outputs: `data/results/form/rep_features.csv`, `data/results/form/videos.csv`.

## 3. Train and evaluate

```powershell
python scripts/form/train_form.py
```

Reports, for good-vs-bad (D2) and 4-class fault type (D3):

- **D1 rule**: thresholds fixed in `src/form/model.py` before seeing data.
- **logreg** and **forest**: trained under leave-one-view-out and
  leave-one-video-out (the last is optimistic).

Optional person hold-out: the folder layout has no person level, so this is
skipped by default. To get it, write a CSV with columns
`video,view,label,person` and run
`python scripts/form/extract_rep_features.py --manifest <that csv>`.

Outputs in `data/results/form/`: `summary.md` (tables ready for the report),
`metrics.json`, `predictions.csv`, `feature_importance.csv`, and confusion
matrix PNGs. Models trained on all reps are saved to `models/`:
`form_forest.joblib` (fault type, used by the demo when present) and the
numpy-only fallbacks `form_logreg.npz` and `form_logreg_binary.npz`.

Side views: the far leg is hidden, and MediaPipe reports it with low
visibility (about 0.35). Features therefore use whichever leg is clearly
visible (both legs when both are), so side-view reps are not dropped.

Ablation: `--drop-feature knee_width_rel` (repeatable) shows how much a
feature matters.

## 4. Use in the demo

```python
from src.form.features import rep_features
from src.form.model import FormClassifier
clf = FormClassifier()                       # models/form_forest.joblib, else form_logreg.npz
label, prob, text = clf.predict(rep_features(times, world, bottom_s))
```

`times` and `world` are the recent frames' timestamps and (33,4) world
landmarks; `bottom_s` can be the middle of the counter's down phase. This is
what `scripts/demo/demo_squat.py --method temporal_model` does for every
counted rep.

## Limitations to state

- Faults are acted, so they are more extreme than real mistakes.
- Few people, and no person hold-out unless a manifest names them: treat
  results as a pilot.
- MediaPipe 3D angles are estimates; front-view depth is the noisiest.
- Rule thresholds are coaching heuristics, not clinical standards.
