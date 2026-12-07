# Dataset metadata and training workflow

## Build the recording catalog

The dataset files are local and ignored by Git. The MM-Fit label CSVs are
preserved under `data/datasets/mmfit_rgb_sets/labels/`; the extracted videos
are grouped by exercise. FIT3D has one subject folder, four camera folders,
and exercise videos plus `rep_ann.json` and `joints3d_25` files.

Build the unified catalog after adding or replacing videos or labels:

```powershell
python scripts/data/build_training_manifest.py
```

This writes `data/datasets/training_manifest.csv`. For the current folder, it
indexes 529 clips: 369 MM-Fit sets and 160 FIT3D camera recordings. It rebuilds
the catalog from MM-Fit's label CSVs and FIT3D's per-subject `rep_ann.json`,
instead of trusting the old per-run MM-Fit manifest. That older manifest has
only 18 rows (the final extraction run), even though the video folders contain
many more clips.

Each catalog row includes:

- `clip_path`: video input, relative to the repository root.
- `exercise_family`: broad target class shared across datasets.
- `exercise_variant`: the dataset's original exercise name.
- `rep_count`: set-level count target and `rep_count_source`.
- `dataset`, `participant_id`, `session_id`, `camera_id`, `view`, `fps`.
- `split` and `split_group`, plus the source frame range where available.
- `annotation_path`, and FIT3D's `pose_gt_path` and `camera_params_path` when
  those ground-truth files exist.

The exercise families intentionally combine a few variants: for example,
MM-Fit's seated lateral raises and FIT3D's side lateral raise share a family
label. Keep `exercise_variant` available for analysis or if you later decide
those variations should be separate classes.

## Use metadata without leaking it into the model

Treat `clip_path` as the input. For exercise recognition, use
`exercise_family` as the target. For set-level counting, use `rep_count` as the
target. Convert frame positions to time using `fps` where needed.

Use `split` to select training, validation, and test samples. Use
`split_group` to keep related recordings together. Use `dataset`,
`participant_id`, `camera_id`, `view`, and `exercise_variant` to report results
by source, person, camera, and movement variant. Do **not** feed subject IDs,
session IDs, camera IDs, or dataset names into the model as prediction
features: that can let the model memorize the recording setup instead of the
movement.

The MM-Fit splits follow the published session lists, with the paper's
cross-subject test sessions assigned to `test`; `test_seen` is kept separate
for diagnosis. [MM-Fit paper and split](https://vradu.uk/publications/UbiComp2020.pdf)
The local FIT3D copy contains only the official training subjects, so this
catalog uses an internal subject split: six subjects for train, s10 for
validation, and s11 for test. All four views for a FIT3D subject stay in that
subject's split. Since validation and test each contain one person, treat
those results as a small pilot and show per-subject scores. [FIT3D dataset](https://fit3d.imar.ro/fit3d)

The FIT3D repetition annotations are cyclical markers. The catalog uses the
number of markers as the clip's repetition count; it does not pretend they are
start/end timestamps. Check a few videos against those counts before making
strong claims. MM-Fit's CSV already gives the set-level count.

## What the current project can train

The current core does **not** have a learned training loop. MediaPipe is a
pretrained pose estimator, and the squat counter uses thresholds and a
reference squat. The seven features in `src/pose/features.py` are designed for
squats and are not a general representation for sit-ups, push-ups, and the
other classes.

For the current project, first filter the catalog to `exercise_family ==
"squat"`, cache pose sequences, and tune the squat counter only on training
clips. Select the validation/test splits from the catalog and keep final test
results untouched until parameters are frozen. Report MM-Fit, FIT3D, and the
project's own videos separately; they have different recording conditions.

To run the current counter on every cataloged squat clip across sources:

```powershell
python scripts/evaluation/run_squat_catalog.py --split all --check
python scripts/evaluation/run_squat_catalog.py --split all
```

The first command lists matching clips by dataset and split without processing
video. The second caches MediaPipe poses, runs the existing counter, and writes
`predictions.csv`, `events.json`, and `summary.json` under
`data/results/squat_catalog/`. Without `--reference`, it still counts reps but
marks all depth feedback unclear. For a valid held-out score, run with
`--split test --datasets mmfit` and separately with `--datasets fit3d`; don't
interpret the `all` summary as a generalization score. Add any new video source
to the unified manifest and the same command will pick up its squat rows.

If you choose to add a learned model, keep its input as video or per-frame pose
sequences. A temporal model could predict exercise family, count, or both. The
manifest supplies the targets and split metadata; it is not itself a model
input tensor. Train on `split=train`, choose settings on `split=val`, then
report once on `split=test`. With these modest clip counts and many sets having
10 reps, use a simple baseline and be cautious about claiming that a learned
counter generalizes.

For a separate pose-estimation experiment, FIT3D's `pose_gt_path` can provide
3D joint supervision, with `camera_params_path` needed to relate the shared
3D skeleton to each image view. Map joint definitions explicitly before
comparing or training; FIT3D's 25-joint skeleton is not MediaPipe's 33-joint
layout. Do not use the ground-truth skeleton as an input if the deployed model
will only receive RGB frames.

## Make manual event labels and score predictions

MM-Fit and FIT3D provide set counts, but this repo's manual labeler can add
individual rep intervals. For example:

```powershell
python scripts/data/label_repetitions.py `
  "data\datasets\mmfit_rgb_sets\squats\w10_squats_set01.mp4" `
  --clip-id mmfit_w10_squats_set01 --exercise squats --expected-reps 10
```

For squat clips, assign depth only when the view supports judging it; use
`unclear` otherwise. The datasets' set counts do not supply squat-depth truth.
Labeling rep intervals is optional for set-count MAE, but required for event
precision/recall/F1.

Create prediction rows with `sample_id,predicted_reps` and score just the squat
clips with:

```powershell
python scripts/evaluation/evaluate_mmfit_counts.py `
  --manifest data/datasets/training_manifest.csv `
  --predictions data/results/squat_predictions.csv `
  --exercises squat `
  --split test --datasets mmfit `
  --output data/results/squat_metrics.json
```

The report includes MAE, exact-count accuracy, within-one accuracy, and
per-clip errors. Repeat with `--datasets fit3d` to report that domain
separately. For event scores, also pass `--annotations-dir` and an event
prediction CSV with `sample_id,start_s,end_s`. Event annotation files can cover
an audited subset; count metrics still need a prediction for every clip in the
selected exercise/dataset/split.
