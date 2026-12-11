# Project data

Everything in this folder is versioned (videos, models, pose caches, results
and reports) except `datasets/`, which holds third-party MM-Fit and FIT3D data
too large for GitHub, and the older annotation sheets listed in the root
`.gitignore`.

```text
data/
  annotations/            Versioned labels
    clip_counts.csv         midpoint: rep totals for the six dev clips
    reference_reps.csv      midpoint: one reference squat cycle
    annotation_provenance.json
    squat_rep_events.csv    per-rep timing labels for the MM-Fit/FIT3D squat catalog
    squat_label_review.md   label checks (FIT3D counts = markers - 1)
  datasets/               MM-Fit and FIT3D clips, training_manifest.csv, squat_catalog.csv
  form/<view>/<label>/    Our form recordings (side|front|oblique x good|shallow|forward_lean)
  models/                 MediaPipe pose_landmarker_lite.task
  references/             Reference recordings (squat, push-ups, sit-ups)
  templates/              Phase templates for the early prototype
  cache/poses/            MediaPipe pose caches (content-addressed .npz)
  results/
    temporal_model/         counter comparison, cross-validation, diagnostics
    squat_catalog_baseline/ hybrid counter on the 96-clip catalog
    live_checks/            webcam sessions
    form/                   form classifier: summary.md, metrics, confusion matrices
```

Rebuild the dataset catalog with `python scripts/data/build_training_manifest.py`;
see [docs/dataset_training.md](../docs/dataset_training.md). Labeling rules for
the midpoint clips are in [docs/evaluation.md](../docs/evaluation.md).
