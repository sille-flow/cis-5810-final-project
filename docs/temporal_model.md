# Learned temporal squat counter

This document covers the squat-only workflow added after the midpoint report:
verified catalog → hard-coded baseline → learned temporal model → webcam demo.
Results tables are generated in `data/results/temporal_model/comparison.md`.

## Pipeline

```powershell
# 1. Verify counts, derive per-rep timing labels (caches MediaPipe poses)
python scripts/temporal/verify_squat_catalog.py
# 2. Hard-coded baseline on the verified catalog (unchanged hybrid parameters)
python scripts/evaluation/run_squat_catalog.py --manifest data/datasets/squat_catalog.csv --split all --out data/results/squat_catalog_baseline
# 3. Train on train, select on val, evaluate frozen model once on test
python scripts/temporal/train_temporal.py
python scripts/temporal/evaluate_temporal.py
python scripts/temporal/compare_methods.py
# 4. Webcam (or replay) with the learned counter; --compare also shows the hybrid count
python scripts/demo/demo_squat.py --method temporal_model --compare
python scripts/demo/demo_squat.py --method temporal_model --headless --source <video>
```

Training and verification need `scipy` and `scikit-learn`. Running the demo
needs only the existing numpy/OpenCV/MediaPipe stack: the model ships as
`models/temporal_squat_mlp.npz` and its inference code is plain numpy.

## Step 1: label verification

The catalog has 96 squat clips. The 529-row manifest covers all exercises.
The clips split as 64 MM-Fit sets and 32 FIT3D recordings (8 subjects × 4
cameras).

- **FIT3D counts were off by one in the unified manifest.** `rep_ann.json`
  stores rep *boundaries*: the six squat markers are standing points that
  bracket five squats, and every subject shows five knee-angle minima between
  them. Before the first marker and after the last one, the subject picks up
  and puts down the barbell; frame checks confirm these are not reps. The
  verified catalog `data/datasets/squat_catalog.csv` uses markers − 1 = 5.
  The original value stays in `manifest_rep_count`.
- **MM-Fit rep timing comes from the 3D (world) knee angle.** The 2D image
  knee angle stays near 180° on front-facing clips. The 3D angle shows each
  rep cleanly. A clip's timing labels are accepted (`auto_verified`) only when
  the number of detected bottoms equals the set count. This holds for 63 of 64
  clips.
- Review items are listed in `data/annotations/squat_label_review.md`:
  `mmfit_w19_squats_set03` (9 bottoms vs 10) and one FIT3D camera. No clip was
  excluded for missing pose. Rep events are in
  `data/annotations/squat_rep_events.csv`.

Splits are unchanged from the manifest and are subject-disjoint. MM-Fit uses
the published split (`test_seen` is diagnostic only). FIT3D uses s03–s09 for
train, s10 for val and s11 for test, with all four cameras of a subject kept
together.

## Model

- **Input.** Per frame: 8 lower-body and shoulder landmarks, hip-centred and
  scaled by torso length (x, y, visibility), plus four 3D knee/hip angles and a
  presence flag. That is 29 features from MediaPipe image and world landmarks
  only. FIT3D ground-truth joints are never inputs. Frames are resampled to
  30 Hz and given to the model as a causal 1 s window (30 frames).
- **Output.** p(down): the probability that the person is in the lower half of
  a squat. The training target comes from the timing labels (normalized 3D
  depth ≥ 0.5 inside a labeled rep). The barbell pickup is a labeled negative.
- **Network.** MLP (64, 32), trained with scikit-learn. Augmentation: L/R
  mirror, 0.8×/1.25× time-stretch, short pose dropouts.
- **Counting.** Hysteresis on p(down): enter at p ≥ 0.7, count on return to
  p ≤ 0.2, and only if the time in the down state is ≥ 0.15 s. These values
  were selected on val. A pose gap longer than 1 s abandons the
  half-finished rep. `run_on_cache` and the webcam demo share the same
  `TemporalSquatCounter`, so offline scores measure the live code path.

## Results (held-out)

| Split | Hybrid MAE (exact) | 3D-angle rule MAE | Temporal MAE (exact) |
| --- | --- | --- | --- |
| MM-Fit test (15) | 3.87 (7/15) | 0.27 | 0.00 (15/15) |
| FIT3D test, s11 (4) | 1.50 (2/4) | 1.25 | 0.00 (4/4) |

The hybrid mostly fails by **undercounting front-facing clips**: the 2D knee
angle never drops below its 150° threshold, so several clips read 0. Two
factors explain the gain, and the ablation separates them. Switching to the
3D angle with a tuned threshold rule is most of the MM-Fit improvement. The
learned model also handles FIT3D's barbell pickup and noisy views, where the
rule still errs.

## Grouped cross-validation

`scripts/temporal/loso_cv.py` uses every clip as test data once. FIT3D is
leave-one-subject-out (8 folds, all four cameras of the subject held out).
MM-Fit is leave-one-session-out (21 folds). The catalog has no MM-Fit person
IDs, and some sessions share a person, so the MM-Fit numbers may be slightly
optimistic. Architecture and counter thresholds stay frozen at the
validation-split choice; only the weights are refit in each fold.

| | Learned MAE (exact) | 3D-angle rule MAE (exact) | Hybrid MAE (exact) |
| --- | --- | --- | --- |
| MM-Fit, 64 clips / 21 folds | 0.02 (98%) | 0.08 (95%) | 6.30 (23%) |
| FIT3D, 32 clips / 8 subjects | 0.31 (78%) | 1.28 (38%) | 2.13 (22%) |

FIT3D is the harder case. The errors concentrate in s07 (undercounts on three
cameras) and s09 (two overcounts). These are the most honest numbers to
present: unlike the single-subject test split, they do not report 100%.

## Limitations to state in the report

- **The test set is small.** FIT3D test is one person on four cameras. MM-Fit
  test is five people with ten reps per set. A perfect score here does not
  guarantee real-world reliability.
- **The labels are partly circular.** MM-Fit timing labels come from the same
  3D knee angle the model can see. Only the clip counts are independent.
  Count metrics are therefore the main result, and the event
  precision/recall is a consistency check.
- **Pose dropouts cost reps.** With four random 0.2–0.8 s dropouts per clip,
  test MAE rises to 0.27 (MM-Fit) and 0.40 (FIT3D).
- **The pose model came from a mirror.** It was obtained from an npm package
  (`ptmaker-vision-models`, size identical to Google's
  `pose_landmarker_lite.task`). Your machine downloads the official file, so
  re-extract the caches there before final numbers.
- **The older `temporal_3d` method is not in this comparison.** It needs
  `data/results/post_midpoint/reference.json` and the original 29 videos,
  which were not in this copy of the repo.

## Live check (to do on the webcam)

Record 3–5 sessions of about 10 reps each, varying the view: side, front, and
oblique. Include a deliberate step out of frame mid-set. Run
`demo_squat.py --method temporal_model --compare --save-json <file>` and
note your own manual count. For each session, report the displayed count vs
the manual count for both methods, any double counts, and whether counting
resumes after a dropout. Keep these results separate from the offline table.
