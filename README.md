# Real-Time Gym Form Correction

CIS 5810 final project, Group 53.
Ellis Charles (chaelli@engineering.upenn.edu) and Kevin Xue
(kevinxue@engineering.upenn.edu).

A webcam app that counts squats and gives per-rep form feedback. MediaPipe
Pose supplies 2D and 3D landmarks. A small learned temporal model counts
reps, and a per-rep classifier labels each one *good*, *shallow*
("Go deeper") or *forward lean* ("Keep chest up").

## Submission contents

| Deliverable | Location |
| --- | --- |
| Final report (PDF) | [docs/report/Group_53_Final_Report.pdf](docs/report/Group_53_Final_Report.pdf) |
| Final report source | [docs/report/final.tex](docs/report/final.tex), [references.bib](docs/report/references.bib); figures from [scripts/report/final_figures.py](scripts/report/final_figures.py) |
| Demo video | Embedded in the [Demo Day slides](https://docs.google.com/presentation/d/1bv0QXG1OhpeZ_fH7l_ogusWZWVHkz4ooHE0AFLwl1w8/edit?usp=sharing); backup recording: [out.mp4](out.mp4) (45 s, learned counter + form feedback) |
| Demo Day slides | [Google Slides](https://docs.google.com/presentation/d/1bv0QXG1OhpeZ_fH7l_ogusWZWVHkz4ooHE0AFLwl1w8/edit?usp=sharing) |
| Midpoint report | [docs/report/midpoint.pdf](docs/report/midpoint.pdf), source [docs/report/midpoint.tex](docs/report/midpoint.tex) |
| Project code | this repository (`src/`, `scripts/`, `tests/`) |
| Full repository, including large files (videos, pose caches, results) | [github.com/sille-flow/cis-5810-final-project](https://github.com/sille-flow/cis-5810-final-project). The Gradescope upload leaves out `data/videos/`, `data/cache/`, `data/review/` and `data/reports/` because of size; they are in the repository at this link. |

### Datasets

- **MM-Fit** ([site](https://mmfit.github.io/); Strömbäck et al., 2020). We
  took only the MM-Fit data this project needs: the 64 squat sets from 21
  sessions, cut from the session videos with
  `scripts/data/extract_mmfit_clips.py`, and their set-level labels. Other
  exercises and the wearable-sensor streams are not used. The clips are not
  committed because of their size.
- **FIT3D** ([site](https://fit3d.imar.ro/fit3d); Fieraru et al., CVPR 2021).
  FIT3D is copyrighted and licensed only to registered users, so none of its
  data is published in this repository. To reproduce the FIT3D results,
  register on the FIT3D website and place the data under
  `data/datasets/fit3d_train/`.
- **Gym Members Exercise Dataset** ([Kaggle](https://www.kaggle.com/dsv/9559728);
  Khorasani, 2024). The 29 squat clips used for the midpoint are in
  `data/videos/squat/`.

### Files not in this repository

These files are not committed, because of size, third-party licensing, or because they are not needed to rerun the experiments.

| Data | Where to get it | Local path |
| --- | --- | --- |
| MM-Fit squat sets | [MM-Fit](https://mmfit.github.io/); only the squat sets are used (see Datasets) | `data/datasets/mmfit_rgb_sets/` |
| FIT3D squats | Not redistributed (copyrighted); register at [FIT3D](https://fit3d.imar.ro/fit3d) | `data/datasets/fit3d_train/` |
| Our form recordings (18 videos) | Not included. The per-rep features extracted from them are in [data/results/form/rep_features.csv](data/results/form/rep_features.csv), which `scripts/form/train_form.py` trains from; the videos are only needed to re-extract features. | `data/form/<view>/<label>/` |
| Trained counter and form-classifier weights | Not included. `make form-train` rebuilds the form classifier from the committed features (it also rewrites `data/results/form/`, and a different scikit-learn version can shift the forest's scores slightly). The counter needs the MM-Fit and FIT3D videos and `scripts/temporal/train_temporal.py`; see [docs/temporal_model.md](docs/temporal_model.md). | `models/` |

Pose caches and other derived files can be regenerated with the commands below.

## Results

**Rep counting**, grouped cross-validation. Each clip is scored by a model
that never saw its subject (FIT3D) or session (MM-Fit):

| Method | MM-Fit, 64 sets: MAE (exact) | FIT3D, 32 clips: MAE (exact) |
| --- | ---: | ---: |
| Midpoint hybrid (2D knee angle) | 6.30 (23%) | 2.13 (22%) |
| 3D knee-angle rule | 0.08 (95%) | 1.28 (38%) |
| **Learned temporal counter** | **0.02 (98%)** | **0.31 (78%)** |

On the held-out test splits, which were scored once after freezing the model
on validation, the learned counter is exact on 15/15 MM-Fit sets and 4/4
FIT3D cameras. The median count delay is 0.066 s.
Tables: [comparison.md](data/results/temporal_model/comparison.md),
[loso_summary.json](data/results/temporal_model/loso_summary.json).

**Form classification**, 148 recorded reps, with each camera view held out in turn:

| Model | Good vs. bad: balanced acc. | Fault type: balanced acc. |
| --- | ---: | ---: |
| Fixed-threshold rule | 0.67 | 0.55 |
| Logistic regression | 0.92 | 0.85 |
| **Random forest** | **0.95** | **0.94** |

Tables and confusion matrices: [data/results/form/](data/results/form/summary.md).
Limitations: the faults were acted, there is no hold-out of unseen people,
and the live counter misses some shallow reps. See the report, Sections 4 and 6.

## Setup

Tested with Python 3.13 (versions in `requirements-tested.txt`). Install the dependencies into `.venv`:

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -c 'from src.pose.stream import ensure_model; ensure_model()'   # pose model
```

The learned-counter demo needs trained weights in `models/`, which are not
included (see above): `temporal_squat_mlp.npz` (counter), `form_forest.joblib`
(form classifier; needs scikit-learn), and the NumPy-only fallbacks
`form_logreg.npz` and `form_logreg_binary.npz`. Without them, use the midpoint
hybrid demo (`make demo`). Building the report PDF also needs `latexmk` and a
TeX installation.

## Run the demo

```sh
# Webcam: learned counter + per-rep form feedback (needs models/); --compare also shows the hybrid count
.venv/bin/python scripts/demo/demo_squat.py --method temporal_model --compare

# Replay a video without a window (needs models/)
.venv/bin/python scripts/demo/demo_squat.py --method temporal_model --headless --source <video>

# Midpoint hybrid counter with reference-calibrated depth
make demo
```

## Reproduce

```sh
make check          # 74 regression tests (no videos needed)
make final-report   # report figures + docs/report/Group_53_Final_Report.pdf
```

| Experiment | Commands | Details |
| --- | --- | --- |
| Squat catalog and label checks (iteration 5) | `scripts/data/build_training_manifest.py`, `scripts/temporal/verify_squat_catalog.py` | [docs/dataset_training.md](docs/dataset_training.md) |
| Hybrid on the catalog, 3D rule, learned counter (iterations 5–7) | `scripts/evaluation/run_squat_catalog.py`, `scripts/temporal/train_temporal.py`, `evaluate_temporal.py`, `compare_methods.py`, `loso_cv.py` | [docs/temporal_model.md](docs/temporal_model.md) |
| Form classifier (iteration 8) | `make form-features`, `make form-train` | [docs/form_classifier.md](docs/form_classifier.md) |
| Midpoint baseline and iterations 1–4 | `make evaluate`, `make report` | [docs/experiments.md](docs/experiments.md), [docs/evaluation.md](docs/evaluation.md) |

Run all commands from the repository root. Training and label checks need
`scipy` and `scikit-learn`; the counter itself runs on NumPy only.

## Repository layout

| Location | Purpose |
| --- | --- |
| src/pose/ | Pose extraction, geometry and caching |
| src/temporal/ | Learned counter: per-frame features, window MLP inference, hysteresis counter |
| src/form/ | Per-rep form features, fixed rule, classifier inference |
| src/squat/ | Midpoint methods and the hybrid counter |
| src/evaluation/ | Input validation and metrics |
| src/visualization/ | Video overlays |
| scripts/demo/ | Webcam and video demo |
| scripts/temporal/ | Catalog verification, training, evaluation, cross-validation |
| scripts/form/ | Form feature extraction and training |
| scripts/evaluation/ | Clip-count and catalog evaluations |
| scripts/data/ | Dataset catalog, pose caching, labeling tools |
| scripts/report/ | Report figures and builds |
| configs/ | Midpoint algorithm parameters |
| docs/ | Method write-ups; `docs/report/` holds the LaTeX reports |
| data/ | Annotations (versioned), results, local datasets and caches; see [data/README.md](data/README.md) |
| models/ | Trained weights (not included; written by the training scripts) |
| tests/ | Regression and integration tests |

Earlier prototypes (phase templates, event labeling) are described in
[docs/legacy](docs/legacy/README.md).

## Credits

- MediaPipe Pose Landmarker / BlazePose (Google)
- MM-Fit (Strömbäck, Huang and Radu, 2020)
- FIT3D (Fieraru et al., CVPR 2021)
- Gym Members Exercise Dataset (Khorasani, Kaggle, 2024,
  [DOI 10.34740/KAGGLE/DSV/9559728](https://www.kaggle.com/dsv/9559728))
- scikit-learn

Full citations and our disclosure of AI-tool use are at the end of the final
report.
