# Offline counting comparison (squats)

Counts: FIT3D = rep_ann markers - 1; MM-Fit = set count. Hybrid = existing hard-coded 2D counter, unchanged parameters. Temporal = learned window MLP, trained on train, selected on val, test run once.

| Dataset / split | Clips | Hybrid MAE | Hybrid exact | 3D-angle rule MAE | Temporal MAE | Temporal exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fit3d / test | 4 | 1.50 | 2/4 | 1.25 | 0.00 | 4/4 |
| fit3d / train (fit data) | 24 | 2.08 | 4/24 |  | 0.00 | 24/24 |
| fit3d / val | 4 | 3.00 | 1/4 | 0.75 | 0.00 | 4/4 |
| mmfit / test | 15 | 3.87 | 7/15 | 0.2667 | 0.00 | 15/15 |
| mmfit / test_seen | 9 | 5.44 | 2/9 |  | 0.00 | 9/9 |
| mmfit / train (fit data) | 31 | 6.87 | 6/31 |  | 0.00 | 31/31 |
| mmfit / val | 9 | 9.22 | 0/9 | 0.1111 | 0.11 | 8/9 |

Held-out rows are `test` (and MM-Fit `test_seen`, same people as training). `train` rows are what the model was fit on and say nothing about generalization.

## Temporal-model diagnostics (test)

- Event matching vs timing labels: precision 1.0, recall 1.0 (170 reps).
- Count delay (MM-Fit): median 0.066 s, p90 0.1 s after the rep leaves the lower half.
- With 4 random 0.2-0.8 s pose dropouts per clip (5 seeds): MM-Fit MAE 0.2667, FIT3D MAE 0.4. A dropout during the bottom of a rep can lose that rep.

## Worst hybrid errors (held-out)

| Clip | True | Hybrid | Temporal |
| --- | ---: | ---: | ---: |
| mmfit_w12_squats_set01 | 10 | 0 | 10 |
| mmfit_w13_squats_set02 | 10 | 0 | 10 |
| mmfit_w13_squats_set03 | 10 | 0 | 10 |
| mmfit_w09_squats_set01 | 10 | 0 | 10 |
| mmfit_w09_squats_set03 | 10 | 0 | 10 |
| mmfit_w11_squats_set03 | 10 | 0 | 10 |
| mmfit_w12_squats_set02 | 10 | 1 | 10 |
| mmfit_w13_squats_set01 | 10 | 1 | 10 |
