# Per-rep form classifier (iteration D)

148 reps; views: front, oblique, side.
Reps per label: good 50, shallow 50, forward_lean 48.

Rule = fixed thresholds, no training (same numbers under every protocol). Video hold-out keeps the same person and views in training, so it is optimistic.

## binary

| Protocol | Model | Balanced acc. | Macro F1 | Recall good | Recall bad |
| --- | --- | ---: | ---: | ---: | ---: |
| none (rule) | rule | 0.67 | 0.57 | 0.98 | 0.37 |
| leave-one-view-out | logreg | 0.92 | 0.90 | 0.98 | 0.87 |
| leave-one-view-out | forest | 0.95 | 0.95 | 0.96 | 0.95 |
| leave-one-video-out | logreg | 0.94 | 0.93 | 0.96 | 0.93 |
| leave-one-video-out | forest | 0.95 | 0.95 | 0.94 | 0.96 |

## fault

| Protocol | Model | Balanced acc. | Macro F1 | Recall good | Recall shallow | Recall forward_lean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| none (rule) | rule | 0.55 | 0.50 | 0.98 | 0.08 | 0.60 |
| leave-one-view-out | logreg | 0.85 | 0.85 | 1.00 | 0.98 | 0.58 |
| leave-one-view-out | forest | 0.94 | 0.94 | 0.98 | 0.98 | 0.85 |
| leave-one-video-out | logreg | 0.91 | 0.91 | 0.96 | 0.98 | 0.79 |
| leave-one-video-out | forest | 0.94 | 0.94 | 0.96 | 0.98 | 0.88 |

