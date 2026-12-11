# Post-midpoint hybrid comparison

Exploratory post-midpoint development experiment on previously inspected clips; not independent validation of the new counter.

Evaluation: 6 clips. Calibration: 1 separate clip(s).
Participant-disjoint: False. Identity unknown: True.

| Method | Count MAE | Exact count fraction | Depth-labeled clips | Depth count MAE |
|---|---:|---:|---:|---:|
| baseline | 2.167 | 0.167 | 6 | 1.500 |
| confidence_2d | 1.000 | 0.167 | 6 | 1.833 |
| reference_3d | 1.000 | 0.333 | 6 | 2.333 |
| temporal_3d | 1.000 | 0.333 | 6 | 2.333 |
| hybrid_2d | 0.667 | 0.333 | 6 | 2.000 |

No per-repetition detection or shallow-classification F1 is computed from clip totals.
Blank human depth totals are excluded from depth metrics; they are not zeros.

Extraction and algorithms timed separately; excludes decoding/rendering, not end-to-end webcam latency.

Inspect per_clip.csv and failure_review.csv for coverage, uncertainty and individual count errors.

Accepted-depth counts include only decided acceptable predictions. Unclear events are counted as attempts; a zero accepted-depth count with unclear events does not mean all attempts were shallow.

| Method | Depth-unclear events | Depth decision fraction |
|---|---:|---:|
| baseline | 0 | 1.000 |
| confidence_2d | 0 | 1.000 |
| reference_3d | 0 | 1.000 |
| temporal_3d | 0 | 1.000 |
| hybrid_2d | 2 | 0.846 |
