# Earlier experiments

These tools were used for earlier approaches. For the current counter, see
[the evaluation workflow](../experiments.md).

| Workflow | Entry point | Notes |
| --- | --- | --- |
| Detailed event labels | scripts/experimental/export_event_annotations.py | Uses data/annotations/legacy/squat_annotations.csv |
| Event-level experiment | scripts/experimental/run_event_experiment.py | Needs per-repetition ground truth; see event_experiments.md |
| MM-Fit audit | scripts/experimental/audit_mmfit.py | Dataset inventory only; no MediaPipe skeleton adapter |
| Phase templates | scripts/experimental/build_template.py | Older PCA phase prototype |
| Phase-matcher demo | scripts/experimental/run_live.py | Can generate synthetic reference examples |
| Prototype video evaluator | scripts/experimental/evaluate_videos.py | Evaluates the older phase matcher |
| Notebook | notebooks/experimental_phase_matcher.ipynb | Earlier reference-phase demonstration |

[event_labeling.md](event_labeling.md) and [event_experiments.md](event_experiments.md)
describe the event-label workflow. Run commands from the repository root.
