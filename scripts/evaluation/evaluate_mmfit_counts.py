"""Compare predicted counts with labeled rep totals in a dataset manifest.

The manifest may be the MM-Fit extraction manifest or the unified training
manifest. Predictions CSV must contain sample_id (or clip_id),predicted_reps. If it also contains
predicted_acceptable_depth_reps, the tool scores it only where manually labeled
rep rows contain no unclear or not-applicable depth values.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def scores(pairs: list[tuple[int, int]]) -> dict:
    if not pairs:
        return {"clips": 0, "mae": None, "exact_accuracy": None, "within_one_accuracy": None}
    errors = [abs(pred - truth) for truth, pred in pairs]
    n = len(pairs)
    return {
        "clips": n,
        "mae": round(sum(errors) / n, 4),
        "exact_accuracy": round(sum(e == 0 for e in errors) / n, 4),
        "within_one_accuracy": round(sum(e <= 1 for e in errors) / n, 4),
    }


def interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return overlap / union if union > 0 else 0.0


def ordered_match_count(ground_truth: list[tuple[float, float]],
                        predictions: list[tuple[float, float]], threshold: float) -> int:
    """Maximum order-preserving one-to-one interval matches (dynamic programming)."""
    g, p = len(ground_truth), len(predictions)
    dp = [[0] * (p + 1) for _ in range(g + 1)]
    for i in range(1, g + 1):
        for j in range(1, p + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            if interval_iou(ground_truth[i - 1], predictions[j - 1]) >= threshold:
                best = max(best, dp[i - 1][j - 1] + 1)
            dp[i][j] = best
    return dp[g][p]


def evaluate(manifest: Path, predictions: Path, output: Path | None,
             annotations_dir: Path | None = None, event_predictions: Path | None = None,
             iou_threshold: float = 0.3, exercises: set[str] | None = None,
             split: str | None = None, datasets: set[str] | None = None) -> dict:
    truth_rows = read_csv(manifest)
    prediction_rows = read_csv(predictions)
    def id_of(row: dict) -> str:
        return (row.get("sample_id") or row.get("clip_id") or "").strip()

    truth = {}
    all_manifest_ids = set()
    for row in truth_rows:
        clip_id = id_of(row)
        if clip_id in truth:
            raise ValueError(f"Duplicate clip_id in manifest: {clip_id}")
        count_text = row.get("rep_count", row.get("truth_reps", "")).strip()
        if not count_text:
            continue
        all_manifest_ids.add(clip_id)
        exercise = row.get("exercise_family", row.get("exercise", "unknown"))
        dataset = row.get("dataset", "mmfit")
        if exercises is not None and exercise not in exercises:
            continue
        if split is not None and row.get("split") != split:
            continue
        if datasets is not None and dataset not in datasets:
            continue
        truth[clip_id] = (int(count_text), exercise, dataset)
    if not truth:
        raise ValueError("No labeled manifest rows match the requested exercise/dataset/split filters")

    preds = {}
    for row in prediction_rows:
        clip_id = id_of(row)
        if not clip_id:
            raise ValueError("Prediction rows need sample_id or clip_id")
        if clip_id in preds:
            raise ValueError(f"Duplicate clip_id in predictions: {clip_id}")
        value = row.get("predicted_reps", "").strip()
        if value:
            preds[clip_id] = int(value)

    missing = sorted(set(truth) - set(preds))
    extra = sorted(set(preds) - all_manifest_ids)
    if missing:
        raise ValueError(f"Missing predictions for {len(missing)} manifest clips: {', '.join(missing[:8])}")
    pairs_by_exercise, pairs_by_dataset, pairs_by_dataset_exercise = defaultdict(list), defaultdict(list), defaultdict(list)
    errors = []
    for clip_id, (actual, exercise, dataset) in truth.items():
        predicted = preds[clip_id]
        pairs_by_exercise[exercise].append((actual, predicted))
        pairs_by_dataset[dataset].append((actual, predicted))
        pairs_by_dataset_exercise[(dataset, exercise)].append((actual, predicted))
        errors.append({"clip_id": clip_id, "dataset": dataset, "exercise": exercise, "truth_reps": actual,
                       "predicted_reps": predicted, "absolute_error": abs(actual - predicted)})
    report = {
        "manifest": str(manifest.resolve()),
        "predictions": str(predictions.resolve()),
        "filters": {"exercises": sorted(exercises) if exercises else None,
                    "split": split, "datasets": sorted(datasets) if datasets else None},
        "overall": scores([(x["truth_reps"], x["predicted_reps"]) for x in errors]),
        "by_exercise": {name: scores(pairs) for name, pairs in sorted(pairs_by_exercise.items())},
        "by_dataset": {name: scores(pairs) for name, pairs in sorted(pairs_by_dataset.items())},
        "by_dataset_exercise": {
            f"{dataset}/{exercise}": scores(pairs)
            for (dataset, exercise), pairs in sorted(pairs_by_dataset_exercise.items())
        },
        "unmatched_prediction_ids": extra,
        "per_clip": errors,
        "metric_note": "Predictions must be produced without tuning on these evaluated sets. Split by participant/session, not by camera view or individual set alone.",
    }
    if annotations_dir is not None or event_predictions is not None:
        if annotations_dir is None or event_predictions is None:
            raise ValueError("Event metrics require both --annotations-dir and --event-predictions")
        gt_events = defaultdict(list)
        manual_labels = {}
        for clip_id in truth:
            path = annotations_dir / f"{clip_id}_reps.csv"
            if not path.is_file():
                continue
            clip_rows = read_csv(path)
            manual_labels[clip_id] = clip_rows
            for row in clip_rows:
                gt_events[clip_id].append((float(row["start_s"]), float(row["end_s"])))
        if not manual_labels:
            raise ValueError(f"No per-repetition annotation files found in {annotations_dir}")
        pred_events = defaultdict(list)
        for row in read_csv(event_predictions):
            pred_events[id_of(row)].append((float(row["start_s"]), float(row["end_s"])))
        event_ids = set(manual_labels)
        matched = sum(ordered_match_count(gt_events[cid], pred_events[cid], iou_threshold)
                      for cid in event_ids)
        n_gt = sum(len(gt_events[cid]) for cid in event_ids)
        n_pred = sum(len(pred_events[cid]) for cid in event_ids)
        precision = matched / n_pred if n_pred else 0.0
        recall = matched / n_gt if n_gt else 0.0
        report["event_metrics"] = {
            "iou_threshold": iou_threshold, "matched_events": matched,
            "ground_truth_events": n_gt, "predicted_events": n_pred,
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4)
                 if precision + recall else 0.0,
        }
        depth_pairs = []
        for clip_id in manual_labels:
            rows = manual_labels[clip_id]
            labels = [row.get("depth_label", "").strip() for row in rows]
            predicted_depth = next((row.get("predicted_acceptable_depth_reps", "").strip()
                                    for row in prediction_rows if id_of(row) == clip_id), "")
            if labels and all(label in {"acceptable", "shallow"} for label in labels) and predicted_depth:
                depth_pairs.append((sum(label == "acceptable" for label in labels), int(predicted_depth)))
        report["manual_depth_count_metrics"] = scores(depth_pairs)
    rendered = json.dumps(report, indent=2)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote metrics to {output.resolve()}")
    else:
        print(rendered)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="MM-Fit or unified training manifest CSV")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="CSV with sample_id (or clip_id),predicted_reps")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--annotations-dir", type=Path,
                        help="Folder of per-clip *_reps.csv files from label_repetitions.py")
    parser.add_argument("--event-predictions", type=Path,
                        help="CSV with clip_id,start_s,end_s for one row per predicted rep")
    parser.add_argument("--event-iou", type=float, default=0.3,
                        help="Minimum temporal interval IoU for a matched repetition")
    parser.add_argument("--exercises", help="Optional comma-separated exercise families, e.g. squat")
    parser.add_argument("--split", help="Optional split filter such as train, val, or test")
    parser.add_argument("--datasets", help="Optional comma-separated datasets such as mmfit,fit3d")
    args = parser.parse_args()
    if not 0 < args.event_iou <= 1:
        parser.error("--event-iou must be in (0, 1]")
    exercises = {item.strip() for item in args.exercises.split(",")} if args.exercises else None
    datasets = {item.strip() for item in args.datasets.split(",")} if args.datasets else None
    evaluate(args.manifest, args.predictions, args.output,
             args.annotations_dir, args.event_predictions, args.event_iou, exercises,
             args.split, datasets)


if __name__ == "__main__":
    main()
