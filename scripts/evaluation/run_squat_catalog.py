"""Run the current squat counter on squat clips from the unified catalog.

The catalog handles source-specific paths and labels. Results retain dataset,
split, person/session, and camera metadata so cross-source scores stay visible.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.clip_counts import validate_config
from src.pose.cache import extract_cached
from src.squat.hybrid import run_hybrid


def load_rows(path: Path, split: str, datasets: set[str] | None) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Manifest has no rows: {path}")
    required = {"sample_id", "dataset", "clip_path", "exercise_family", "rep_count",
                "participant_id", "session_id", "camera_id", "split"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Manifest missing columns: {', '.join(sorted(missing))}")
    selected = [r for r in rows
                if r["exercise_family"].strip().lower() == "squat"
                and (split == "all" or r["split"] == split)
                and (datasets is None or r["dataset"] in datasets)]
    ids = [r["sample_id"] for r in selected]
    if len(ids) != len(set(ids)):
        raise ValueError("Selected manifest rows have duplicate sample_id values")
    for row in selected:
        row["path"] = (ROOT / row["clip_path"]).resolve()
        if not row["path"].is_file():
            raise FileNotFoundError(f'{row["sample_id"]}: missing {row["path"]}')
        count = row["rep_count"].strip()
        row["true_count"] = int(count) if count else None
    if not selected:
        raise ValueError("No squat clips match the requested split/dataset filters")
    return selected


def summarize(rows: list[dict]) -> dict:
    labeled = [r for r in rows if r["true_count"] is not None]
    errors = [r["abs_count_error"] for r in labeled]
    total = len(rows)
    predicted = sum(r["predicted_count"] for r in rows)
    unclear = sum(r["unclear_depth"] for r in rows)
    return {
        "clips": total,
        "labeled_clips": len(labeled),
        "count_mae": round(float(np.mean(errors)), 4) if errors else None,
        "exact_count_fraction": round(sum(e == 0 for e in errors) / len(errors), 4) if errors else None,
        "predicted_reps": predicted,
        "unclear_depth_events": unclear,
        "depth_decision_fraction": round((predicted - unclear) / predicted, 4) if predicted else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/datasets/training_manifest.csv")
    parser.add_argument("--split", choices=("all", "train", "val", "test", "test_seen"), default="all")
    parser.add_argument("--datasets", help="Optional comma-separated list, e.g. mmfit,fit3d")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--reference", type=Path,
                        help="Optional calibrated reference.json; without it, depth is unclear")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache/poses")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "data/results/squat_catalog")
    parser.add_argument("--check", action="store_true", help="Validate inputs and summarize selected clips only")
    args = parser.parse_args()

    datasets = {item.strip() for item in args.datasets.split(",")} if args.datasets else None
    rows = load_rows(args.manifest.resolve(), args.split, datasets)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    if args.check:
        groups = defaultdict(int)
        for row in rows:
            groups[(row["dataset"], row["split"])] += 1
        print(f"Inputs valid: {len(rows)} squat clips")
        for (dataset, split), n in sorted(groups.items()):
            print(f"{dataset:8s} {split:12s} {n:4d} clips")
        if reference is None:
            print("No reference supplied: counting runs; depth labels will be unclear.")
        return

    predictions, all_events = [], {}
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {row['sample_id']} ({row['dataset']}/{row['split']})", flush=True)
        cache, cache_path = extract_cached(row["path"], args.cache, args.model)
        events, _, runtime = run_hybrid(cache, config, reference)
        count = len(events)
        true_count = row["true_count"]
        record = {
            "sample_id": row["sample_id"], "dataset": row["dataset"], "split": row["split"],
            "participant_id": row["participant_id"], "session_id": row["session_id"],
            "camera_id": row["camera_id"], "clip_path": row["clip_path"],
            "true_count": true_count, "predicted_count": count,
            "abs_count_error": abs(count - true_count) if true_count is not None else None,
            "acceptable_depth": sum(e["label"] == "acceptable" for e in events),
            "shallow_depth": sum(e["label"] == "shallow" for e in events),
            "unclear_depth": sum(e["label"] == "unclear" for e in events),
            "usable_2d_fraction": float(np.isfinite(cache["angles"]).mean()),
            "pose_median_ms": float(np.median(cache["extraction_ms"])),
            "counter_median_ms": float(np.median(runtime)),
            "cache_path": str(cache_path.resolve()),
        }
        predictions.append(record)
        all_events[row["sample_id"]] = events

    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(predictions[0])
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)
    (args.out / "events.json").write_text(json.dumps(all_events, indent=2) + "\n", encoding="utf-8")
    by_dataset_split = defaultdict(list)
    for row in predictions:
        by_dataset_split[(row["dataset"], row["split"])].append(row)
    report = {
        "manifest": str(args.manifest.resolve()), "split_filter": args.split,
        "dataset_filter": sorted(datasets) if datasets else None,
        "config": config, "reference": str(args.reference.resolve()) if args.reference else None,
        "overall": summarize(predictions),
        "by_dataset_split": {
            f"{dataset}/{split}": summarize(group)
            for (dataset, split), group in sorted(by_dataset_split.items())
        },
        "interpretation": "Exploratory results; do not treat train-split scores as generalization. Compare datasets and held-out splits separately.",
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["by_dataset_split"], indent=2))


if __name__ == "__main__":
    main()
