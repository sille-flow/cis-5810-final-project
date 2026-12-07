"""Join MM-Fit and FIT3D videos with labels and recording metadata.

The result is a catalog for model data loaders: videos are inputs, exercise and
rep counts are targets, while dataset/person/session/camera fields support
grouped splits and per-domain reporting. Metadata IDs are not model features.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# MM-Fit splits reported in the authors' paper. The final test group is the
# paper's cross-subject test set; test_seen is retained as a separate diagnostic.
MMFIT_SPLITS = {
    **{f"w{i:02d}": "train" for i in (1, 2, 3, 4, 6, 7, 8, 16, 17, 18)},
    **{f"w{i:02d}": "val" for i in (14, 15, 19)},
    **{f"w{i:02d}": "test_seen" for i in (9, 10, 11)},
    **{f"w{i:02d}": "test" for i in (0, 5, 12, 13, 20)},
}

# The local FIT3D copy contains only the official eight training subjects.
# This deterministic internal split is small; report per-subject results too.
FIT3D_SPLITS = {
    **{subject: "train" for subject in ("s03", "s04", "s05", "s07", "s08", "s09")},
    "s10": "val",
    "s11": "test",
}

FAMILY = {
    "squat": "squat", "squats": "squat",
    "pushup": "pushup", "pushups": "pushup",
    "situps": "situp",
    "bicep_curls": "biceps_curl", "dumbbell_biceps_curls": "biceps_curl",
    "dumbbell_shoulder_press": "shoulder_press",
    "dumbbell_overhead_shoulder_press": "shoulder_press",
    "lateral_shoulder_raises": "lateral_raise", "side_lateral_raise": "lateral_raise",
}

FIELDS = [
    "sample_id", "dataset", "clip_path", "exercise_family", "exercise_variant",
    "rep_count", "rep_count_source", "participant_id", "session_id", "camera_id",
    "view", "split", "split_group", "fps", "source_start_frame", "source_stop_frame",
    "annotation_path", "pose_gt_path", "camera_params_path",
]


def video_fps(path: Path) -> float:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if fps <= 0:
        raise ValueError(f"Invalid FPS metadata: {path}")
    return fps


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def record(sample_id: str, dataset: str, path: Path, exercise: str, count: int,
           count_source: str, participant: str, session: str, camera: str,
           view: str, split: str, split_group: str, fps: float,
           start: str = "", stop: str = "", annotation_path: str = "",
           pose_gt_path: str = "", camera_params_path: str = "") -> dict:
    return {
        "sample_id": sample_id, "dataset": dataset, "clip_path": relative(path),
        "exercise_family": FAMILY.get(exercise, exercise), "exercise_variant": exercise,
        "rep_count": count, "rep_count_source": count_source,
        "participant_id": participant, "session_id": session, "camera_id": camera,
        "view": view, "split": split, "split_group": split_group,
        "fps": f"{fps:.6g}", "source_start_frame": start,
        "source_stop_frame": stop, "annotation_path": annotation_path,
        "pose_gt_path": pose_gt_path, "camera_params_path": camera_params_path,
    }


def read_mmfit_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for line_no, row in enumerate(csv.reader(f), start=1):
            if not row:
                continue
            if len(row) < 4:
                raise ValueError(f"{path}:{line_no}: expected start, stop, reps, exercise")
            start, stop, reps = (int(value) for value in row[:3])
            exercise = row[3].strip().lower()
            if start < 0 or stop < start or reps < 0 or not exercise:
                raise ValueError(f"{path}:{line_no}: invalid row {row!r}")
            rows.append({"start": start, "stop": stop, "count": reps, "exercise": exercise})
    return rows


def mmfit_records(clips_root: Path, labels_root: Path) -> list[dict]:
    records = []
    for session in sorted(MMFIT_SPLITS):
        labels_path = labels_root / f"{session}_labels.csv"
        if not labels_path.is_file():
            raise FileNotFoundError(f"Missing MM-Fit label file: {labels_path}")
        counters: dict[str, int] = {}
        rows = read_mmfit_rows(labels_path)
        for row in rows:
            exercise = row["exercise"]
            counters[exercise] = counters.get(exercise, 0) + 1
            clip_id = f"{session}_{exercise}_set{counters[exercise]:02d}"
            video = clips_root / exercise / f"{clip_id}.mp4"
            if not video.is_file():
                # Only index the subset of exercises the user extracted.
                continue
            records.append(record(
                sample_id=f"mmfit_{clip_id}", dataset="mmfit", path=video,
                exercise=exercise, count=row["count"], count_source="session_labels_csv",
                participant="unknown", session=session, camera="rgb_session_camera",
                view="fixed_view", split=MMFIT_SPLITS[session],
                split_group=f"mmfit_{session}", fps=video_fps(video),
                start=str(row["start"]), stop=str(row["stop"]),
                annotation_path=relative(labels_path),
            ))
    return records


def fit3d_records(root: Path) -> list[dict]:
    records = []
    subjects = sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("s"))
    for subject_dir in subjects:
        subject = subject_dir.name
        if subject not in FIT3D_SPLITS:
            print(f"Skipping unassigned FIT3D subject {subject}")
            continue
        ann_path = subject_dir / "rep_ann.json"
        if not ann_path.is_file():
            raise FileNotFoundError(f"Missing FIT3D annotations: {ann_path}")
        annotations = json.loads(ann_path.read_text(encoding="utf-8"))
        videos_root = subject_dir / "videos"
        for video in sorted(videos_root.glob("*/*.mp4")):
            camera = video.parent.name
            exercise = video.stem.lower()
            marks = annotations.get(exercise)
            if not marks:
                print(f"Skipping {video}: no rep_ann entry for {exercise}")
                continue
            # FIT3D's rep_ann is cyclical point annotation, not a list of
            # start/end pairs. Its marker count is used only as the clip count.
            records.append(record(
                sample_id=f"fit3d_{subject}_{camera}_{exercise}", dataset="fit3d",
                path=video, exercise=exercise, count=len(marks),
                count_source="rep_ann_marker_count", participant=subject,
                session=subject, camera=camera, view="camera_id_only",
                split=FIT3D_SPLITS[subject], split_group=f"fit3d_{subject}",
                fps=video_fps(video),
                annotation_path=relative(ann_path),
                pose_gt_path=(relative(subject_dir / "joints3d_25" / f"{exercise}.json")
                              if (subject_dir / "joints3d_25" / f"{exercise}.json").is_file() else ""),
                camera_params_path=(relative(subject_dir / "camera_parameters" / camera /
                                             f"{exercise}.json")
                                    if (subject_dir / "camera_parameters" / camera /
                                        f"{exercise}.json").is_file() else ""),
            ))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmfit-clips", type=Path,
                        default=ROOT / "data/datasets/mmfit_rgb_sets")
    parser.add_argument("--mmfit-labels", type=Path,
                        default=ROOT / "data/datasets/mmfit_rgb_sets/labels")
    parser.add_argument("--fit3d-train", type=Path,
                        default=ROOT / "data/datasets/fit3d_train/train")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/datasets/training_manifest.csv")
    args = parser.parse_args()
    records = mmfit_records(args.mmfit_clips.resolve(), args.mmfit_labels.resolve())
    records.extend(fit3d_records(args.fit3d_train.resolve()))
    records.sort(key=lambda row: (row["dataset"], row["split"], row["sample_id"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} indexed videos to {args.output.resolve()}")
    for key in sorted({(r["dataset"], r["split"], r["exercise_family"]) for r in records}):
        n = sum((r["dataset"], r["split"], r["exercise_family"]) == key for r in records)
        print(f"{key[0]:6s} {key[1]:14s} {key[2]:18s} {n:4d} clips")


if __name__ == "__main__":
    main()
