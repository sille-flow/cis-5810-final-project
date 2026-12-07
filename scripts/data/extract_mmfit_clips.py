"""Extract labeled RGB exercise sets from MM-Fit session videos with OpenCV.

MM-Fit's CSV stop_frame is treated as inclusive, matching the project's
existing dataset audit. Each labeled range is sought and decoded by frame
number; reported decoder positions and written frame counts are checked.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_labels(path: Path) -> list[dict]:
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for line_number, row in enumerate(csv.reader(f), start=1):
            if not row:
                continue
            if len(row) < 4:
                raise ValueError(f"{path}:{line_number}: expected start, stop, reps, exercise")
            try:
                start, stop, reps = map(int, row[:3])
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: expected integer frame/count fields") from exc
            exercise = row[3].strip().lower()
            if start < 0 or stop < start or reps < 0 or not exercise:
                raise ValueError(f"{path}:{line_number}: invalid label row {row!r}")
            rows.append({"start_frame": start, "stop_frame": stop,
                         "reps": reps, "exercise": exercise})
    return rows


def extract_session(cv2, session: str, video: Path, labels_path: Path,
                    output: Path, selected: set[str] | None) -> list[dict]:
    rows = read_labels(labels_path)
    if selected is not None:
        rows = [row for row in rows if row["exercise"] in selected]
    if not rows:
        print(f"[{session}] no selected exercises")
        return []
    rows.sort(key=lambda row: (row["start_frame"], row["stop_frame"]))
    for left, right in zip(rows, rows[1:]):
        if right["start_frame"] <= left["stop_frame"]:
            raise ValueError(f"{session}: overlapping labeled frame ranges {left} and {right}")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"Could not open video file: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        cap.release()
        raise ValueError(f"Video has no usable FPS metadata: {video}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    counters: dict[str, int] = {}
    outputs: list[dict] = []
    try:
        for row in rows:
            start, stop = row["start_frame"], row["stop_frame"]
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
                raise RuntimeError(f"{session}: backend refused seek to frame {start}")
            exercise = row["exercise"]
            counters[exercise] = counters.get(exercise, 0) + 1
            clip_id = f"{session}_{exercise}_set{counters[exercise]:02d}"
            clip_dir = output / exercise
            clip_dir.mkdir(parents=True, exist_ok=True)
            out_path = clip_dir / f"{clip_id}.mp4"
            writer = None
            frames_written = 0
            try:
                for frame_idx in range(start, stop + 1):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"{session}: video ended early at frame {frame_idx}")
                    # POS_FRAMES is normally the next frame index after read().
                    # Refuse to silently score a clip if this backend sought inaccurately.
                    decoded_idx = round(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    if decoded_idx != frame_idx:
                        raise RuntimeError(
                            f"{session}: requested frame {frame_idx}, decoder reports {decoded_idx}; "
                            "use a different OpenCV backend or an exact frame-trim workflow"
                        )
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
                        if not writer.isOpened():
                            raise OSError(f"Could not create output video: {out_path}")
                    writer.write(frame)
                    frames_written += 1
            finally:
                if writer is not None:
                    writer.release()
            expected_frames = stop - start + 1
            if frames_written != expected_frames:
                raise RuntimeError(
                    f"{session}/{exercise}: wrote {frames_written} frames, expected {expected_frames}"
                )
            outputs.append({
                "clip_id": clip_id, "session": session,
                "exercise": exercise, "source_video": str(video.resolve()),
                "start_frame": start, "stop_frame_inclusive": stop,
                "fps": f"{fps:.8g}", "truth_reps": row["reps"],
                "frames_written": frames_written, "clip_path": str(out_path.resolve()),
            })
            print(f"Saved {clip_id}: frames {start}–{stop}, {row['reps']} labeled reps")
    finally:
        cap.release()
    return outputs


def extract(args: argparse.Namespace) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install OpenCV in the project environment before extracting clips.") from exc

    root, output = args.dataset_root.resolve(), args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sessions = [f"w{i:02d}" for i in range(21)] if args.sessions == "all" else args.sessions.split(",")
    selected = {item.strip().lower() for item in args.exercises.split(",")} if args.exercises else None
    manifest_rows = []
    for session in sessions:
        session = session.strip()
        if not session.startswith("w") or not session[1:].isdigit():
            raise ValueError(f"Invalid session ID: {session}")
        session_dir = root / session
        video = session_dir / f"{session}_rgb.mp4"
        labels = session_dir / f"{session}_labels.csv"
        if not video.is_file() or not labels.is_file():
            print(f"[{session}] skipped: missing {video.name} or {labels.name}")
            continue
        clips = extract_session(cv2, session, video, labels, output, selected)
        manifest_rows.extend(clips)
        print(f"[{session}] extracted {len(clips)} clips")

    manifest_path = output / "manifest.csv"
    fields = ["clip_id", "session", "exercise", "source_video", "start_frame",
              "stop_frame_inclusive", "fps", "truth_reps", "frames_written", "clip_path"]
    # Merge by sample ID: this script is often run once per session/exercise.
    # Replacing the manifest on each run silently discards earlier label rows.
    previous = {}
    if manifest_path.is_file():
        with manifest_path.open(newline="", encoding="utf-8-sig") as f:
            previous = {row["clip_id"]: row for row in csv.DictReader(f)}
    previous.update({row["clip_id"]: row for row in manifest_rows})
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(previous[key] for key in sorted(previous))
    print(f"Updated manifest with {len(manifest_rows)} extracted rows; total {len(previous)} at {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="Folder with w00/w00_rgb.mp4 and w00_labels.csv, etc.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--exercises", help="Comma-separated names such as squats,pushups,situps")
    parser.add_argument("--sessions", default="all", help="all or comma-separated IDs such as w00,w01")
    args = parser.parse_args()
    extract(args)


if __name__ == "__main__":
    main()
