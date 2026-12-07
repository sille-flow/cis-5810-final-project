"""Manually mark repetition intervals in a video using an OpenCV review window.

Keys: space play/pause; left/right step a frame; a/d step 30 frames;
[ mark rep start; ] mark rep end; 1 acceptable, 2 shallow, 3 unclear,
n not applicable; z undo last saved rep; q save and quit.

Depth labels are intended only for a view where squat depth can actually be
judged. MM-Fit's set labels do not provide form/depth ground truth.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def atomic_write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fields = ["clip_id", "exercise", "rep_index", "start_frame", "end_frame",
              "start_s", "end_s", "depth_label", "notes"]
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def annotate(args: argparse.Namespace) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install OpenCV in the project environment to use the label window.") from exc

    video = args.video.resolve()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or fps <= 0:
        cap.release()
        raise SystemExit("Video has no usable frame rate.")

    clip_id = args.clip_id or video.stem
    exercise = args.exercise.lower()
    output = args.output or Path("data/annotations/mmfit_reps") / f"{clip_id}_reps.csv"
    rows: list[dict] = []
    frame_idx = 0
    start_frame: int | None = None
    end_frame: int | None = None
    playing = False
    delay_ms = max(1, round(1000 / fps))
    title = f"Label repetitions — {clip_id}"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            frame_idx = max(0, total - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            playing = False
        pending = f"pending {start_frame}->{end_frame}" if start_frame is not None else "no pending rep"
        lines = [
            f"{clip_id} | {exercise} | frame {frame_idx}/{max(0,total-1)} | {frame_idx/fps:.2f}s",
            "space play/pause | left/right frame | a/d +/-30 frames | [ start | ] end",
            "1 acceptable | 2 shallow | 3 unclear | n not applicable | z undo | q save/quit",
            f"saved reps: {len(rows)} | {pending}",
        ]
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (12, 28 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, line, (12, 28 + i * 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(title, frame)
        key_raw = cv2.waitKeyEx(delay_ms if playing else 0)
        if key_raw == -1:
            frame_idx = min(frame_idx + 1, max(0, total - 1))
            continue
        key = key_raw & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            playing = not playing
        elif key_raw in (81, 2424832, 65361, 63234):  # left arrow
            playing = False
            frame_idx = max(0, frame_idx - 1)
        elif key_raw in (83, 2555904, 65363, 63235):  # right arrow
            playing = False
            frame_idx = min(max(0, total - 1), frame_idx + 1)
        elif key == ord("a"):
            playing = False
            frame_idx = max(0, frame_idx - 30)
        elif key == ord("d"):
            playing = False
            frame_idx = min(max(0, total - 1), frame_idx + 30)
        elif key == ord("["):
            start_frame, end_frame = frame_idx, None
            playing = False
        elif key == ord("]"):
            if start_frame is None:
                print("Mark a start with [ before marking the end.")
            elif frame_idx < start_frame:
                print("End must be at or after start; reposition and press ] again.")
            else:
                end_frame = frame_idx
                playing = False
        elif key in (ord("1"), ord("2"), ord("3"), ord("n")):
            if start_frame is None or end_frame is None:
                print("Mark both [ start and ] end before assigning a label.")
                continue
            quality = {ord("1"): "acceptable", ord("2"): "shallow",
                       ord("3"): "unclear", ord("n"): "not_applicable"}[key]
            if exercise not in {"squat", "squats"} and quality != "not_applicable":
                print("Depth labels apply only to squat clips; press n for other exercises.")
                continue
            idx = len(rows) + 1
            rows.append({
                "clip_id": clip_id, "exercise": exercise, "rep_index": idx,
                "start_frame": start_frame, "end_frame": end_frame,
                "start_s": f"{start_frame / fps:.6f}", "end_s": f"{end_frame / fps:.6f}",
                "depth_label": quality, "notes": "",
            })
            atomic_write(output, rows)
            print(f"Saved rep {idx}: {start_frame/fps:.2f}s–{end_frame/fps:.2f}s ({quality})")
            start_frame, end_frame = None, None
        elif key == ord("z"):
            if rows:
                removed = rows.pop()
                atomic_write(output, rows)
                print(f"Removed rep {removed['rep_index']}")
            start_frame, end_frame = None, None

    atomic_write(output, rows)
    cap.release()
    cv2.destroyWindow(title)
    print(f"Saved {len(rows)} repetitions to {output.resolve()}")
    if args.expected_reps is not None and len(rows) != args.expected_reps:
        print(f"Review needed: annotated {len(rows)} reps; set label says {args.expected_reps}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--clip-id")
    parser.add_argument("--exercise", required=True, help="MM-Fit label, e.g. squats, pushups, situps")
    parser.add_argument("--expected-reps", type=int,
                        help="Optional check against the rep total in the MM-Fit set label")
    parser.add_argument("--output", type=Path)
    annotate(parser.parse_args())


if __name__ == "__main__":
    main()
