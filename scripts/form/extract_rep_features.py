"""Iteration D, step 1: turn recorded form sets into one feature row per rep.

Expected layout (one label per video, the label is the set's instruction):

    data/form/videos/<view>/<label>/<any name>.mp4|.mov

    view:   side | front | oblique
    label:  good | shallow | knee_cave | forward_lean

There is no per-person folder. If more than one person recorded and you want
a leave-one-person-out score, pass --manifest with columns
video,view,label,person (person is optional there too).


For each video this caches MediaPipe poses (same cache as the rest of the
project), finds each rep's bottom, and computes src.form.features.FORM_FEATURES.

Segmentation:
  --segmenter offline   (default) clip-normalized 3D knee-angle peaks. Works
                        for all-shallow sets because the threshold is relative.
  --segmenter temporal  the learned live counter (models/temporal_squat_mlp.npz).
                        Shows what the demo would see; it may skip shallow reps.
Both counts are always written so you can report how often the live counter
misses a faulty rep.

Writes data/results/form/rep_features.csv and data/results/form/videos.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.form.features import FORM_FEATURES, find_bottoms, rep_features  # noqa: E402
from src.form.model import LABELS  # noqa: E402

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
VIEWS = {"side", "front", "oblique"}


def discover(root: Path):
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in VIDEO_EXT:
            continue
        parts = p.relative_to(root).parts
        if len(parts) != 3:
            print(f"skip (expected <view>/<label>/file): {p}", file=sys.stderr)
            continue
        view, label = parts[0].lower(), parts[1].lower()
        rows.append(dict(video=str(p), person="all", view=view, label=label))
    return rows


def temporal_events(cache):
    from src.temporal.model import DEFAULT_WEIGHTS, WindowMLP, run_on_cache
    if not DEFAULT_WEIGHTS.is_file():
        return None
    return run_on_cache(cache, WindowMLP())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "data/form/videos")
    ap.add_argument("--manifest", type=Path, help="CSV with video,view,label[,person] (overrides --root)")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/cache/poses")
    ap.add_argument("--model", type=Path, help="MediaPipe .task file (default: project default)")
    ap.add_argument("--segmenter", choices=("offline", "temporal"), default="offline")
    ap.add_argument("--expected", type=int, default=8, help="reps per set, for the count check (0 to skip)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/results/form")
    args = ap.parse_args()

    from src.pose.cache import extract_cached

    if args.manifest:
        videos = [dict(video=r["video"], person=(r.get("person") or "all").strip().lower(), view=r["view"].strip().lower(),
                       label=r["label"].strip().lower()) for r in csv.DictReader(args.manifest.open(encoding="utf-8-sig"))]
    else:
        videos = discover(args.root)
    if not videos:
        sys.exit(f"No videos found under {args.root}. See the docstring for the folder layout.")
    bad = [v for v in videos if v["label"] not in LABELS or v["view"] not in VIEWS]
    for v in bad:
        print(f"warning: unexpected label/view {v['label']}/{v['view']} in {v['video']}", file=sys.stderr)

    args.out.mkdir(parents=True, exist_ok=True)
    rep_rows, video_rows = [], []
    for vi, v in enumerate(videos):
        path = Path(v["video"])
        if not path.is_absolute():
            path = ROOT / path
        cache, cache_path = extract_cached(path, args.cache, args.model)
        t, world = cache["times"], cache["world_landmarks"]
        offline = find_bottoms(t, world)
        events = temporal_events(cache)
        if events is not None:
            temporal_bottoms = []
            for e in events:  # bottom = deepest frame inside the counted down-phase
                m = (t >= e["start_s"] - 0.3) & (t <= e["end_s"])
                temporal_bottoms.append(float(t[m][len(t[m]) // 2]) if m.any() else e["start_s"])
        else:
            temporal_bottoms = None
        bottoms = offline if args.segmenter == "offline" or temporal_bottoms is None else np.asarray(temporal_bottoms)
        prefix = "" if v["person"] == "all" else f"{v['person']}_"
        video_id = f"{prefix}{v['view']}_{v['label']}_{path.stem}"
        video_rows.append(dict(video_id=video_id, video=v["video"], person=v["person"], view=v["view"],
                               label=v["label"], offline_reps=len(offline),
                               temporal_reps="" if events is None else len(events),
                               expected=args.expected or "", cache=str(cache_path)))
        flag = ""
        if args.expected and len(bottoms) != args.expected:
            flag = f"  <-- expected {args.expected}, check this video"
        print(f"[{vi+1}/{len(videos)}] {video_id}: offline={len(offline)} "
              f"temporal={'n/a' if events is None else len(events)}{flag}", flush=True)
        for ri, b in enumerate(bottoms):
            x = rep_features(t, world, float(b))
            row = dict(video_id=video_id, person=v["person"], view=v["view"], label=v["label"],
                       rep=ri, bottom_s=round(float(b), 3))
            row.update({k: (round(float(val), 5) if np.isfinite(val) else "") for k, val in zip(FORM_FEATURES, x)})
            rep_rows.append(row)

    with (args.out / "rep_features.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rep_rows[0]) if rep_rows else ["video_id"])
        w.writeheader(); w.writerows(rep_rows)
    with (args.out / "videos.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(video_rows[0]))
        w.writeheader(); w.writerows(video_rows)
    print(f"\n{len(rep_rows)} reps from {len(video_rows)} videos -> {args.out / 'rep_features.csv'}")
    by = {}
    for r in rep_rows:
        by[(r["label"])] = by.get(r["label"], 0) + 1
    print("reps per label:", by)


if __name__ == "__main__":
    main()
