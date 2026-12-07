"""Step 1: verify squat counts and derive per-rep timing labels.

Reads the unified manifest, loads (or creates) MediaPipe pose caches, and writes

* data/datasets/squat_catalog.csv      one row per squat clip with a verified
                                        count target and label status
* data/annotations/squat_rep_events.csv per-rep start/bottom/end seconds
* data/annotations/squat_label_review.md exclusions and clips needing review

FIT3D: rep_ann.json markers are rep *boundaries* (standing points). N markers
bracket N-1 squats; the barbell pick-up/put-down outside the markers is not a
rep. MM-Fit: set counts come from the label CSV; rep timing is derived from the
clip-normalized knee-angle signal and accepted only when the detected number
of bottoms equals the set count ("auto_verified"). Otherwise the clip keeps its
set count for evaluation but is excluded from timing-label training.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.pose.cache import extract_cached
from src.temporal.signals import TARGET_FPS, depth_signal, detect_bottoms, rep_segments


def fit3d_events(row, grid, depth):
    markers = json.loads((ROOT / row["annotation_path"]).read_text())[row["exercise_variant"]]
    fps = float(row["fps"])
    t = np.asarray(markers, float) / fps
    events = []
    for a, b in zip(t[:-1], t[1:]):
        m = (grid >= a) & (grid <= b)
        if not m.any() or not np.isfinite(depth[m]).any():
            bottom = (a + b) / 2
            peak = np.nan
        else:
            i = np.nanargmax(np.where(m, depth, -np.inf))
            bottom, peak = grid[i], depth[i]
        events.append(dict(start_s=a, bottom_s=bottom, end_s=b, peak_depth=peak))
    return events, len(markers)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/datasets/training_manifest.csv")
    ap.add_argument("--cache", type=Path, default=ROOT / "data/cache/poses")
    ap.add_argument("--model", type=Path)
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(args.manifest.open(encoding="utf-8-sig"))
            if r["exercise_family"].strip().lower() == "squat"]
    catalog, events_out, review = [], [], []
    for r in rows:
        cache, cache_path = extract_cached(ROOT / r["clip_path"], args.cache, args.model)
        grid, depth, src = depth_signal(cache, prefer="world")
        coverage = float(np.isfinite(cache["angles"]).mean())
        pose_found = float(np.isfinite(cache["image_landmarks"][:, 0, 0]).mean())
        manifest_count = int(r["rep_count"])
        bottoms, prom = detect_bottoms(depth)
        rec = dict(r)
        rec.update(manifest_rep_count=manifest_count, pose_found_fraction=round(pose_found, 3),
                   knee_2d_fraction=round(coverage, 3), signal_source=src,
                   detected_bottoms=len(bottoms), duration_s=round(float(grid[-1]), 2),
                   cache_file=cache_path.name)
        if r["dataset"] == "fit3d":
            ev, n_markers = fit3d_events(r, grid, depth)
            rec["rep_count"] = len(ev)
            rec["rep_count_source"] = "rep_ann_markers_minus_1"
            inside = [b for b in grid[bottoms] if ev[0]["start_s"] <= b <= ev[-1]["end_s"]]
            ok = len(inside) == len(ev)
            rec["timing_label_status"] = "markers" if ok else "markers_signal_mismatch"
            if not ok:
                review.append((r["sample_id"], f"{len(inside)} signal bottoms between markers vs {len(ev)} reps"))
            src_name = "fit3d_rep_ann"
        else:
            if len(bottoms) != manifest_count:
                # fall back to the 2D image angle if it matches the set count
                g2, d2, s2 = depth_signal(cache, prefer="image")
                b2, _ = detect_bottoms(d2)
                if len(b2) == manifest_count:
                    grid, depth, src, bottoms = g2, d2, s2, b2
                    rec["signal_source"] = s2
            if len(bottoms) == manifest_count:
                segs = rep_segments(depth, bottoms)
                ev = [dict(start_s=grid[s], bottom_s=grid[b], end_s=grid[e], peak_depth=depth[b])
                      for (s, e), b in zip(segs, bottoms)]
                rec["timing_label_status"] = "auto_verified"
            else:
                ev = []
                rec["timing_label_status"] = "needs_review"
                review.append((r["sample_id"], f"{len(bottoms)} signal bottoms vs set count {manifest_count}"))
            rec["rep_count"] = manifest_count
            src_name = "mmfit_signal_auto"
        if pose_found < 0.5:
            rec["timing_label_status"] = "excluded_no_pose"
            review.append((r["sample_id"], f"pose found in only {pose_found:.0%} of frames"))
        rec["detected_bottoms"] = len(bottoms)
        catalog.append(rec)
        for k, e in enumerate(ev):
            events_out.append(dict(sample_id=r["sample_id"], rep_index=k + 1,
                                   start_s=round(float(e["start_s"]), 3), bottom_s=round(float(e["bottom_s"]), 3),
                                   end_s=round(float(e["end_s"]), 3),
                                   peak_depth=None if not np.isfinite(e["peak_depth"]) else round(float(e["peak_depth"]), 3),
                                   source=src_name))
        print(f'{r["sample_id"]:34s} {r["split"]:9s} count={rec["rep_count"]:2d} bottoms={len(bottoms):2d} '
              f'pose={pose_found:.2f} 2d={coverage:.2f} {rec["timing_label_status"]}', flush=True)

    out = ROOT / "data/datasets/squat_catalog.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(catalog[0]))
        w.writeheader(); w.writerows(catalog)
    ev_path = ROOT / "data/annotations/squat_rep_events.csv"
    with ev_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(events_out[0]))
        w.writeheader(); w.writerows(events_out)
    lines = ["# Squat label review", "",
             "Generated by scripts/temporal/verify_squat_catalog.py.", "",
             "FIT3D `rep_ann.json` holds rep *boundary* markers: N markers bracket N-1 squats. "
             "The catalog therefore uses markers-1 as the count (the unified manifest used N). "
             "Barbell pick-up/put-down before the first and after the last marker is not a rep.", "",
             "MM-Fit timing labels are accepted only when signal bottoms equal the set count.", "",
             "| sample_id | issue |", "| --- | --- |"]
    lines += [f"| {a} | {b} |" for a, b in review] or ["| (none) | |"]
    from collections import Counter
    lines += ["", "## Status counts", ""]
    for (ds, st), n in sorted(Counter((c["dataset"], c["timing_label_status"]) for c in catalog).items()):
        lines.append(f"- {ds} / {st}: {n}")
    (ROOT / "data/annotations/squat_label_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main()
