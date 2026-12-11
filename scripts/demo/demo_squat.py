"""Demo squat counting: hybrid 2D (default), learned temporal model, or the midpoint method.

--method temporal_model runs the learned counter (models/temporal_squat_mlp.npz)
on the live MediaPipe stream. --compare also runs the hybrid in parallel and
shows both counts, so the hard-coded counter stays available as a reference.

With temporal_model, every counted rep is also classified for form by the
per-rep classifier (models/form_logreg.npz, trained by
scripts/form/train_form.py), and the overlay shows the verdict, e.g.
"Go deeper". Use --no-form to turn this off.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.squat.tracking import AttemptTracker, depth_from_features
from src.squat.hybrid import HYBRID_VARIANT, HybridSquatTracker
from src.pose.cache import image_knee_angle
from src.evaluation.clip_counts import validate_config


class FormJudge:
    """Keeps the last few seconds of world landmarks and classifies each counted rep."""

    def __init__(self, model_path=None, history_s=4.0):
        from src.form.model import DEFAULT_FORM_MODEL, FormClassifier
        self.clf = FormClassifier(model_path or DEFAULT_FORM_MODEL)
        self.history_s = history_s
        self.times, self.world = [], []
        self.verdicts = []  # one dict per counted rep

    def push(self, t, world):
        self.times.append(t)
        self.world.append(np.full((33, 4), np.nan) if world is None else world)
        while self.times and self.times[0] < t - self.history_s:
            self.times.pop(0); self.world.pop(0)

    def judge(self, event):
        """event: TemporalEvent (start_s, end_s). Returns the verdict dict."""
        from src.form.features import frame_signals, rep_features
        t = np.asarray(self.times)
        w = np.asarray(self.world)
        m = (t >= event.start_s - 0.3) & (t <= event.end_s)
        bottom = (event.start_s + event.end_s) / 2
        if m.any():
            knee = frame_signals(w[m])["knee"]
            if np.isfinite(knee).any():
                bottom = float(t[m][int(np.nanargmin(knee))])
        x = rep_features(t, w, bottom)
        label, prob, text = self.clf.predict(x)
        v = dict(rep=len(self.verdicts) + 1, bottom_s=round(bottom, 3), label=label,
                 probability=round(prob, 3), feedback=text)
        self.verdicts.append(v)
        return v

    @property
    def tally(self):
        good = sum(v["label"] == "good" for v in self.verdicts)
        return good, len(self.verdicts) - good


def landmark_arrays(result):
    """MediaPipe result -> ((33,4) image, (33,4) world) arrays or (None, None)."""
    if not result.pose_landmarks:
        return None, None
    img = np.array([[q.x, q.y, q.z, q.visibility] for q in result.pose_landmarks[0]])
    wld = (
        np.array([[q.x, q.y, q.z, q.visibility] for q in result.pose_world_landmarks[0]])
        if result.pose_world_landmarks
        else None
    )
    return img, wld


def draw_temporal_panel(frame, counter, hybrid=None, form=None):
    import cv2

    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (min(w, 520), 175 if form is not None else 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    lost = counter.status.startswith("Tracking lost") or counter.status.startswith("Stand in view")
    color = (0, 0, 255) if lost else (0, 200, 0)
    cv2.circle(frame, (25, 30), 10, color, -1)
    label = "Learned" if hybrid is not None else "Reps"
    cv2.putText(frame, f"{label}: {counter.count}", (45, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    cv2.putText(frame, f"{counter.state.upper()}  {counter.status}", (15, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    # p(down) bar
    x0, y0, bw = 15, 92, 300
    cv2.rectangle(frame, (x0, y0), (x0 + bw, y0 + 14), (90, 90, 90), 1)
    cv2.rectangle(frame, (x0, y0), (x0 + int(bw * counter.p), y0 + 14), (0, 200, 255), -1)
    for thr in (counter.lo, counter.hi):
        cv2.line(frame, (x0 + int(bw * thr), y0 - 3), (x0 + int(bw * thr), y0 + 17), (255, 255, 255), 1)
    if hybrid is not None:
        cv2.putText(frame, f"Rule-based: {len(hybrid.events)}", (270, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (170, 170, 170), 2)
    if form is not None:
        good, bad = form.tally
        if form.verdicts:
            v = form.verdicts[-1]
            ok = v["label"] == "good"
            text = f"Rep {v['rep']}: {v['feedback']} ({v['probability']:.0%})"
        else:
            ok, text = True, "Form: waiting for first rep"
        cv2.putText(frame, text, (15, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 220, 0) if ok else (0, 0, 255), 2)
        cv2.putText(frame, f"Good form: {good}   Needs work: {bad}", (15, 163),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--reference",
        type=Path,
        help="Optional depth calibration for hybrid; required for temporal_3d",
    )
    p.add_argument(
        "--method",
        choices=[HYBRID_VARIANT, "temporal_3d", "temporal_model"],
        default=HYBRID_VARIANT,
    )
    p.add_argument(
        "--compare",
        action="store_true",
        help="With temporal_model, also run the hybrid counter and show both counts",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "configs/experiment.json",
    )
    p.add_argument("--source", type=Path)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument(
        "--headless",
        action="store_true",
        help="Replay --source without opening a window or camera",
    )
    p.add_argument("--save-json", type=Path, help="Save completed events and counts")
    p.add_argument("--no-form", action="store_true",
                   help="temporal_model only: do not run the per-rep form classifier")
    p.add_argument("--form-model", type=Path,
                   help="Form classifier .npz (default models/form_logreg.npz)")
    p.add_argument(
        "--record",
        type=Path,
        help="temporal_model only: write the annotated frames to this .mp4 (works with --headless)",
    )
    args = p.parse_args()
    if args.headless and not args.source:
        p.error("--headless requires --source")
    if args.method == "temporal_3d" and args.reference is None:
        p.error("temporal_3d requires --reference")
    import cv2
    from src.pose.stream import make_landmarker, features_from_result, to_mp_image
    from src.visualization.overlay import draw_skeleton

    config = json.loads(args.config.read_text())
    validate_config(config)
    reference = json.loads(args.reference.read_text()) if args.reference else None
    temporal = None
    if args.method == "temporal_model":
        from src.temporal.model import TemporalSquatCounter

        temporal = TemporalSquatCounter()
        tracker = HybridSquatTracker(config, reference)  # comparison only
    form = None
    if temporal is not None and not args.no_form:
        try:
            form = FormJudge(args.form_model)
        except FileNotFoundError:
            print("Form model not found; run scripts/form/train_form.py first. Counting only.",
                  file=sys.stderr)
    else:
        tracker = (
            HybridSquatTracker(config, reference)
            if args.method == HYBRID_VARIANT
            else AttemptTracker(config, True)
        )
    cap = cv2.VideoCapture(str(args.source) if args.source else args.camera)
    if not cap.isOpened():
        raise ValueError("Cannot open video/camera")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    origin = time.monotonic()
    index = 0
    last_ms = -1
    writer = None
    feedback = "Stand fully upright to begin"
    try:
        with make_landmarker() as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.source:
                    raw_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    ms = (
                        round(raw_ms)
                        if np.isfinite(raw_ms) and raw_ms > last_ms
                        else last_ms + max(1, round(1000 / fps))
                    )
                else:
                    ms = max(last_ms + 1, round((time.monotonic() - origin) * 1000))
                last_ms = ms
                index += 1
                result = detector.detect_for_video(to_mp_image(frame), ms)
                features, view, landmarks = features_from_result(result)
                depth = (
                    depth_from_features(features, reference)
                    if features is not None and reference
                    else np.nan
                )
                angle = image_knee_angle(landmarks)
                if temporal is not None:
                    image_arr, world_arr = landmark_arrays(result)
                    rep_event = temporal.update(ms / 1000, image_arr, world_arr)
                    if form is not None:
                        form.push(ms / 1000, world_arr)
                        if rep_event is not None:
                            v = form.judge(rep_event)
                            if args.headless:
                                print(f"rep {v['rep']}: {v['label']} ({v['probability']:.2f}) - {v['feedback']}",
                                      flush=True)
                    if args.compare:
                        tracker.update(ms / 1000, angle, features)
                    event = None
                else:
                    event = (
                        tracker.update(ms / 1000, angle, features)
                        if args.method == HYBRID_VARIANT
                        else tracker.update(ms / 1000, depth)
                    )
                if event:
                    feedback = {
                        "acceptable": "Depth reached",
                        "shallow": "Shallow attempt",
                        "unclear": "Depth uncertain",
                    }[event.label]
                if temporal is not None and args.record:
                    if landmarks is not None:
                        draw_skeleton(frame, landmarks)
                    draw_temporal_panel(frame, temporal, tracker if args.compare else None, form)
                    if writer is None:
                        args.record.parent.mkdir(parents=True, exist_ok=True)
                        rec_fps = fps if args.source else 30
                        writer = cv2.VideoWriter(
                            str(args.record), cv2.VideoWriter_fourcc(*"mp4v"), rec_fps,
                            (frame.shape[1], frame.shape[0]),
                        )
                    writer.write(frame)
                if args.headless:
                    continue
                if landmarks is not None and not (temporal is not None and args.record):
                    draw_skeleton(frame, landmarks)
                if temporal is not None:
                    if not args.record:
                        draw_temporal_panel(frame, temporal, tracker if args.compare else None, form)
                    scale = min(960 / frame.shape[1], 720 / frame.shape[0])
                    cv2.imshow("Squat experiment", cv2.resize(frame, None, fx=scale, fy=scale))
                    if cv2.waitKey(1) & 255 == ord("q"):
                        break
                    continue
                if args.method == HYBRID_VARIANT:
                    current_feedback = tracker.feedback
                    if not np.isfinite(angle):
                        current_feedback = "2D tracking unclear - show the moving leg"
                    elif not np.isfinite(depth) and tracker.state != "unarmed":
                        current_feedback = "Counting 2D; depth unavailable"
                else:
                    current_feedback = (
                        feedback
                        if np.isfinite(depth)
                        else "Pose unclear - show hips, knees and feet"
                    )
                lines = [
                    f'Attempts: {len(tracker.events)}  Depth accepted: {sum(e.label=="acceptable" for e in tracker.events)}',
                    f'{args.method} / {tracker.state}  Uncertain depth: {sum(e.label=="unclear" for e in tracker.events)}',
                    current_feedback,
                ]
                for j, line in enumerate(lines):
                    cv2.putText(
                        frame,
                        line,
                        (15, 30 + 30 * j),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 0, 0),
                        4,
                    )
                    cv2.putText(
                        frame,
                        line,
                        (15, 30 + 30 * j),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        1,
                    )
                scale = min(960 / frame.shape[1], 720 / frame.shape[0])
                cv2.imshow(
                    "Squat experiment", cv2.resize(frame, None, fx=scale, fy=scale)
                )
                if cv2.waitKey(1) & 255 == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()
    if temporal is not None:
        result = dict(
            method=args.method,
            attempts=temporal.count,
            events=[asdict(e) for e in temporal.events],
            hybrid_attempts=len(tracker.events) if args.compare else None,
            form=None if form is None else form.verdicts,
        )
        if args.save_json:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_json.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return
    result = dict(
        method=args.method,
        attempts=len(tracker.events),
        accepted_depth=sum(e.label == "acceptable" for e in tracker.events),
        uncertain_depth=sum(e.label == "unclear" for e in tracker.events),
        events=[asdict(e) for e in tracker.events],
    )
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
